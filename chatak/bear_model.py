"""BeAR forward models for chatak (code='bear').

BeARSpectralModel computes the atmosphere (temperature profile, abundances, clouds) in chatak and only gives the
radiative transfer to BeAR's standalone models (bear.TransmissionModel and bear.EmissionModel of BeAR's Python
module). It only uses BeAR's upstream Python API, so the same code runs with a CPU or a CUDA (use_gpu) build of BeAR,
and it does not need petitRADTRANS.

Backends (bear_settings['backend']):
    - 'python': BeAR's Python module (bear.TransmissionModel.calcSpectrum, bear.EmissionModel.calcSpectrum). Clouds and
      haze are passed as an array of layer optical depths, which pybind11 converts element by element and BeAR copies
      several times on the CPU: about 18 ms per transmission spectrum on a GPU node at 3000 wavelengths, against 0.4 ms
      for the clear spectrum.
    - 'extension': chatak's compiled extension (chatak._bear_ext, sources in bear_ext/, built with bear_ext/build.sh
      against an unmodified BeAR). It runs BeAR's own transmission and emission models (subclasses of BeAR's
      TransmissionModel and EmissionModel), but takes numpy arrays and sets the cloud optical depths in place, on the
      GPU with a CUDA build, from the gray cloud deck (one value per layer) and the haze (haze factor x number densities
      x layer thickness, per Rayleigh species; transmission only). The spectra are the same as with 'python'.
    - 'auto' (default): 'extension' if it is built (and has CUDA when use_gpu), otherwise 'python'.

A model can cover several wavelength ranges (e.g., the instruments sharing one spectrum, see chatak.load's share_spectra).
The extension builds one spectral grid for all of them as BeAR's retrievals do (SpectralGrid::sampleSpectralGrid), which
leaves out the gaps between the ranges; BeAR's Python module covers the full range from the shortest to the longest
wavelength.

Occultation spectra use BeAR's emission model (short-characteristics radiative transfer, as bear.OccultationModel), and
chatak divides the planet flux by the stellar flux (averaged over the bin of each model point; with gaps in the grid,
per contiguous part): depth = F_planet / F_star * (Rp/Rs)^2 * 1e6 ppm at each model point. bear.OccultationModel bins
both fluxes before dividing; the two differ by less than 0.2 ppm at R = 400000 (and by much less than the opacity
sampling error at lower resolution). bear.OccultationModel itself is not used: on the GPU, its calcSpectrum fails ("cannot
create std::vector larger than max_size()") because the standalone constructors give ForwardModel, which keeps a
reference to the observations, a temporary vector (the reference dangles; only the occultation GPU path reads it).

Conventions:
    - Abundances are volume mixing ratios (VMRs). With free chemistry, all species must be BeAR species, and the VMRs
      sum to 1. With equilibrium chemistry (FastChem), only the needed species (opacity species, CIA partners, H2, He)
      are given to BeAR; BeAR computes the mean molecular weight from the species it is given, so the missing mass is
      carried by one heavy BeAR species without opacity (see bear_utils.mmw_carrier_vmr), which makes it exact.
    - Grey cloud deck (opaque_cloud_top_pressure): opaque at all levels with P > P_cloud, as in petitRADTRANS; or a
      finite gray deck (gray_cloud: top, bottom, total vertical optical depth; BeAR's grey cloud rule, see clouds.py).
    - Haze factor: Rayleigh scattering of the Rayleigh species scaled by the haze factor (as in petitRADTRANS). For such
      models, chatak computes the Rayleigh optical depths (BeAR's cross sections) and gives them to BeAR as cloud
      optical depths; the Rayleigh species are then not given to BeAR. BeAR's occultation radiative transfer has no
      scattering, so the haze factor has no effect on occultation spectra.

The model mimics the part of petitRADTRANS' SpectralModel used by chatak: model_parameters (dict),
update_spectral_calculation_parameters, calculate_spectrum, and the atmosphere of the last model.
"""
import os
import re
import warnings

import numpy as np

from . import bear_utils as bu
from . import clouds
from .chemistry import ChemistryError

## Version of chatak's BeAR extension (bear_ext/bear_ext.cpp) that this module needs.
EXT_VERSION = 3

## Optical depth of an opaque cloud layer (finite, so that the GPU's float32 extinction does not overflow).
OPAQUE_OPTICAL_DEPTH = 1e10

## Default BeAR settings (bear_settings of chatak.load, saved in setup.txt).
## Opacity locations: molecules are searched in molecule_path, atoms and atomic ions (e.g., Na, Fe, Fe+) in atom_path, and
## the CIA folders (H2-H2, H2-He, H-He) in cia_path. Each defaults to opacity_path (cia_path to opacity_path/CIA), so a
## single opacity_path is enough when all data are in one folder.
BEAR_DEFAULTS = {
    'opacity_path': None,           # folder with the opacity data (default location of all of them)
    'molecule_path': None,          # folder with the molecular line opacities (default: opacity_path)
    'atom_path': None,              # folder with the atomic line opacities (default: opacity_path)
    'cia_path': None,               # folder with the CIA folders H2-H2, H2-He, H-He (default: opacity_path/CIA)
    'opacity_folders': {},          # {species or CIA name ('H2--H2'): folder}, absolute or relative to the species'
                                    # location above; found automatically otherwise
    'bear_path': None,              # BeAR folder (with python/lib/bear.*.so); default: $BEAR_PATH or a 'bear' module
    'use_gpu': False,               # True for a CUDA build of BeAR
    'nb_omp_processes': 1,          # OpenMP threads of BeAR's CPU code
    'stellar_grid': None,           # stellar spectrum grid in BeAR's format (bear_utils.build_phoenix_grid)
    'star_logg': None,              # log g [cgs] of the stellar spectra (default: the grid's only/first value)
    'star_metallicity': None,       # [M/H] of the stellar spectra (default: the grid's only/first value)
    'backend': 'auto',              # 'auto', 'extension' (chatak._bear_ext), or 'python' (BeAR's Python module); see
                                    # the module docstring
    'likelihood': 'chatak',         # code='bear-native' only: 'chatak' (BeAR's binned models, chatak's likelihood) or
                                    # 'bear' (BeAR's likelihood); see bear_native.py
}

BACKENDS = ('auto', 'extension', 'python')


class BeARModelError(Exception):
    ## The BeAR model cannot be computed for these parameters (the model is invalid, e.g., an unbound atmosphere).
    pass


OPACITY_PATH_KEYS = ('opacity_path', 'molecule_path', 'atom_path', 'cia_path')


def is_atom(species):
    """True for atoms and atomic ions (e.g., 'Na', 'Fe', 'Fe+'), whose opacities are in bear_settings['atom_path']."""
    return re.fullmatch(r'[A-Z][a-z]?\+?', species) is not None


def species_location(species, settings):
    """(settings key, folder) of the line opacities of a BeAR species: atom_path for atoms, molecule_path otherwise."""
    key = 'atom_path' if is_atom(species) else 'molecule_path'
    return key, settings.get(key, None) or settings.get('opacity_path', None)


def normalize_settings(settings):
    """Check bear_settings and fill in the defaults."""
    settings = {} if settings is None else dict(settings)
    unknown = set(settings) - set(BEAR_DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown bear_settings: {sorted(unknown)}. Allowed: {sorted(BEAR_DEFAULTS)}.')
    normalized = {key: settings.get(key, value) for key, value in BEAR_DEFAULTS.items()}
    normalized['opacity_folders'] = { key: os.path.expanduser(str(value))
                                       for key, value in (normalized['opacity_folders'] or {}).items() }
    for key in ('opacity_path', 'molecule_path', 'atom_path', 'cia_path', 'stellar_grid', 'bear_path'):
        if normalized[key] is not None:
            normalized[key] = os.path.abspath(os.path.expanduser(str(normalized[key])))
    ## (cia_path equal to its default opacity_path/CIA, as restored from setup.txt, need not exist without CIA: a missing
    ## CIA folder is reported when the model is built.)
    default_cia = os.path.join(normalized['opacity_path'], 'CIA') if normalized['opacity_path'] is not None else None
    for key in OPACITY_PATH_KEYS:
        if key == 'cia_path' and normalized[key] == default_cia:
            continue
        if normalized[key] is not None and not os.path.isdir(normalized[key]):
            raise ValueError(f"bear_settings['{key}'] is not a folder: {normalized[key]}")
    if all(normalized[key] is None for key in OPACITY_PATH_KEYS):
        raise ValueError("code='bear' and code='bear-native' need the location of BeAR's opacity data: bear_settings['opacity_path'] (all "
                         "data in one folder), or 'molecule_path', 'atom_path', and 'cia_path'.")
    ## Defaults of the separate locations (cia_path: the CIA/ folder of opacity_path, which need not exist without CIA).
    base = normalized['opacity_path']
    if base is not None:
        for key in ('molecule_path', 'atom_path'):
            if normalized[key] is None:
                normalized[key] = base
        if normalized['cia_path'] is None:
            normalized['cia_path'] = os.path.join(base, 'CIA')
    normalized['use_gpu'] = bool(normalized['use_gpu'])
    normalized['nb_omp_processes'] = int(normalized['nb_omp_processes'])
    if normalized['backend'] not in BACKENDS:
        raise ValueError(f"bear_settings['backend'] must be one of {BACKENDS}, not {normalized['backend']!r}.")
    return normalized


_EXT_COMMIT_WARNED = False
_IRREGULAR_WARNED = set()        # opacity folders already warned about (different pressure nodes per temperature)


def select_backend(settings, mode):
    """Backend of a BeAR model ('extension' or 'python') for bear_settings and the mode ('transmission' or
    'occultation'); see the module docstring."""
    global _EXT_COMMIT_WARNED
    requested = settings.get('backend', 'auto')
    if requested == 'python':
        return 'python'
    ext, reason = bu.import_bear_ext()
    if ext is not None and getattr(ext, 'version', 1) < EXT_VERSION:
        ext, reason = None, ("chatak's BeAR extension is out of date (version "
                             f"{getattr(ext, 'version', 1)}, chatak needs {EXT_VERSION}): rebuild it with bear_ext/build.sh")
        if requested != 'extension' and not _EXT_COMMIT_WARNED:
            _EXT_COMMIT_WARNED = True
            warnings.warn(reason + "; using BeAR's Python module meanwhile (slower with clouds or haze).")
    if ext is None or ( settings['use_gpu'] and not ext.cuda ):
        if ext is not None:
            reason = "chatak's BeAR extension was built without CUDA (against a CPU-only BeAR), but use_gpu is True"
        if requested == 'extension':
            raise ImportError(f"bear_settings['backend'] = 'extension': {reason}.")
        return 'python'
    commit = bu.bear_checkout_commit(settings.get('bear_path', None))
    if not _EXT_COMMIT_WARNED and commit is not None and ext.bear_commit not in ('unknown', commit):
        _EXT_COMMIT_WARNED = True
        warnings.warn(f"chatak's BeAR extension was built against BeAR {ext.bear_commit[:10]}, but BeAR's checkout is "
                      f"at {commit[:10]}: rebuild it (bear_ext/build.sh) after rebuilding BeAR.")
    return 'extension'


def merge_wavelength_ranges(ranges):
    """Sorted, disjoint wavelength ranges [[min, max], ...] (micron) from a (min, max) pair or a list of them;
    overlapping (or touching) ranges are joined. chatak joins them itself: BeAR's own joining
    (SpectralGrid::sampleSpectralGrid) keeps two ranges with the same short-wavelength edge as separate ranges, which puts
    two interleaved sets of grid points in their overlap."""
    ranges = np.asarray(ranges, dtype=float)
    if ranges.ndim == 1:
        ranges = ranges[None, :]
    if ranges.ndim != 2 or ranges.shape[1] != 2 or len(ranges) == 0 or np.any(ranges[:, 0] <= 0) \
            or np.any(ranges[:, 1] <= ranges[:, 0]):
        raise ValueError(f'Wavelength ranges must be (min, max) pairs with 0 < min < max, not {ranges.tolist()}.')
    merged = []
    for lo, hi in ranges[np.argsort(ranges[:, 0])]:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], float(hi))
        else:
            merged.append([float(lo), float(hi)])
    return merged


## Most abundant isotope (mass number) of the elements of BeAR's species (and a few more). An opacity folder matches a
## species (e.g., CO) only if every atom of its isotopologue is the most abundant isotope (12C-16O); other isotopologues
## match their own isotopologue symbol (13C-16O -> 13C16O, as BeAR names it).
MAIN_ISOTOPES = {'H': 1, 'He': 4, 'Li': 7, 'Be': 9, 'B': 11, 'C': 12, 'N': 14, 'O': 16, 'F': 19, 'Ne': 20, 'Na': 23,
                 'Mg': 24, 'Al': 27, 'Si': 28, 'P': 31, 'S': 32, 'Cl': 35, 'Ar': 40, 'K': 39, 'Ca': 40, 'Sc': 45,
                 'Ti': 48, 'V': 51, 'Cr': 52, 'Mn': 55, 'Fe': 56, 'Co': 59, 'Ni': 58, 'Cu': 63, 'Zn': 64}


def parse_opacity_folder(folder_name):
    """Isotopologue of an opacity folder named <isotopologue>__<line list> or <isotopologue>_<line list> (e.g.,
    '1H2-16O__POKAZATEL', '12C-16O_Li2015', '23Na_VALD', '56Fe+__Kurucz', or 'H2O' without mass numbers). Returns a dict
    with 'formula' (chemical formula, e.g., 'CO'), 'main' (True if every atom is the most abundant isotope; atoms without
    a mass number count as such), and 'symbol' (the formula for the main isotopologue, otherwise the isotopologue symbol,
    e.g., '13C16O'), or None if the name does not start with an isotopologue."""
    iso = folder_name.split('_', 1)[0]
    charge = ''
    if iso.endswith('+'):
        iso, charge = iso[:-1], '+'
    atoms = []                                   # [mass number or None, element, count]
    for part in iso.split('-'):
        tokens = re.findall(r'(\d*)([A-Z][a-z]?)(\d*)', part)
        if not tokens or ''.join(m + e + n for m, e, n in tokens) != part:
            return None
        for mass, element, count in tokens:
            mass = int(mass) if mass else None
            count = int(count) if count else 1
            if atoms and atoms[-1][0] == mass and atoms[-1][1] == element:
                atoms[-1][2] += count            # e.g., 1H-1H-16O
            else:
                atoms.append([mass, element, count])
    main = all(mass is None or MAIN_ISOTOPES.get(element) == mass for mass, element, _ in atoms)
    elements = []                                # [element, count], isotopes merged (1H-2H-16O -> H2O)
    for _, element, count in atoms:
        if elements and elements[-1][0] == element:
            elements[-1][1] += count
        else:
            elements.append([element, count])
    formula = ''.join(element + ( str(count) if count > 1 else '' ) for element, count in elements) + charge
    symbol = formula if main else ''.join(( str(mass) if mass is not None else '' ) + element +
                                          ( str(count) if count > 1 else '' ) for mass, element, count in atoms) + charge
    return {'formula': formula, 'main': main, 'symbol': symbol}


def folder_species(folder_name):
    """BeAR species of an opacity folder (e.g., '1H2-16O__POKAZATEL' -> 'H2O', '13C-16O_Li2015' -> '13C16O'), or None."""
    parsed = parse_opacity_folder(folder_name)
    return None if parsed is None else parsed['symbol']


def _opacity_folders_below(path):
    ## All folders below path (any depth; symbolic links followed once), without descending into opacity data folders
    ## (folders with a filelist.dat) or hidden folders. Yields (folder relative to path, folder name).
    visited = set()
    for root, dirs, files in os.walk(path, followlinks=True):
        real = os.path.realpath(root)
        if real in visited or ( root != path and 'filelist.dat' in files ):
            dirs[:] = []
            if real in visited:
                continue
        visited.add(real)
        dirs[:] = sorted(d for d in dirs if not d.startswith('.'))
        for d in dirs:
            yield os.path.relpath(os.path.join(root, d), path), d


def find_opacity_folder(species, opacity_path, opacity_folders, setting='opacity_path'):
    """Folder (absolute path) with the line opacities of a BeAR species: opacity_folders[species] (absolute, or
    relative to opacity_path), the folder named after the species in opacity_path, or the only folder of the species'
    isotopologue (<isotopologue>__<line list> or <isotopologue>_<line list>) anywhere below opacity_path. A molecule
    (e.g., CO) only matches its main isotopologue (12C-16O, all atoms the most abundant isotope); other isotopologues
    are selected with their own symbol (e.g., 13C16O) or with opacity_folders. setting: name of opacity_path in
    bear_settings (messages)."""
    if species in opacity_folders and ( opacity_path is not None or os.path.isabs(opacity_folders[species]) ):
        return os.path.join(opacity_path or '', opacity_folders[species])
    if opacity_path is None:
        raise ValueError(f"No location for the opacities of {species}: set bear_settings['{setting}'] (or "
                         f"'opacity_path'), or give its folder in bear_settings['opacity_folders']['{species}'].")
    if os.path.isdir(os.path.join(opacity_path, species)):
        return os.path.join(opacity_path, species)
    matches, other_isotopologues = [], []
    for relative, name in _opacity_folders_below(opacity_path):
        parsed = parse_opacity_folder(name)
        if parsed is None:
            continue
        if parsed['symbol'] == species:
            matches.append(relative)
        elif parsed['formula'] == species:
            other_isotopologues.append(relative)
    if len(matches) == 0:
        if other_isotopologues:
            raise ValueError(f"No opacity folder of the main isotopologue of {species} in bear_settings['{setting}'] = "
                             f"{opacity_path}; only other isotopologues: {sorted(other_isotopologues)}. To use one, give "
                             f"the isotopologue as the species (e.g., 13C16O for 13C-16O) or its folder in "
                             f"bear_settings['opacity_folders']['{species}'].")
        raise ValueError(f"No opacity folder for {species} in bear_settings['{setting}'] = {opacity_path} (folders are "
                         f"named <isotopologue>__<line list> or <isotopologue>_<line list>, e.g., 1H2-16O__POKAZATEL, "
                         f"or after the species); set bear_settings['opacity_folders']['{species}'].")
    if len(matches) > 1:
        raise ValueError(f"Several opacity folders for {species} in {opacity_path}: {sorted(matches)}; choose one with "
                         f"bear_settings['opacity_folders']['{species}'].")
    return os.path.join(opacity_path, matches[0])


def find_cia_folder(name, settings):
    """Folder (absolute path) with the data of a CIA pair (chatak name, e.g., 'H2--H2'): opacity_folders[name] (or
    [BeAR symbol], absolute or relative to cia_path), otherwise cia_path/H2-H2."""
    symbol, default, _ = bu.BEAR_CIA[name]
    folders = settings['opacity_folders']
    folder = folders.get(name, folders.get(symbol, os.path.basename(default)))
    cia_path = settings.get('cia_path', None)
    if cia_path is None and not os.path.isabs(folder):
        raise ValueError(f"No location for the {name} CIA data: set bear_settings['cia_path'] (or 'opacity_path'), or "
                         f"give its folder in bear_settings['opacity_folders']['{name}'].")
    return os.path.join(cia_path or '', folder)


def read_filelist(path):
    """Temperatures and pressures of an opacity folder's filelist.dat, its wavenumber range (from the file names,
    e.g., Out_00000_42000_...), and whether all its temperatures have the same pressure nodes ('regular'), or None if
    it cannot be read."""
    temperatures, pressures, numin, numax = [], [], [], []
    with open(path, 'r') as f:
        lines = f.read().splitlines()
    for line in lines[1:]:
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            pressures.append(float(parts[0]))
            temperatures.append(float(parts[1]))
        except ValueError:
            continue
        match = re.match(r'Out_(\d+)_(\d+)_', os.path.basename(parts[2]))
        if match:
            numin.append(float(match.group(1)))
            numax.append(float(match.group(2)))
    if len(temperatures) == 0:
        return None
    nodes = {}
    for p, t in zip(pressures, temperatures):
        nodes.setdefault(t, set()).add(float('%.5e' % p))
    return {'T': (min(temperatures), max(temperatures)), 'P': (min(pressures), max(pressures)),
            'wavenumber': (max(numin), min(numax)) if numin else None,
            'regular': len({ frozenset(v) for v in nodes.values() }) == 1}


class BeARSpectralModel(object):
    """BeAR forward model of one instrument (transmission or occultation)."""

    def __init__(self, mode, pressures, wavelength_boundaries, resolution, settings, line_species, cia=(),
                 rayleigh_species=(), temperature_profile=None, chemistry=None, free_species=(), haze=False,
                 star_effective_temperature=None, verbose=False):
        ## wavelength_boundaries: (min, max) [micron], or a list of such ranges (e.g., of the instruments sharing this
        ## model). Overlapping ranges are joined; with chatak's extension, the gaps between the joined ranges are left
        ## out of the spectral grid (as in BeAR's retrievals), while BeAR's Python module covers min-max.
        if mode not in ('transmission', 'occultation'):
            raise ValueError(f"mode must be 'transmission' or 'occultation', not {mode!r}.")
        self.mode = mode
        self.pressures = np.asarray(pressures, dtype=float)            # bar, ascending
        if np.any(np.diff(self.pressures) <= 0):
            raise ValueError('The pressures must be ascending.')
        self.wavelength_ranges = merge_wavelength_ranges(wavelength_boundaries)
        self.wavelength_boundaries = [self.wavelength_ranges[0][0], self.wavelength_ranges[-1][1]]
        self.resolution = float(resolution)
        self.settings = settings
        self.line_species = list(line_species)
        self.cia = list(cia)
        self.rayleigh_species = list(rayleigh_species)
        self.temperature_profile = temperature_profile
        self.chemistry = chemistry                                  # chemistry.InstrumentChemistry or None
        self.haze = bool(haze) and mode == 'transmission'
        self.star_effective_temperature = star_effective_temperature
        self.verbose = verbose
        self.model_parameters = {}

        self._check_species(free_species)
        self.backend = select_backend(settings, mode)
        self.opacity = self._opacity_list(rayleigh=not self.haze)
        self._check_opacity_data()

        ## Species whose abundances are given to BeAR
        needed = set(self.line_species) | {'H2', 'He'}
        needed |= set(self.rayleigh_species)
        for cia_name in self.cia:
            needed |= set(( bu.BEAR_CIA.get(cia_name) or bu.BEAR_CONTINUUM.get(cia_name) )[2])
        self.needed_species = sorted(needed)
        self.free_species = list(free_species)
        self.carrier = None
        if self.chemistry is not None:
            used = set(self.needed_species) | { sym for sym, _ in self.opacity }
            self.carrier = bu.choose_carrier(used)

        self.tp_function = bu.temperature_profile_functions()[temperature_profile] if temperature_profile else None
        self._engine = None
        self._engine_pid = None
        self._aux_engines = {}
        self._warned = set()
        self.last = None

        ## Stellar spectrum (occultations)
        self.stellar_spectra = None
        if mode == 'occultation':
            if settings['stellar_grid'] is None:
                raise ValueError("Occultation spectra with code='bear' need a stellar spectrum grid: set "
                                 "bear_settings['stellar_grid'] (build one with chatak.bear_utils.build_phoenix_grid).")
            if star_effective_temperature is None:
                raise ValueError('Occultation spectra need star_effective_temperature.')
            self.stellar_spectra = bu.StellarSpectra(settings['stellar_grid'], settings['star_logg'],
                                                     settings['star_metallicity'])
            lo, hi = self.stellar_spectra.teff_range
            if not lo <= star_effective_temperature <= hi:
                raise ValueError(f'star_effective_temperature = {star_effective_temperature} K is outside the stellar '
                                 f'grid range [{lo:.0f}, {hi:.0f}] K.')

    # ------------------------------------------------------------------------------------------------- setup
    def _check_species(self, free_species):
        for sp in self.line_species:
            if not bu.is_bear_species(sp):
                raise ValueError(f"Line species {sp!r} is not a BeAR species. With code='bear', use BeAR's species "
                                 f"symbols (e.g., H2O, CO, CO2, CH4): {sorted(bu.BEAR_SPECIES)}.")
        for name in self.cia:
            if name not in bu.BEAR_CIA and name not in bu.BEAR_CONTINUUM:
                raise ValueError(f"BeAR has no collision-induced absorption {name!r}; available: "
                                 f"{sorted(bu.BEAR_CIA) + sorted(bu.BEAR_CONTINUUM)}.")
        for sp in self.rayleigh_species:
            if sp not in bu.BEAR_RAYLEIGH:
                raise ValueError(f'BeAR has no Rayleigh scattering for {sp!r}; available: {list(bu.BEAR_RAYLEIGH)}.')
        for sp in free_species:
            if not bu.is_bear_species(sp):
                raise ValueError(f"Species {sp!r} is not a BeAR species; with code='bear', all species must be BeAR "
                                 f"species: {sorted(bu.BEAR_SPECIES)}.")

    def _opacity_list(self, lines=True, cia=True, rayleigh=True):
        ## (BeAR symbol, folder) of the opacity sources
        out = []
        ## Absolute folders: BeAR opens cross_section_file_path + folder + '/filelist.dat', and chatak sets
        ## cross_section_file_path to '' (so that molecules, atoms, and CIA can be in different places).
        if lines:
            for sp in self.line_species:
                setting, location = species_location(sp, self.settings)
                out.append((sp, find_opacity_folder(sp, location, self.settings['opacity_folders'], setting)))
        if cia:
            for name in self.cia:
                if name in bu.BEAR_CIA:
                    symbol, _, _ = bu.BEAR_CIA[name]
                    out.append((symbol, find_cia_folder(name, self.settings)))
                else:
                    symbol, folder, _ = bu.BEAR_CONTINUUM[name]
                    out.append((symbol, folder))
        if rayleigh:
            for sp in self.rayleigh_species:
                out.append((sp, 'Rayleigh'))
        return out

    def _check_opacity_data(self):
        ## BeAR skips (with a message only) opacity species whose data are missing, so check them here.
        self.opacity_ranges = {}
        nu_lo, nu_hi = 1e4 / self.wavelength_boundaries[1], 1e4 / self.wavelength_boundaries[0]
        for symbol, folder in self.opacity:
            if folder in ('Rayleigh', 'Continuum'):
                continue
            path = os.path.join(folder, 'filelist.dat')
            if not os.path.exists(path):
                raise FileNotFoundError(f'No opacity data for {symbol}: {path} does not exist.')
            info = read_filelist(path)
            if info is None:
                continue
            self.opacity_ranges[symbol] = info
            if self.settings.get('use_gpu') and not info['regular'] and folder not in _IRREGULAR_WARNED:
                ## BeAR's GPU interpolation (OpacitySpecies::prepareCrossSectionMetadata) interpolates both bracketing
                ## temperatures in pressure with the lower temperature's pressure nodes; the CPU uses each
                ## temperature's own nodes. They agree only if all temperatures have the same pressure nodes.
                _IRREGULAR_WARNED.add(folder)
                warnings.warn(f'The opacity data of {symbol} ({folder}) do not have the same pressure nodes at all '
                              'temperatures. On the GPU, BeAR then interpolates its cross sections between the '
                              'tabulated temperatures with the wrong pressure nodes (errors of a few ppm were seen for '
                              'CO Li2015 in NIRCam spectra); the CPU is not affected. Use a line list with a complete '
                              'pressure-temperature grid if possible (bear_settings[\'opacity_folders\']).')
            if info['wavenumber'] is not None and ( nu_lo < info['wavenumber'][0] or nu_hi > info['wavenumber'][1] ):
                warnings.warn(f'The opacity data of {symbol} ({info["wavenumber"][0]:.0f}-{info["wavenumber"][1]:.0f} '
                              f'cm^-1) do not cover the model range {nu_lo:.0f}-{nu_hi:.0f} cm^-1 '
                              f'({self.wavelength_boundaries[0]}-{self.wavelength_boundaries[1]} micron).')

    def _build_engine(self, opacity):
        symbols, folders = [s for s, _ in opacity], [f for _, f in opacity]
        if self.backend == 'extension' and self.mode == 'transmission':
            ext, _ = bu.import_bear_ext()
            model = ext.TransmissionEngine(bool(self.settings['use_gpu']), self.resolution, self.wavelength_ranges,
                                           self.pressures.size, symbols, folders, int(self.settings['nb_omp_processes']))
            wavelengths = np.flip(model.wavelengths())
            if self.haze and self.rayleigh_species:
                ## cross sections of the haze (Rayleigh) species, in BeAR's (wavenumber) order
                model.set_haze_cross_sections(np.array([ bu.rayleigh_cross_section(sp, wavelengths)[::-1]
                                                         for sp in self.rayleigh_species ]))
            return {'backend': 'extension', 'model': model, 'wavelengths': wavelengths}
        if self.backend == 'extension':
            ext, _ = bu.import_bear_ext()
            model = ext.EmissionEngine(bool(self.settings['use_gpu']), self.resolution, self.wavelength_ranges,
                                       self.pressures.size, symbols, folders, 'scm',
                                       int(self.settings['nb_omp_processes']))
            wavelengths = np.flip(model.wavelengths())
            return {'backend': 'extension', 'model': model, 'wavelengths': wavelengths,
                    'star_flux': self.stellar_flux(wavelengths)}

        bear = bu.import_bear(self.settings['bear_path'])
        config = bear.Config()
        config.use_gpu = bool(self.settings['use_gpu'])
        config.forward_model_type = 'transmission' if self.mode == 'transmission' else 'secondary_eclipse'
        ## The opacity folders are absolute paths (see _opacity_list).
        config.cross_section_file_path = ''
        config.wavenumber_file_path = ''
        config.spectral_disecretisation = 2          # constant resolution
        config.spectral_resolution = self.resolution
        config.nb_omp_processes = int(self.settings['nb_omp_processes'])
        grid = bear.SpectralGrid(config, self.wavelength_boundaries[0], self.wavelength_boundaries[1])
        wavelengths = np.flip(np.array(grid.wavelength_list, dtype=float))
        engine = {'backend': 'python', 'config': config, 'grid': grid, 'wavelengths': wavelengths}
        if self.mode == 'transmission':
            engine['model'] = bear.TransmissionModel(config, grid, self.pressures.size, symbols, folders)
        else:
            ## Planet flux (W m^-2 micron^-1) with the short-characteristics radiative transfer, divided by the stellar
            ## flux in calculate_spectrum (see the module docstring for why not bear.OccultationModel).
            engine['star_flux'] = self.stellar_flux(wavelengths)
            engine['model'] = bear.EmissionModel(config, grid, self.pressures.size, 'scm', [], symbols, folders)
        return engine

    @property
    def wavelength_segments(self):
        """(min, max) [micron] of the contiguous parts of the model's wavelength grid: the joined wavelength ranges with
        chatak's extension (no grid points in between), otherwise the full range."""
        if self.backend == 'extension':
            return [tuple(r) for r in self.wavelength_ranges]
        return [tuple(self.wavelength_boundaries)]

    @property
    def engine(self):
        ## BeAR objects (C++), built at the first use in each process (they cannot be pickled or shared after a fork).
        if self._engine is None or self._engine_pid != os.getpid():
            self._engine = self._build_engine(self.opacity)
            self._engine_pid = os.getpid()
            self._aux_engines = {}
            if self.haze:
                self._rayleigh_sigma = { sp: bu.rayleigh_cross_section(sp, self._engine['wavelengths'])
                                         for sp in self.rayleigh_species }
        return self._engine

    def aux_engine(self, cia=True, rayleigh=True):
        ## Model without the CIA and/or Rayleigh opacities (for opacity contribution plots).
        key = (cia, rayleigh)
        if key == (True, True):
            return self.engine
        self.engine
        if key not in self._aux_engines:
            self._aux_engines[key] = self._build_engine(self._opacity_list(cia=cia, rayleigh=rayleigh and not self.haze))
        return self._aux_engines[key]

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_engine'] = None
        state['_engine_pid'] = None
        state['_aux_engines'] = {}
        state.pop('_rayleigh_sigma', None)
        return state

    @property
    def wavelengths(self):
        """Model wavelengths (micron, ascending)."""
        return self.engine['wavelengths']

    def stellar_flux(self, wavelengths=None):
        """Stellar surface flux (W m^-2 micron^-1) averaged over the bins of the model grid (occultations); the bins of
        each contiguous part of the grid (wavelength_segments) end at its edges."""
        wavelengths = self.wavelengths if wavelengths is None else wavelengths
        segments = self.wavelength_segments
        splits = [ int(np.searchsorted(wavelengths, 0.5 * ( a[1] + b[0] ))) for a, b in zip(segments[:-1], segments[1:]) ]
        flux = np.concatenate([ self.stellar_spectra.binned(self.star_effective_temperature, bu.bin_edges(w))
                                for w in np.split(wavelengths, splits) ])
        if np.any(~np.isfinite(flux)):
            raise ValueError('The stellar grid does not cover the model wavelength range '
                             f'{self.wavelength_boundaries[0]}-{self.wavelength_boundaries[1]} micron.')
        return flux

    @property
    def star_flux(self):
        return self.engine.get('star_flux', None)

    def _warn_once(self, key, message):
        if key not in self._warned:
            self._warned.add(key)
            warnings.warn(message)

    # ------------------------------------------------------------------------------------------------- atmosphere
    def update_spectral_calculation_parameters(self, **parameters):
        """Temperature profile and abundances for the parameters (see the atmosphere method)."""
        pressures = self.pressures
        temperatures = np.asarray(self.tp_function(np.copy(pressures), **parameters), dtype=float) * np.ones(pressures.size)
        if np.any(~np.isfinite(temperatures)) or np.any(temperatures <= 0):
            raise ChemistryError('Non-physical temperature profile.')

        if self.chemistry is not None:
            vmr, mmw = self.chemistry.vmr(pressures, temperatures, **parameters['chatak_chemistry_parameters'])
        else:
            imposed = parameters.get('imposed_vmr', None)
            if not imposed:
                raise ChemistryError('No abundances were given.')
            vmr = { sp: np.ones(pressures.size) * float(x) for sp, x in imposed.items() }
            mmw = sum(vmr[sp] * bu.species_molar_mass(sp) for sp in vmr) / sum(vmr.values())
        self.last = {'pressures': pressures, 'temperatures': temperatures, 'vmr': vmr, 'mmw': np.asarray(mmw, dtype=float)}
        return self.last

    def atmosphere(self):
        """Atmosphere of the last model: pressures [bar] (ascending), temperatures [K], VMRs, mean molar mass."""
        if self.last is None:
            return None
        n = self.pressures.size
        return {'pressures': np.copy(self.pressures), 'temperatures': np.copy(self.last['temperatures']),
                'vmr': { sp: np.copy(x) * np.ones(n) for sp, x in self.last['vmr'].items() },
                'mmw': np.copy(self.last['mmw']) * np.ones(n)}

    def _bear_mixing_ratios(self, vmr, mmw):
        ## Species and mixing ratios (levels from the bottom to the top) given to BeAR, with the mean-molecular-weight
        ## carrier if needed.
        n = self.pressures.size
        vmr = { sp: np.asarray(x, dtype=float) * np.ones(n) for sp, x in vmr.items() if sp in bu.BEAR_SPECIES }
        carrier = self.carrier
        if carrier is None:
            mass = sum(x * bu.species_molar_mass(sp) for sp, x in vmr.items())
            if np.any(np.abs(mass - mmw) > 1e-6 * mmw):
                ## e.g., abundances set to zero for opacity contributions: keep the mean molecular weight
                carrier = bu.choose_carrier(set(vmr) | { sym for sym, _ in self.opacity })
        if carrier is not None:
            x_carrier, total = bu.mmw_carrier_vmr(vmr, mmw, carrier)
            if np.any(total > 1. + 1e-6):
                raise ChemistryError(f'The mean molecular weight cannot be represented with the carrier species {carrier} '
                                     f'(the mixing ratios would sum to {np.max(total):.4f} > 1).')
            vmr[carrier] = x_carrier
        species = sorted(vmr)
        mixing = np.column_stack([vmr[sp] for sp in species])[::-1]
        return species, np.ascontiguousarray(mixing)

    def _cloud_terms(self, parameters, temperatures, vmr, altitude, deck=True, haze=True):
        ## Cloud optical depths of the layers (levels from the bottom up; BeAR assigns the optical depth of the layer
        ## between levels j-1 and j to level j), as two terms, each None if absent:
        ##     grey[l]           gray cloud deck (if deck): opaque if the pressure of the layer's upper level > P_cloud
        ##                       (opaque_cloud_top_pressure), or a finite deck (gray_cloud = (top, bottom, total vertical
        ##                       optical depth): BeAR's grey cloud rule, see clouds.py)
        ##     haze_coeff[l, s]  haze (if haze): haze factor x number density of Rayleigh species s at the layer's upper
        ##                       level [cm^-3] x layer thickness [cm]
        ## The optical depth of layer l is grey[l] + sum_s haze_coeff[l, s] * sigma_s(wavelength) [sigma in cm^2].
        ctp = parameters.get('opaque_cloud_top_pressure', None) if deck else None
        finite = parameters.get('gray_cloud', None) if deck else None
        factor = parameters.get('haze_factor', None) if ( self.haze and haze ) else None
        p_desc = self.pressures[::-1]
        n = p_desc.size
        grey, haze_coeff = None, None
        if factor is not None and self.rayleigh_species:
            number_density = p_desc * 1e6 / ( bu.BOLTZMANN_K * temperatures[::-1] )
            dz = np.diff(altitude)
            haze_coeff = np.empty((n - 1, len(self.rayleigh_species)))
            for k, sp in enumerate(self.rayleigh_species):
                x = ( np.asarray(vmr.get(sp, 0.), dtype=float) * np.ones(n) )[::-1]
                haze_coeff[:, k] = float(factor) * ( x * number_density )[1:] * dz
        if ctp is not None:
            grey = np.where(p_desc[1:] > float(ctp), OPAQUE_OPTICAL_DEPTH, 0.)
        elif finite is not None:
            grey = clouds.cloud_layer_optical_depths(p_desc, *finite)
        return grey, haze_coeff

    def _cloud_optical_depths(self, grey, haze_coeff, wavelengths):
        ## Layer optical depths [(n_levels - 1) x n_wavelengths, wavenumber order] for BeAR's Python module, from the
        ## terms of _cloud_terms, or [] without clouds.
        if grey is None and haze_coeff is None:
            return []
        tau = np.zeros((self.pressures.size - 1, wavelengths.size))
        if haze_coeff is not None:
            for k, sp in enumerate(self.rayleigh_species):
                tau += haze_coeff[:, k, None] * self._rayleigh_sigma[sp][None, :]
        if grey is not None:
            tau += grey[:, None]
        return np.ascontiguousarray(tau[:, ::-1])

    def calculate_spectrum(self, convolve=False, vmr=None, cia=True, rayleigh=True, cloud=True, **kwargs):
        """Spectrum (wavelengths [micron], transit depth or occultation depth [ppm]) for model_parameters.

        For opacity contributions, vmr replaces the VMRs of the last atmosphere (same temperatures and mean molecular
        weight), and cia/rayleigh/cloud switch these opacities off (rayleigh: Rayleigh scattering and haze; cloud: the
        gray cloud deck)."""
        parameters = self.model_parameters
        if vmr is None:
            atmosphere = self.update_spectral_calculation_parameters(**parameters)
            vmr = atmosphere['vmr']
        else:
            atmosphere = self.last
        temperatures, mmw = atmosphere['temperatures'], atmosphere['mmw']
        engine = self.aux_engine(cia=cia, rayleigh=rayleigh)
        wavelengths = engine['wavelengths']

        gravity = float(parameters['reference_gravity'])
        planet_radius = float(parameters['planet_radius'])
        star_radius = float(parameters['star_radius'])
        reference_pressure = float(parameters['reference_pressure'])
        if not self.pressures[0] * ( 1 - 1e-10 ) <= reference_pressure <= self.pressures[-1] * ( 1 + 1e-10 ):
            raise BeARModelError(f'the reference pressure {reference_pressure} bar is outside the pressure grid '
                                 f'({self.pressures[0]:.1e}-{self.pressures[-1]:.1e} bar)')
        for symbol, info in self.opacity_ranges.items():
            if np.min(temperatures) < info['T'][0] or np.max(temperatures) > info['T'][1]:
                self._warn_once('T_' + symbol, f'Temperatures outside the range of the {symbol} opacity data '
                                f'({info["T"][0]:.0f}-{info["T"][1]:.0f} K) use the opacities at the edge of the table.')

        variable_gravity = self.mode == 'transmission'
        altitude, unbound = bu.altitudes(self.pressures[::-1], temperatures[::-1], mmw[::-1], gravity, planet_radius,
                                         reference_pressure, variable_gravity=variable_gravity)
        if unbound:
            raise BeARModelError('the atmosphere is not gravitationally bound')

        species, mixing = self._bear_mixing_ratios(vmr, mmw)
        grey, haze_coeff = self._cloud_terms(parameters, temperatures, vmr, altitude, deck=cloud, haze=rayleigh)
        p_desc, t_desc = np.ascontiguousarray(self.pressures[::-1]), np.ascontiguousarray(temperatures[::-1])
        if engine['backend'] == 'python':
            cloud_tau = self._cloud_optical_depths(grey, haze_coeff, wavelengths)
        try:
            if engine['backend'] == 'extension' and self.mode == 'transmission':
                spectrum = engine['model'].spectrum(gravity, planet_radius, planet_radius / star_radius, p_desc, t_desc,
                                                    species, mixing, grey, haze_coeff, True, reference_pressure)
            elif engine['backend'] == 'extension':
                ## constant gravity (as bear.OccultationModel); haze_coeff is None (no haze in occultations)
                planet_flux = engine['model'].spectrum(gravity, p_desc, t_desc, species, mixing, grey, False)
            elif self.mode == 'transmission':
                spectrum = engine['model'].calcSpectrum(gravity, planet_radius, planet_radius / star_radius, p_desc,
                                                        t_desc, species, mixing, cloud_tau, True, reference_pressure)
            else:
                ## constant gravity, and radius = distance = 1 (no flux scaling), as in bear.OccultationModel
                planet_flux = engine['model'].calcSpectrum(gravity, 1., 1., p_desc, t_desc, species, mixing, cloud_tau,
                                                           False)
        except RuntimeError as error:
            raise BeARModelError(f'BeAR: {error}')
        if self.mode == 'transmission':
            spectrum = np.flip(np.asarray(spectrum, dtype=float))
        else:
            spectrum = ( np.flip(np.asarray(planet_flux, dtype=float)) / engine['star_flux']
                         * ( planet_radius / star_radius )**2 * 1e6 )
        if np.any(~np.isfinite(spectrum)):
            raise BeARModelError('BeAR returned a non-finite spectrum (a CPU build of BeAR needs the fix for NaN '
                                 'transmission spectra, see the cpu-only branch)')
        if convolve and parameters.get('convolve_resolving_power', None) is not None:
            resolving_power = parameters['convolve_resolving_power']
            if self.mode == 'transmission':
                spectrum = bu.convolve_constant_resolution(wavelengths, spectrum, resolving_power)
            else:
                ## the instrument convolves the planet's and the star's fluxes, not their ratio
                star_flux = engine['star_flux']
                spectrum = ( bu.convolve_constant_resolution(wavelengths, spectrum * star_flux, resolving_power)
                             / bu.convolve_constant_resolution(wavelengths, star_flux, resolving_power) )
        return np.copy(wavelengths), spectrum
