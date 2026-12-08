import os
import re
import json
import hashlib
import warnings
import multiprocessing
import numpy as np

try:
    from petitRADTRANS.chemistry.utils import simplify_species_list
    from petitRADTRANS.chemistry.prt_molmass import get_species_molar_mass
except ImportError:
    pass  # chatak.py already warns if petitRADTRANS is missing.

from .bear_utils import BEAR_SPECIES

## Equilibrium chemistry for chatak.
##
## Backends:
##   - 'easychem': petitRADTRANS' pre-calculated equilibrium chemistry table (computed with easychem).
##   - 'fastchem': FastChem (pyfastchem), either solved for every model ('direct', default) or pre-computed on a
##                 (logZ, C/O, T, P) grid and interpolated ('grid').
##
## Conventions (identical for both backends):
##   - logZ = [M/H]: all elements except H, He (and electrons) are scaled by 10**logZ relative to solar.
##   - CtoO: the C/O number ratio is set by changing O at fixed (metallicity-scaled) C, as in pRT's table.
##   - Element ratios (optional, FastChem direct mode only): priors named XtoY (X, Y element symbols, e.g., NtoO, SitoO,
##                 MgtoSi, NatoH) set the number ratio X/Y by changing X: X = (X/Y) * Y, with Y after logZ, CtoO, and the
##                 other ratios (chains such as SitoO + MgtoSi are applied in order). logZ then scales the elements
##                 that no ratio sets. An element can only be set by one prior; H and He cannot be set.
##   - logPquench: CH4, CO and H2O VMRs are held at their value at the quench pressure for all lower pressures
##                 (same layer rule as pRT's table); the other species are rescaled so that the VMRs sum to 1.
##   - Free (hybrid) species: line-* priors impose vertically constant abundances (VMRs if petit_vmr, otherwise
##                 mass fractions) on top of the equilibrium chemistry; all other species are rescaled by a common
##                 factor so that the abundances sum to 1.
##
## For code='petit', the chemistry is computed inside petitRADTRANS' SpectralModel through its model_functions_map: chatak
## replaces the 'mass_fractions' and 'mean_molar_masses' functions with prt_mass_fractions and prt_mean_molar_masses
## below, which receive the temperature profile computed by the TP function. For code='bear', BeARSpectralModel calls
## InstrumentChemistry.vmr directly (VMRs of the needed species and the mean molar mass of the full network).

CHEMISTRY_MODELS = ('free', 'easychem', 'fastchem')
EQUILIBRIUM_PRIORS = ('logZ', 'CtoO', 'logPquench')
QUENCH_SPECIES = ('CH4', 'CO', 'H2O')
MIN_VMR = 1e-40   # floor before taking logs (grid interpolation)

## Element ratio priors: XtoY with X and Y element symbols (see element_ratio).
ELEMENT_SYMBOLS = frozenset((
    'H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo '
    'Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl '
    'Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og').split())
_ELEMENT_RATIO_PATTERN = re.compile(r'^([A-Z][a-z]?)to([A-Z][a-z]?)$')
FIXED_ELEMENTS = ('H', 'He')     # elements that element ratios cannot set

## Species names whose FastChem names cannot be obtained with convertToHillNotation.
FASTCHEM_SPECIAL_NAMES = {'H-': 'H1-', 'e-': 'e-'}
## FastChem names of BeAR's species (tried when the Hill notation is not a FastChem species, e.g., HCN -> C1H1N1_hcn).
BEAR_FASTCHEM_NAMES = { sp: fc for sp, (fc, _) in BEAR_SPECIES.items() if sp != '13C16O' }

FASTCHEM_DEFAULTS = {
    'mode': 'direct',
    'input_path': None,                     # folder with element_abundances/ and logK/ (default: $FASTCHEM_INPUT_PATH)
    'abundance_file': 'element_abundances/asplund_2009.dat',
    'logK_file': 'logK/logK.dat',
    'cond_file': 'logK/logK_condensates.dat',
    'condensation': None,                   # None (gas only), 'equilibrium' (condensates stay in each layer), or
                                            # 'rainout' (condensed elements are removed from all layers above; the
                                            # model layers are passed to FastChem from the bottom up; direct mode only)
    'elements': None,                       # None: full network; otherwise a reduced network with these elements
    'ions': True,                           # include ions (adds e- to the reduced network)
    'grid_logZ': None,                      # [min, max, n]; default: from the logZ priors in steps of 0.2 dex
    'grid_CtoO': None,                      # [min, max, n]; default: from the CtoO priors in steps of 0.05
    'grid_T': [200., 4000., 50],            # [min, max, n] (log-spaced)
    'grid_nthreads': 1,                     # processes used to compute the grid
}
GRID_STEPS = {'logZ': 0.2, 'CtoO': 0.05}


class ChemistryError(Exception):
    ## Raised when the chemistry of a model cannot be computed (e.g., FastChem failure, free abundances summing to > 1).
    pass


def species_basename(name):
    ## Chemical formula of a pRT species name, e.g., 'CO2.R250' -> 'CO2', '1H2-16O__POKAZATEL' -> 'H2O'.
    ## BeAR species symbols (code='bear') are already chemical formulas (petitRADTRANS is then not needed).
    if name in ('H-', 'e-') or name in BEAR_SPECIES:
        return name
    return simplify_species_list([name])[0]


def molar_mass(species):
    return float(get_species_molar_mass(species))


def cia_components(cia):
    ## Species needed by a collision-induced absorption pair, e.g., 'H2--He' -> ['H2', 'He'].
    return [species_basename(sp) for sp in cia.split('--')]


def species_elements(species):
    ## Elements of a chemical formula, e.g., 'CO2' -> {'C', 'O'}, 'H-' -> {'H'}.
    return { el for el in re.findall(r'[A-Z][a-z]?', species) if el in ELEMENT_SYMBOLS }


# --------------------------------------------------------------------------------------------------------------------
#                                                  Element ratios
# --------------------------------------------------------------------------------------------------------------------

def element_ratio(name):
    ## (X, Y) for an element ratio name 'XtoY' (e.g., 'SitoO' -> ('Si', 'O')), otherwise None.
    match = _ELEMENT_RATIO_PATTERN.match(name)
    if match is None or match.group(1) not in ELEMENT_SYMBOLS or match.group(2) not in ELEMENT_SYMBOLS:
        return None
    return match.group(1), match.group(2)


def ratio_elements(name):
    ## (element set by the ratio, reference element): X = ratio * Y, except CtoO, which sets O = C / CtoO (pRT's table).
    x, y = element_ratio(name)
    return ( y, x ) if name == 'CtoO' else ( x, y )


def order_element_ratios(names):
    ## Check a set of element ratios (including CtoO) and return them in the order to apply them: every ratio comes after
    ## the ratio that sets its reference element (e.g., SitoO before MgtoSi).
    setter = {}
    for name in names:
        if element_ratio(name) is None:
            raise ValueError(f'{name!r} is not an element ratio (XtoY with element symbols X and Y).')
        element, reference = ratio_elements(name)
        if element == reference:
            raise ValueError(f'The element ratio {name} relates {element} to itself.')
        if element in FIXED_ELEMENTS:
            raise ValueError(f'The element ratio {name} would set {element}; {" and ".join(FIXED_ELEMENTS)} cannot be '
                             'set by element ratios (use the inverse ratio, e.g., NtoH instead of HtoN).')
        if element in setter:
            raise ValueError(f'The element ratios {setter[element][0]} and {name} both set {element}; only one prior can '
                             f'set an element (CtoO sets O).')
        setter[element] = (name, reference)

    order, done = [], set()
    def visit(element, path):
        if element in done:
            return
        if element in path:
            loop = path[path.index(element):] + [element]
            raise ValueError('The element ratios ' + ', '.join(setter[el][0] for el in loop[:-1]) +
                             f' form a loop ({" -> ".join(loop)}); one of the elements must be a fixed reference.')
        name, reference = setter[element]
        if reference in setter:
            visit(reference, path + [element])
        done.add(element)
        order.append(name)
    for element in setter:
        visit(element, [])
    return order


def normalize_settings(chemistry, settings):
    ## Check the chemistry settings and fill in the defaults (the result is saved in setup.txt).
    if chemistry not in CHEMISTRY_MODELS:
        raise ValueError(f"chemistry must be one of {CHEMISTRY_MODELS}, not {chemistry!r}.")
    settings = {} if settings is None else dict(settings)
    if chemistry in ('free', 'easychem'):
        if len(settings) > 0:
            raise ValueError(f"chemistry_settings are not used with chemistry='{chemistry}' (got {sorted(settings)}).")
        return settings

    unknown = set(settings) - set(FASTCHEM_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown FastChem chemistry_settings: {sorted(unknown)}. Allowed: {sorted(FASTCHEM_DEFAULTS)}.")
    normalized = {key: settings.get(key, value) for key, value in FASTCHEM_DEFAULTS.items()}
    normalized = {key: (list(value) if isinstance(value, tuple) else value) for key, value in normalized.items()}

    if normalized['mode'] not in ('direct', 'grid'):
        raise ValueError(f"FastChem mode must be 'direct' or 'grid', not {normalized['mode']!r}.")
    if normalized['condensation'] not in (None, 'equilibrium', 'rainout'):
        raise ValueError(f"condensation must be None, 'equilibrium', or 'rainout', not {normalized['condensation']!r}.")
    if normalized['mode'] == 'grid' and normalized['condensation'] == 'rainout':
        ## Rainout depletes each layer by the condensation in the layers below it, so it depends on the whole
        ## temperature profile and cannot be tabulated point by point.
        raise ValueError("condensation='rainout' needs FastChem's direct mode (chemistry_settings['mode'] = 'direct'): "
                         "rainout depends on the whole temperature profile, so it cannot be pre-computed on a grid. "
                         "condensation='equilibrium' works in both modes.")
    if normalized['elements'] is not None:
        elements = [str(el) for el in normalized['elements'] if el != 'e-']
        missing = [el for el in ('H', 'He', 'C', 'O') if el not in elements]
        if missing:
            raise ValueError(f"A reduced FastChem network must include H, He, C, and O; missing {missing}.")
        normalized['elements'] = elements
    for key in ('grid_logZ', 'grid_CtoO', 'grid_T'):
        value = normalized[key]
        if value is not None:
            if len(value) != 3 or not value[0] < value[1] or int(value[2]) < 2:
                raise ValueError(f"{key} must be [min, max, n] with min < max and n >= 2, not {value}.")
            normalized[key] = [float(value[0]), float(value[1]), int(value[2])]
    if normalized['grid_CtoO'] is not None and normalized['grid_CtoO'][0] <= 0:
        raise ValueError('grid_CtoO must be positive.')
    if normalized['grid_T'][0] <= 0:
        raise ValueError('grid_T must be positive.')
    normalized['grid_nthreads'] = int(normalized['grid_nthreads'])
    return normalized


# --------------------------------------------------------------------------------------------------------------------
#                                    Post-processing shared by the backends
# --------------------------------------------------------------------------------------------------------------------

def apply_quench(pressures, vmr, mmw, quench_pressure, masses):
    ## Hold CH4, CO and H2O at their quench-pressure VMRs above the quench level (pRT's layer rule), and rescale the
    ## other species so that the VMRs still sum to 1. pressures must be ascending (bar).
    if quench_pressure <= np.min(pressures):
        return vmr, mmw
    q_index = min(np.searchsorted(pressures, quench_pressure), pressures.size - 1)
    above = pressures < quench_pressure
    old_sum, new_sum = np.zeros_like(mmw), np.zeros_like(mmw)
    old_mass, new_mass = np.zeros_like(mmw), np.zeros_like(mmw)
    quenched = {}
    for sp in QUENCH_SPECIES:
        if sp not in vmr:
            continue
        new = np.copy(vmr[sp])
        new[above] = vmr[sp][q_index]
        old_sum += vmr[sp]
        new_sum += new
        old_mass += vmr[sp] * masses[sp]
        new_mass += new * masses[sp]
        quenched[sp] = new
    factor = ( 1. - new_sum ) / ( 1. - old_sum )
    out = { sp: ( quenched[sp] if sp in quenched else x * factor ) for sp, x in vmr.items() }
    return out, factor * ( mmw - old_mass ) + new_mass


def impose_free_species(vmr, mmw, free, masses, free_is_vmr):
    ## Impose free (constant) abundances on top of the equilibrium chemistry; all other species are rescaled by a
    ## common factor so that the abundances sum to 1 (in VMR if free_is_vmr, otherwise in mass fractions).
    shape = np.shape(mmw)
    free = { sp: np.ones(shape) * float(value) for sp, value in free.items() }
    vmr_eq = { sp: ( vmr[sp] if sp in vmr else np.zeros(shape) ) for sp in free }

    if free_is_vmr:
        total_free = np.sum(list(free.values()), axis=0)
        if np.any(total_free >= 1.):
            raise ChemistryError('The VMRs of the free species sum to >= 1.')
        factor = ( 1. - total_free ) / ( 1. - np.sum(list(vmr_eq.values()), axis=0) )
        mmw_new = factor * ( mmw - np.sum([ vmr_eq[sp] * masses[sp] for sp in free ], axis=0) ) \
                  + np.sum([ free[sp] * masses[sp] for sp in free ], axis=0)
        out = { sp: x * factor for sp, x in vmr.items() if sp not in free }
        out.update(free)
        return out, mmw_new

    ## Free abundances are mass fractions: rescale in mass-fraction space.
    w_eq = { sp: vmr_eq[sp] * masses[sp] / mmw for sp in free }
    total_free = np.sum(list(free.values()), axis=0)
    if np.any(total_free >= 1.):
        raise ChemistryError('The mass fractions of the free species sum to >= 1.')
    factor = ( 1. - total_free ) / ( 1. - np.sum(list(w_eq.values()), axis=0) )
    inverse_mmw = factor * ( 1. / mmw - np.sum([ w_eq[sp] / masses[sp] for sp in free ], axis=0) ) \
                  + np.sum([ free[sp] / masses[sp] for sp in free ], axis=0)
    mmw_new = 1. / inverse_mmw
    out = { sp: x * factor * mmw_new / mmw for sp, x in vmr.items() if sp not in free }
    out.update({ sp: free[sp] * mmw_new / masses[sp] for sp in free })
    return out, mmw_new


class InstrumentChemistry(object):
    ## Per-instrument adapter between a chemistry backend (shared by all instruments) and pRT's SpectralModel.
    ## species_names maps the chemical formula of each needed species to the pRT names it is stored under
    ## (e.g., {'CO2': ['CO2.R250'], 'H2': ['H2']}).
    def __init__(self, backend, species_names):
        self.backend = backend
        self.species_names = species_names
        ## pRT shallow-copies model parameters at every call, so the last result is kept in a dict shared by the copies.
        self._shared = {'last': None}
        backend.add_species(list(species_names.keys()) + list(QUENCH_SPECIES))

    @property
    def last(self):
        ## Profiles of the last model: pressures (bar), temperatures (K), VMRs of the needed species, mean molar mass.
        return self._shared['last']

    def mass_fractions(self, pressures, temperatures, logZ, CtoO, logPquench=None, free=None, free_is_vmr=False,
                       ratios=None):
        ## Mass fractions of the needed species, stored under their pRT names (for pRT's SpectralModel).
        vmr, mmw = self.vmr(pressures, temperatures, logZ, CtoO, logPquench=logPquench, free=free,
                            free_is_vmr=free_is_vmr, ratios=ratios)
        masses = self.backend.molar_masses(list(vmr.keys()))
        mass_fractions = {}
        for sp, names in self.species_names.items():
            w = vmr[sp] * masses[sp] / mmw
            for name in names:
                mass_fractions[name] = np.copy(w)
        return mass_fractions

    def vmr(self, pressures, temperatures, logZ, CtoO, logPquench=None, free=None, free_is_vmr=False, ratios=None):
        ## VMRs of the needed species and the mean molar mass of the full network (for BeAR, and for mass_fractions).
        pressures = np.asarray(pressures, dtype=float).ravel()
        temperatures = np.asarray(temperatures, dtype=float).ravel()
        if np.any(~np.isfinite(temperatures)) or np.any(temperatures <= 0):
            raise ChemistryError('Non-physical temperature profile.')

        vmr, mmw = self.backend.equilibrium(pressures, temperatures, logZ, CtoO, ratios=ratios)
        masses = self.backend.molar_masses(list(vmr.keys()) + list(free.keys() if free else []))
        if logPquench is not None:
            vmr, mmw = apply_quench(pressures, vmr, mmw, 10**logPquench, masses)
        if free:
            vmr, mmw = impose_free_species(vmr, mmw, free, masses, free_is_vmr)

        vmr = { sp: np.maximum(vmr.get(sp, np.zeros_like(mmw)), 0.) for sp in self.species_names }
        if np.any(~np.isfinite(mmw)) or any(np.any(~np.isfinite(x)) for x in vmr.values()):
            raise ChemistryError('Non-finite abundances.')

        self._shared['last'] = {'pressures': pressures, 'temperatures': temperatures, 'vmr': vmr, 'mmw': mmw,
                                'parameters': {'logZ': logZ, 'CtoO': CtoO, 'ratios': dict(ratios) if ratios else None}}
        return vmr, mmw


## Model functions for pRT's SpectralModel (module-level so that the SpectralModel stays picklable).
## pRT orders the model functions by their argument names: mass fractions are computed after the temperatures.
def prt_mass_fractions(pressures, temperatures, chatak_chemistry, chatak_chemistry_parameters, **kwargs):
    return chatak_chemistry.mass_fractions(pressures, temperatures, **chatak_chemistry_parameters)

def prt_mean_molar_masses(mass_fractions, chatak_chemistry, **kwargs):
    return chatak_chemistry.last['mmw']


class _CachedEquilibrium(object):
    ## Base class of the backends: the chemistry only depends on (pressures, temperatures, logZ, C/O, element ratios), so
    ## the last result is kept and reused. Instruments sharing the temperature profile and chemistry parameters (the usual
    ## case) then compute the chemistry once per likelihood evaluation instead of once per instrument.
    def equilibrium(self, pressures, temperatures, logZ, CtoO, ratios=None):
        ratios = { name: float(value) for name, value in ratios.items() } if ratios else None
        key = (float(logZ), float(CtoO), tuple(sorted(ratios.items())) if ratios else (), len(self.species),
               np.ascontiguousarray(pressures, dtype=float).tobytes(), np.ascontiguousarray(temperatures, dtype=float).tobytes())
        cache = getattr(self, '_last_equilibrium', None)
        if cache is None or cache[0] != key:
            cache = (key, self._equilibrium(pressures, temperatures, logZ, CtoO, ratios))
            self._last_equilibrium = cache
        vmr, mmw = cache[1]
        ## Copies, so that the cached result cannot be modified by the caller.
        return { sp: np.copy(x) for sp, x in vmr.items() }, np.copy(mmw)

    def _drop_cache(self, state):
        state['_last_equilibrium'] = None
        return state


# --------------------------------------------------------------------------------------------------------------------
#                                         pRT pre-calculated table (easychem)
# --------------------------------------------------------------------------------------------------------------------

class PRTTableChemistry(_CachedEquilibrium):
    name = 'easychem'

    def __init__(self):
        self.species = []
        self._masses = {}

    @property
    def table(self):
        from petitRADTRANS.chemistry.pre_calculated_chemistry import pre_calculated_equilibrium_chemistry_table
        if not pre_calculated_equilibrium_chemistry_table._loaded:
            pre_calculated_equilibrium_chemistry_table.load()
        return pre_calculated_equilibrium_chemistry_table

    def bounds(self):
        t = self.table
        return {'logZ': (float(np.min(t.log10_metallicities)), float(np.max(t.log10_metallicities))),
                'CtoO': (float(np.min(t.co_ratios)), float(np.max(t.co_ratios))),
                'T': (float(np.min(t.temperatures)), float(np.max(t.temperatures))),
                'P': (float(np.min(t.pressures)), float(np.max(t.pressures)))}

    def available(self, species):
        return species in self.table.species

    def add_species(self, species):
        for sp in species:
            if sp not in self.species:
                self.species.append(sp)

    def molar_masses(self, species):
        for sp in species:
            if sp not in self._masses:
                self._masses[sp] = molar_mass(sp)
        return {sp: self._masses[sp] for sp in species}

    def prepare(self, **kwargs):
        self.table   # load the table once

    def _equilibrium(self, pressures, temperatures, logZ, CtoO, ratios=None):
        if ratios:
            raise ChemistryError(f"Element ratios ({', '.join(ratios)}) need chemistry='fastchem'.")
        n = pressures.size
        ## interpolate_mass_fractions clips its inputs in place, so pass copies.
        mass_fractions, mmw, _ = self.table.interpolate_mass_fractions(
            co_ratios=np.full(n, float(CtoO)), log10_metallicities=np.full(n, float(logZ)),
            temperatures=np.copy(temperatures), pressures=np.copy(pressures), full=True)
        mmw = np.asarray(mmw, dtype=float).ravel()
        species = [sp for sp in self.species if sp in mass_fractions]
        masses = self.molar_masses(species)
        vmr = { sp: np.asarray(mass_fractions[sp], dtype=float).ravel() * mmw / masses[sp] for sp in species }
        return vmr, mmw

    def __getstate__(self):
        return self._drop_cache(self.__dict__.copy())


# --------------------------------------------------------------------------------------------------------------------
#                                                   FastChem
# --------------------------------------------------------------------------------------------------------------------

def fastchem_input_files(settings):
    ## Absolute paths of the FastChem input files.
    base = settings['input_path'] or os.environ.get('FASTCHEM_INPUT_PATH', None)
    files = {}
    for key in ('abundance_file', 'logK_file', 'cond_file'):
        path = os.path.expanduser(settings[key])
        if not os.path.isabs(path):
            if base is None:
                raise ValueError(f"FastChem {key} '{path}' is relative but no input folder is known: set "
                                 "chemistry_settings['input_path'] or the FASTCHEM_INPUT_PATH environment variable "
                                 "to FastChem's input/ folder (containing element_abundances/ and logK/).")
            path = os.path.join(os.path.expanduser(base), path)
        files[key] = path
    for key in ('abundance_file', 'logK_file') + (('cond_file',) if settings['condensation'] else ()):
        if not os.path.exists(files[key]):
            raise FileNotFoundError(f'FastChem {key} not found: {files[key]}')
    if not settings['condensation']:
        files['cond_file'] = None
    return files


def _read_species_blocks(path):
    ## Split a FastChem logK file into (header comment lines, [(elements, lines of one species)]).
    header, blocks = [], []
    with open(path, 'r') as f:
        lines = f.readlines()
    i = 0
    while i < len(lines) and ( lines[i].startswith('#') or not lines[i].strip() ):
        if lines[i].startswith('#'):
            header.append(lines[i])
        i += 1
    while i < len(lines):
        line = lines[i]
        if line.startswith('#') or not line.strip():
            i += 1
            continue
        elements = line.split(':')[1].split('#')[0].split()[::2]
        block = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith('#'):
            block.append(lines[i])
            i += 1
        blocks.append((elements, block))
    return header, blocks


def build_reduced_network(files, elements, ions, out_dir):
    ## FastChem's create_custom_compilation procedure: keep the elements in the list and all gas (and condensate)
    ## species made only of these elements. Ions are kept if e- is in the list (ions=True).
    elements = list(elements) + ( ['e-'] if ions else [] )
    os.makedirs(out_dir, exist_ok=True)
    tag = hashlib.sha1(json.dumps(sorted(elements)).encode()).hexdigest()[:8]
    out = {}

    abundance_lines = []
    found = set()
    with open(files['abundance_file'], 'r') as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                abundance_lines.append(line)
            elif line.split()[0] in elements:
                abundance_lines.append(line)
                found.add(line.split()[0])
    missing = set(elements) - found
    if missing:
        raise ValueError(f"Elements {sorted(missing)} are not in the FastChem abundance file {files['abundance_file']}.")
    out['abundance_file'] = os.path.join(out_dir, f'element_abundances_{tag}.dat')
    with open(out['abundance_file'], 'w') as f:
        f.writelines(abundance_lines)

    for key in ('logK_file', 'cond_file'):
        if files.get(key) is None:
            out[key] = None
            continue
        header, blocks = _read_species_blocks(files[key])
        out[key] = os.path.join(out_dir, f'{os.path.splitext(os.path.basename(files[key]))[0]}_{tag}.dat')
        with open(out[key], 'w') as f:
            f.writelines(header)
            for species_elements, block in blocks:
                if all(el in elements for el in species_elements):
                    f.writelines(block)
                    f.write('\n')
    return out


class _FastChemSolver(object):
    ## Thin wrapper around a pyfastchem.FastChem object (not picklable; created where it is used).
    def __init__(self, files, condensation, species):
        import pyfastchem
        self.pyfastchem = pyfastchem
        if files['cond_file'] is not None:
            self.fc = pyfastchem.FastChem(files['abundance_file'], files['logK_file'], files['cond_file'], 0)
        else:
            self.fc = pyfastchem.FastChem(files['abundance_file'], files['logK_file'], 0)
        self.condensation = condensation
        self.solar = np.array(self.fc.getElementAbundances(), dtype=float)
        self.symbols = [self.fc.getElementSymbol(i) for i in range(self.fc.getElementNumber())]
        self.metals = np.array([s not in ('H', 'He', 'e-') for s in self.symbols])
        self._ratio_plans = {}
        self.species = list(species)
        self.index = [self.species_index(sp) for sp in self.species]
        missing = [sp for sp, i in zip(self.species, self.index) if i is None]
        if missing:
            raise ValueError(f'Species {missing} are not in the FastChem network.')
        self.weights = np.array([self.fc.getGasSpeciesWeight(i) for i in self.index])

    def species_index(self, species):
        name = FASTCHEM_SPECIAL_NAMES.get(species, None) or self.fc.convertToHillNotation(species)
        index = self.fc.getGasSpeciesIndex(name)
        if index == self.pyfastchem.FASTCHEM_UNKNOWN_SPECIES and species in BEAR_FASTCHEM_NAMES:
            ## e.g., HCN is C1H1N1_hcn in FastChem (BeAR's species table)
            index = self.fc.getGasSpeciesIndex(BEAR_FASTCHEM_NAMES[species])
        return None if index == self.pyfastchem.FASTCHEM_UNKNOWN_SPECIES else index

    def element_index(self, element):
        index = self.fc.getElementIndex(element)
        return None if index == self.pyfastchem.FASTCHEM_UNKNOWN_SPECIES else index

    def ratio_plan(self, names):
        ## Element ratios (CtoO and the given ones) in the order to apply them, as (name, index of the element set,
        ## index of the reference element, inverse). Raises ValueError if an element is not in the network.
        key = tuple(sorted(set(names) - {'CtoO'}))
        if key not in self._ratio_plans:
            plan = []
            for name in order_element_ratios(('CtoO',) + key):
                element, reference = ratio_elements(name)
                for el in (element, reference):
                    if self.element_index(el) is None:
                        raise ValueError(f'The element {el} of the {name} prior is not in the FastChem network.')
                plan.append((name, self.element_index(element), self.element_index(reference), name == 'CtoO'))
            self._ratio_plans[key] = plan
        return self._ratio_plans[key]

    def element_abundances(self, logZ, CtoO, ratios=None):
        ## Element abundances (number densities relative to the total, FastChem's convention): solar, metals scaled by
        ## 10**logZ, then CtoO and the element ratios applied in order.
        values = dict(ratios) if ratios else {}
        values['CtoO'] = CtoO
        abundances = np.copy(self.solar)
        abundances[self.metals] *= 10**logZ
        for name, i, j, inverse in self.ratio_plan(values.keys()):
            value = float(values[name])
            if not ( np.isfinite(value) and value > 0 ):
                raise ChemistryError(f'The element ratio {name} must be positive (got {value}).')
            abundances[i] = abundances[j] / value if inverse else abundances[j] * value
        return abundances

    def solve(self, temperatures, pressures, logZ, CtoO, ratios=None):
        ## Returns (VMRs [n_points, n_species], mean molecular weight [n_points], number of non-converged calls).
        ## The points form one atmospheric profile when condensation='rainout' (any pressure order).
        self.fc.setElementAbundances(self.element_abundances(logZ, CtoO, ratios))
        temperatures = np.asarray(temperatures, dtype=float)
        pressures = np.asarray(pressures, dtype=float)

        ## FastChem's rainout processes the points in array order and removes the condensed elements from all later
        ## points, so the layers must go from the bottom (highest pressure) to the top. pRT's order is the reverse:
        ## sort here and restore the original order of the results below.
        order = np.argsort(-pressures, kind='stable') if self.condensation == 'rainout' else None
        inp, out = self.pyfastchem.FastChemInput(), self.pyfastchem.FastChemOutput()
        inp.temperature = temperatures if order is None else temperatures[order]
        inp.pressure = pressures if order is None else pressures[order]
        if self.condensation == 'equilibrium':
            inp.equilibrium_condensation = True
        elif self.condensation == 'rainout':
            inp.rainout_condensation = True
        flag = self.fc.calcDensities(inp, out)
        if flag not in (self.pyfastchem.FASTCHEM_SUCCESS, self.pyfastchem.FASTCHEM_NO_CONVERGENCE):
            raise ChemistryError(f'FastChem failed: {self.pyfastchem.FASTCHEM_MSG[flag]}')

        densities = np.asarray(out.number_densities, dtype=float)
        vmr = densities[:, self.index] / np.sum(densities, axis=1)[:, None]
        mmw = np.asarray(out.mean_molecular_weight, dtype=float)
        if order is not None:
            inverse = np.empty_like(order)
            inverse[order] = np.arange(order.size)
            vmr, mmw = vmr[inverse], mmw[inverse]
        return vmr, mmw, int(flag == self.pyfastchem.FASTCHEM_NO_CONVERGENCE)


## Per-process caches. Samplers running in parallel pickle the model (and this backend) for the worker processes;
## the FastChem objects and grids are not pickled but re-created (FastChem) or re-loaded (grid) once per process.
_SOLVER_CACHE = {}
_GRID_CACHE = {}

def _cached_solver(files, condensation, species):
    key = (tuple(sorted((k, v) for k, v in files.items())), condensation, tuple(species))
    if key not in _SOLVER_CACHE:
        _SOLVER_CACHE[key] = _FastChemSolver(files, condensation, species)
    return _SOLVER_CACHE[key]

def _cached_grid(path):
    if path not in _GRID_CACHE:
        data = np.load(path)
        _GRID_CACHE[path] = {'logZ': data['logZ'], 'CtoO': data['CtoO'], 'logT': data['logT'],
                             'pressures': data['pressures'], 'values': data['values'], 'species': list(data['species'])}
    return _GRID_CACHE[path]

## Grid computation in worker processes (each worker creates its own FastChem object).
_GRID_SOLVER = None

def _grid_worker_init(files, condensation, species):
    global _GRID_SOLVER
    _GRID_SOLVER = _FastChemSolver(files, condensation, species)

def _grid_worker_task(args):
    logZ, CtoO, temperatures, pressures = args
    vmr, mmw, not_converged = _GRID_SOLVER.solve(temperatures, pressures, logZ, CtoO)
    return vmr, mmw, not_converged


class FastChemChemistry(_CachedEquilibrium):
    name = 'fastchem'

    def __init__(self, settings, work_dir=None, verbose=False, molar_mass=None):
        ## molar_mass: molar masses of species outside the FastChem network (default: petitRADTRANS' table; code='bear'
        ## uses BeAR's species table).
        self.molar_mass_function = molar_mass
        self.settings = settings
        self.work_dir = work_dir
        self.verbose = verbose
        self.species = []
        self._masses = {}
        self._solver = None
        self.files = fastchem_input_files(settings)
        if settings['elements'] is not None:
            if work_dir is None:
                raise ValueError('A reduced FastChem network needs an output folder (pout).')
            self.files = build_reduced_network(self.files, settings['elements'], settings['ions'], work_dir)
        self._network = None
        self.grid_path = None
        self._warned = set()
        self.not_converged = 0

    def _warn_once(self, key, message):
        if key not in self._warned:
            self._warned.add(key)
            warnings.warn(message)

    @property
    def grid(self):
        return _cached_grid(self.grid_path) if self.grid_path is not None else None

    def available(self, species):
        return self.network.species_index(species) is not None

    def add_species(self, species):
        for sp in species:
            if sp not in self.species:
                if self.grid_path is not None:
                    raise RuntimeError('Cannot add species after the FastChem grid has been computed.')
                self.species.append(sp)
                self._solver = None

    def molar_masses(self, species):
        for sp in species:
            if sp not in self._masses:
                if self.available(sp):
                    self._masses[sp] = float(self.network.fc.getGasSpeciesWeight(self.network.species_index(sp)))
                else:
                    self._masses[sp] = ( self.molar_mass_function or molar_mass )(sp)
        return {sp: self._masses[sp] for sp in species}

    @property
    def solver(self):
        if self._solver is None:
            self._solver = _cached_solver(self.files, self.settings['condensation'], self.species)
        return self._solver

    def __getstate__(self):
        ## pyfastchem objects cannot be pickled (e.g., for multiprocessing); they are re-created when needed.
        state = self.__dict__.copy()
        state['_solver'] = None
        state['_network'] = None
        return self._drop_cache(state)

    def prepare(self, pressures=None, ranges=None):
        self.molar_masses(self.species)
        if self.settings['mode'] == 'grid':
            self._prepare_grid(np.asarray(pressures, dtype=float), ranges or {})

    @property
    def network(self):
        ## FastChem object without output species (element and species look-ups).
        if self._network is None:
            self._network = _cached_solver(self.files, self.settings['condensation'], [])
        return self._network

    def check_element_ratios(self, names):
        ## Check at setup that element ratio priors can be used: direct mode, consistent ratios, elements in the network.
        names = [name for name in names if name != 'CtoO']
        if not names:
            return
        if self.settings['mode'] != 'direct':
            raise ValueError(f"Element ratio priors ({', '.join(names)}) are only supported in FastChem's direct mode "
                             "(chemistry_settings['mode'] = 'direct'), not in grid mode.")
        try:
            self.network.ratio_plan(names)
        except ValueError as error:
            if self.settings['elements'] is not None:
                raise ValueError(f"{error} Add it to chemistry_settings['elements'] (reduced network: "
                                 f"{self.settings['elements']}).") from None
            raise

    def element_abundances(self, logZ, CtoO, ratios=None, elements=None):
        ## Abundances of the given elements (default: C, O, and those of the element ratios) as {element: (X/H number
        ## ratio, [X/H] in dex relative to solar)}.
        network = self.network
        if elements is None:
            elements = ['C', 'O']
            for name in ( ratios or {} ):
                elements += [el for el in element_ratio(name) if el not in elements and el not in FIXED_ELEMENTS]
        abundances = network.element_abundances(logZ, CtoO, ratios)
        iH = network.element_index('H')
        result = {}
        for el in elements:
            i = network.element_index(el)
            ratio = abundances[i] / abundances[iH]
            result[el] = (ratio, np.log10(ratio / ( network.solar[i] / network.solar[iH] )))
        return result

    def _equilibrium(self, pressures, temperatures, logZ, CtoO, ratios=None):
        if self.settings['mode'] == 'grid':
            if ratios:
                raise ChemistryError(f"Element ratios ({', '.join(ratios)}) are not supported in FastChem's grid mode.")
            vmr, mmw = self._interpolate_grid(pressures, temperatures, logZ, CtoO)
        else:
            vmr, mmw, not_converged = self.solver.solve(temperatures, pressures, logZ, CtoO, ratios)
            if not_converged:
                self.not_converged += 1
                self._warn_once('convergence', 'FastChem did not fully converge for some models (results are used).')
        return { sp: vmr[:, i] for i, sp in enumerate(self.species) }, mmw

    # ------------------------------------------------------- grid mode
    def _grid_axes(self, ranges):
        axes = {}
        for key in ('logZ', 'CtoO'):
            setting = self.settings['grid_' + key]
            if setting is None:
                if key not in ranges:
                    raise ValueError(f"Cannot set the FastChem grid range of {key} from its priors; "
                                     f"provide chemistry_settings['grid_{key}'] = [min, max, n].")
                lo, hi = ranges[key]
                if not ( np.isfinite(lo) and np.isfinite(hi) ):
                    raise ValueError(f"The prior of {key} is unbounded; provide chemistry_settings['grid_{key}'] = [min, max, n].")
                if hi - lo < GRID_STEPS[key]:
                    lo, hi = lo - GRID_STEPS[key], hi + GRID_STEPS[key]
                    if key == 'CtoO':
                        lo = max(lo, 1e-3)
                n = int(np.ceil(( hi - lo ) / GRID_STEPS[key])) + 1
                setting = [lo, hi, max(n, 2)]
            axes[key] = np.linspace(setting[0], setting[1], int(setting[2]))
        t = self.settings['grid_T']
        axes['logT'] = np.linspace(np.log10(t[0]), np.log10(t[1]), int(t[2]))
        return axes

    def _grid_hash(self, axes, pressures):
        digest = hashlib.sha1()
        for key in ('abundance_file', 'logK_file', 'cond_file'):
            if self.files[key] is not None:
                with open(self.files[key], 'rb') as f:
                    digest.update(f.read())
        digest.update(json.dumps({'species': self.species, 'condensation': self.settings['condensation']}).encode())
        for key in ('logZ', 'CtoO', 'logT'):
            digest.update(np.round(axes[key], 10).tobytes())
        digest.update(np.round(np.log10(pressures), 10).tobytes())
        return digest.hexdigest()[:16]

    def _prepare_grid(self, pressures, ranges):
        axes = self._grid_axes(ranges)
        key = self._grid_hash(axes, pressures)
        work_dir = self.work_dir if self.work_dir is not None else os.getcwd()
        path = os.path.join(work_dir, f'fastchem_grid_{key}.npz')
        if os.path.exists(path):
            if _cached_grid(path)['species'] == self.species:
                self.grid_path = path
                if self.verbose:
                    print(f'Loaded FastChem grid from {path}.')
                return
            _GRID_CACHE.pop(path, None)

        nZ, nC, nT, nP, nS = len(axes['logZ']), len(axes['CtoO']), len(axes['logT']), len(pressures), len(self.species)
        print(f'Computing FastChem grid: {nZ} logZ x {nC} C/O x {nT} T x {nP} P points for {nS} species '
              f'({self.settings["grid_nthreads"]} process(es)); it is cached in {path}.')
        T2d, P2d = np.meshgrid(10**axes['logT'], pressures, indexing='ij')
        T_flat, P_flat = T2d.ravel(), P2d.ravel()
        tasks = [(z, c, T_flat, P_flat) for z in axes['logZ'] for c in axes['CtoO']]
        init_args = (self.files, self.settings['condensation'], self.species)
        if self.settings['grid_nthreads'] > 1:
            with multiprocessing.get_context().Pool(self.settings['grid_nthreads'], initializer=_grid_worker_init,
                                                    initargs=init_args) as pool:
                results = pool.map(_grid_worker_task, tasks)
        else:
            _grid_worker_init(*init_args)
            results = [_grid_worker_task(task) for task in tasks]

        ## values[..., :nS] = log10 VMR, values[..., nS] = mean molecular weight
        values = np.zeros((nZ, nC, nT, nP, nS + 1), dtype=np.float32)
        not_converged = 0
        for k, (vmr, mmw, nc) in enumerate(results):
            iz, ic = divmod(k, nC)
            values[iz, ic, :, :, :nS] = np.log10(np.maximum(vmr, MIN_VMR)).reshape(nT, nP, nS)
            values[iz, ic, :, :, nS] = mmw.reshape(nT, nP)
            not_converged += nc
        if not_converged:
            warnings.warn(f'FastChem did not fully converge for {not_converged} of {len(tasks)} grid calculations.')
        os.makedirs(work_dir, exist_ok=True)
        np.savez(path, logZ=axes['logZ'], CtoO=axes['CtoO'], logT=axes['logT'], pressures=pressures,
                 values=values, species=np.array(self.species))
        _GRID_CACHE[path] = {'logZ': axes['logZ'], 'CtoO': axes['CtoO'], 'logT': axes['logT'], 'pressures': pressures,
                             'values': values, 'species': list(self.species)}
        self.grid_path = path

    @staticmethod
    def _locate(axis, x):
        ## Lower grid index and linear weight of x (clipped to the axis range).
        x = np.clip(x, axis[0], axis[-1])
        i = np.clip(np.searchsorted(axis, x) - 1, 0, len(axis) - 2)
        return i, ( x - axis[i] ) / ( axis[i + 1] - axis[i] )

    def _interpolate_grid(self, pressures, temperatures, logZ, CtoO):
        grid = self.grid
        if grid is None:
            raise RuntimeError('The FastChem grid has not been computed (call prepare first).')
        if len(pressures) != len(grid['pressures']) or not np.allclose(pressures, grid['pressures'], rtol=1e-8):
            raise ChemistryError('The model pressures differ from the pressures of the FastChem grid.')
        logT = np.log10(temperatures)
        for name, value, axis in (('logZ', logZ, grid['logZ']), ('CtoO', CtoO, grid['CtoO']), ('T', logT, grid['logT'])):
            if np.any(value < axis[0] - 1e-10) or np.any(value > axis[-1] + 1e-10):
                self._warn_once(name, f'{name} outside the FastChem grid range is clipped to the grid edge.')

        iz, wz = self._locate(grid['logZ'], logZ)
        ic, wc = self._locate(grid['CtoO'], CtoO)
        it, wt = self._locate(grid['logT'], logT)
        layers = np.arange(len(pressures))
        values = 0.
        for dz, fz in ((0, 1. - wz), (1, wz)):
            for dc, fc in ((0, 1. - wc), (1, wc)):
                for dt, ft in ((0, 1. - wt), (1, wt)):
                    values = values + ( fz * fc * ft )[..., None] * grid['values'][iz + dz, ic + dc, it + dt, layers, :]
        values = np.asarray(values, dtype=float)
        return 10**values[:, :-1], values[:, -1]


def make_backend(chemistry, settings, work_dir=None, verbose=False, molar_mass=None):
    if chemistry == 'easychem':
        return PRTTableChemistry()
    if chemistry == 'fastchem':
        return FastChemChemistry(settings, work_dir=work_dir, verbose=verbose, molar_mass=molar_mass)
    raise ValueError(f'No equilibrium chemistry backend for chemistry={chemistry!r}.')


def write_chemistry_profiles(path, profiles, elements=None):
    ## Save pressure, temperature, mean molar mass, and VMR profiles (InstrumentChemistry.last) as an ASCII table.
    ## elements ({element: (X/H, [X/H])}, see FastChemChemistry.element_abundances) are listed in the footer.
    species = list(profiles['vmr'].keys())
    columns = [profiles['pressures'], profiles['temperatures'], profiles['mmw']] + [profiles['vmr'][sp] for sp in species]
    header = 'pressure_bar temperature_K mean_molar_mass ' + ' '.join(f'VMR_{sp}' for sp in species)
    footer = ''
    if elements:
        footer = 'Element abundances (number ratio X/H, and [X/H] in dex relative to solar):\n' + \
                 '\n'.join(f'{el:<3s} X/H = {ratio:.6e}  [X/H] = {dex:+.4f}' for el, (ratio, dex) in elements.items())
    np.savetxt(path, np.column_stack(columns), header=header, footer=footer, fmt='%.10e')
