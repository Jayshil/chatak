"""Helpers for chatak's BeAR forward models (code='bear').

Nothing here needs petitRADTRANS: code='bear' works without it. The module contains
    - BeAR's species table (symbols, FastChem symbols, molar masses; copied from BeAR's src/chemistry/chem_species.h),
      the CIA/continuum/Rayleigh opacity sources BeAR supports, and how to import BeAR's Python module;
    - the temperature profiles that chatak takes from petitRADTRANS for code='petit' (same formulas);
    - the mean-molecular-weight carrier (see mmw_carrier_vmr);
    - BeAR's Rayleigh cross sections and hydrostatic altitudes (for the haze factor);
    - flux-conserving bin averaging, Gaussian convolution, and the Rackham et al. (2018) contamination factor;
    - reading (and building, from PHOENIX spectra) stellar spectrum grids in BeAR's stellar-grid format.

Units: wavelengths in micron, pressures in bar, temperatures in K, molar masses in g/mol, cgs otherwise.
"""
import os
import re
import sys
import importlib.util
import bisect
import collections
import urllib.request
import warnings

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d


# ----------------------------------------------------------------------------------------------------------------------
#                                                   BeAR species
# ----------------------------------------------------------------------------------------------------------------------

## BeAR's chemical species: symbol -> (FastChem symbol, molar mass [g/mol]), from BeAR's src/chemistry/chem_species.h.
## BeAR only accepts these species in its mixing ratios; the mean molecular weight it computes is
## sum(VMR_i * M_i) over the species it is given (not normalised).
BEAR_SPECIES = {
    'H':      ('H',          1.00784),
    'He':     ('He',         4.002602),
    'C':      ('C',          12.0107),
    'O':      ('O',          15.999),
    'Fe':     ('Fe',         55.845),
    'Fe+':    ('Fe1+',       55.845),
    'Ca':     ('Ca',         40.078),
    'Ti':     ('Ti',         47.867),
    'Ti+':    ('Ti1+',       47.867),
    'H2':     ('H2',         2.01588),
    'H2O':    ('H2O1',       18.01528),
    'CO2':    ('C1O2',       44.01),
    'CO':     ('C1O1',       28.0101),
    'CH4':    ('C1H4',       16.04246),
    'HCN':    ('C1H1N1_hcn', 27.0253),
    'NH3':    ('H3N1',       17.03052),
    'C2H2':   ('C2H2',       26.04),
    'N2':     ('N2',         28.0134),
    'Na':     ('Na',         22.98977),
    'K':      ('K',          39.0983),
    'H2S':    ('H2S1',       34.09099),
    'H-':     ('H1-',        1.00784),
    'TiO':    ('O1Ti1',      63.8664),
    'VO':     ('O1V1',       66.9409),
    'FeH':    ('H1Fe1',      56.853),
    'SH':     ('H1S1',       34.08),
    'MgO':    ('Mg1O1',      40.3044),
    'AlO':    ('Al1O1',      42.981),
    'CaO':    ('Ca1O1',      56.0774),
    'CrH':    ('Cr1H1',      54.0040),
    'MgH':    ('H1Mg1',      26.3209),
    'CaH':    ('Ca1H1',      41.0859),
    'TiH':    ('H1Ti1',      48.87484),
    'OH':     ('H1O1',       17.008),
    'e-':     ('e-',         5.4857990907e-4),
    'V':      ('V',          50.9415),
    'V+':     ('V1+',        50.9415),
    'Mn':     ('Mn',         54.938044),
    'Si':     ('Si',         28.085),
    'Cr':     ('Cr',         51.996),
    'Cr+':    ('Cr1+',       51.996),
    'SiO':    ('O1Si1',      44.08),
    'SiO2':   ('O2Si1',      60.08),
    'SO2':    ('O2S1',       64.066),
    'CS2':    ('C1S2',       76.139),
    'Co':     ('Co',         58.9332),
    'Ni':     ('Ni',         58.6934),
    'Mg':     ('Mg',         24.3050),
    '13C16O': ('C1O1',       28.9982),   # isotopologue; FastChem has no separate 13CO, so it is never taken from FastChem
    'SiS':    ('S1Si1',      60.150),
    'SiH':    ('H1Si1',      29.093),
    'CH':     ('C1H1',       13.01),
    'HCl':    ('Cl1H1',      36.46),
    'ScH':    ('H1Sc1',      47.98),
}

## Collision-induced absorption pairs (chatak's 'X--Y' names): BeAR symbol, default data folder (relative to the
## opacity path; the last part is the folder name in bear_settings['cia_path']), and the species whose abundances are
## needed.
BEAR_CIA = {
    'H2--H2': ('CIA-H2-H2', 'CIA/H2-H2', ('H2',)),
    'H2--He': ('CIA-H2-He', 'CIA/H2-He', ('H2', 'He')),
    'H--He':  ('CIA-H-He',  'CIA/H-He',  ('H', 'He')),
}
## H- bound-free and free-free continuum (given in chatak's cia list as 'H-'); needs no data files.
BEAR_CONTINUUM = {'H-': ('H-', 'Continuum', ('H', 'H-', 'e-'))}
## Species with Rayleigh scattering in BeAR.
BEAR_RAYLEIGH = ('H', 'H2', 'He', 'CO', 'CO2', 'CH4', 'H2O')

## Species that can carry the missing mass of the mean molecular weight (heaviest first), see mmw_carrier_vmr.
CARRIER_CANDIDATES = tuple(sorted((sp for sp in BEAR_SPECIES if sp not in ('13C16O',)),
                                  key=lambda sp: -BEAR_SPECIES[sp][1]))

## Physical constants as in BeAR (src/additional/physical_const.h)
GAS_CONSTANT = 8.314472e7          # erg / K / mol
BOLTZMANN_K = 1.3806504e-16        # erg / K
## Other constants (cgs)
H_PLANCK = 6.62607015e-27
C_LIGHT = 2.99792458e10
SIGMA_SB = 5.670374419e-5


def is_bear_species(species):
    return species in BEAR_SPECIES


def species_molar_mass(species):
    """Molar mass (g/mol) of a BeAR species."""
    if species not in BEAR_SPECIES:
        raise ValueError(f"{species!r} is not a BeAR species; BeAR knows {sorted(BEAR_SPECIES)}.")
    return BEAR_SPECIES[species][1]


def mean_molar_mass(vmr):
    """Mean molar mass sum(X_i M_i) / sum(X_i) of BeAR species (VMRs as numbers or arrays)."""
    total = sum(np.asarray(x, dtype=float) for x in vmr.values())
    return sum(np.asarray(x, dtype=float) * species_molar_mass(sp) for sp, x in vmr.items()) / total


def vmr_to_mass_fractions(vmr):
    """Mass fractions and mean molar mass of BeAR species from their VMRs."""
    mu = mean_molar_mass(vmr)
    return { sp: np.asarray(x, dtype=float) * species_molar_mass(sp) / mu for sp, x in vmr.items() }, mu


def choose_carrier(used):
    """Heaviest BeAR species that is not in `used` (species with opacity, CIA/continuum partners, or species already in
    the mixing ratios)."""
    for sp in CARRIER_CANDIDATES:
        if sp not in used:
            return sp
    raise ValueError('No BeAR species is left to carry the mean molecular weight.')


def mmw_carrier_vmr(vmr, mmw, carrier):
    """VMR of the carrier species that makes BeAR's mean molecular weight equal to mmw.

    BeAR computes the mean molecular weight as sum(X_i M_i) over the species it is given. When the given species do not
    include every species of the atmosphere (e.g., with FastChem), this is too low. Adding the missing mass,
    (mmw - sum(X_i M_i)) / M_carrier, as a species without opacity makes it exact, without changing the number
    densities of the other species (BeAR uses n_total = P / kT). The VMRs then sum to <= 1 as long as the mean molar
    mass of the missing species is <= M_carrier. Returns (carrier VMR, sum of all VMRs)."""
    mass = sum(np.asarray(x, dtype=float) * species_molar_mass(sp) for sp, x in vmr.items())
    x_carrier = np.maximum(( np.asarray(mmw, dtype=float) - mass ) / species_molar_mass(carrier), 0.)
    total = sum(np.asarray(x, dtype=float) for x in vmr.values()) + x_carrier
    return x_carrier, total


# ----------------------------------------------------------------------------------------------------------------------
#                                                Importing BeAR
# ----------------------------------------------------------------------------------------------------------------------

_BEAR_MODULE = None

DEFAULT_BEAR_PATH = os.path.join('~', 'BeAR')


def import_bear(bear_path=None):
    """Import BeAR's compiled Python module (bear.*.so).

    bear_path can be BeAR's root folder, its python/ folder, its python/lib/ folder, or the module file itself; if None,
    the BEAR_PATH environment variable is used, then a module named bear on the Python path, and then ~/BeAR."""
    global _BEAR_MODULE
    if _BEAR_MODULE is not None:
        return _BEAR_MODULE
    path = bear_path or os.environ.get('BEAR_PATH', None)
    if path is None:
        try:
            import bear
            if hasattr(bear, 'TransmissionModel'):
                _BEAR_MODULE = bear
                return bear
        except ImportError:
            pass
        if os.path.isdir(os.path.expanduser(DEFAULT_BEAR_PATH)):
            path = DEFAULT_BEAR_PATH
        else:
            raise ImportError("BeAR's Python module was not found: set bear_settings['bear_path'] (or the BEAR_PATH "
                              f"environment variable) to the BeAR folder (it is not in {DEFAULT_BEAR_PATH} either).")
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(path):
        raise ImportError(f"The BeAR folder {path} (bear_path or BEAR_PATH) does not exist.")
    import importlib.machinery
    suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
    candidates = [path] if os.path.isfile(path) else [os.path.join(path, sub) for sub in ('python/lib', 'lib', '')]
    built = []
    for candidate in candidates:
        if os.path.isfile(candidate):
            files = [candidate]
        elif os.path.isdir(candidate):
            files = [os.path.join(candidate, f) for f in sorted(os.listdir(candidate))
                     if f.startswith('bear.') and f.endswith(('.so', '.pyd'))]
        else:
            files = []
        built += files
        for module_file in files:
            tagged = re.search(r'\.(cpython|cp)-?\d+', os.path.basename(module_file)) is not None
            if not module_file.endswith(suffixes) or ( tagged and not module_file.endswith(suffixes[0]) ):
                continue                      # built for another Python version
            spec = importlib.util.spec_from_file_location('bear', module_file)
            module = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(module)
            except ImportError as error:
                raise ImportError(f"BeAR's module {module_file} could not be loaded: {error}. If a library is missing "
                                  "(e.g., libcudart, libgfortran, or a GLIBCXX version), load the same modules (CUDA, "
                                  "GCC) as for building BeAR, in the same conda environment.") from error
            sys.modules.setdefault('bear', module)
            _BEAR_MODULE = module
            return module
    if built:
        raise ImportError(f"BeAR's module in {path} was built for another Python: {[os.path.basename(f) for f in built]}, "
                          f"but this is Python {sys.version_info.major}.{sys.version_info.minor} (expects *{suffixes[0]}). "
                          "Activate the conda environment that BeAR was built with, or rebuild BeAR (setup_bear.sh) in "
                          "this one.")
    raise ImportError(f"No compiled BeAR module (bear.*.so) found in {path} (looked in python/lib/). Build BeAR's "
                      "Python module first (setup_bear.sh).")


_BEAR_EXT = None


def import_bear_ext():
    """chatak's compiled BeAR extension (chatak._bear_ext, built with bear_ext/build.sh). Returns (module, None), or
    (None, reason) if it is not built or cannot be loaded."""
    global _BEAR_EXT
    if _BEAR_EXT is not None:
        return _BEAR_EXT, None
    try:
        from . import _bear_ext
    except ImportError as error:
        reason = str(error)
        if "No module named" in reason or "cannot import name '_bear_ext'" in reason:
            reason = "chatak's BeAR extension is not built (build it with bear_ext/build.sh)"
        else:
            reason = (f"chatak's BeAR extension could not be loaded: {reason}. If a library is missing, load the same "
                      "modules (CUDA, GCC) as for building it, or rebuild it (bear_ext/build.sh).")
        return None, reason
    _BEAR_EXT = _bear_ext
    return _bear_ext, None


def gpu_sharing_problem():
    """Reason why several processes cannot share the GPU, or None if they can (or if it cannot be checked).

    In the compute mode Exclusive_Process the GPU accepts a single CUDA context, unless the CUDA MPS daemon runs
    (LSF: -gpu "num=1:mode=exclusive_process:mps=yes"); Default (LSF: mode=shared) accepts several. Prohibited accepts
    none. Measured on a V100 (tests/cluster/bear_gpu_sharing.py): with MPS or in shared mode, 8 processes ran without
    errors and gave identical spectra; in Exclusive_Process without MPS, the second process fails."""
    import subprocess
    try:
        query = subprocess.run(['nvidia-smi', '--query-gpu=compute_mode', '--format=csv,noheader'],
                               capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    modes = [line.strip() for line in query.stdout.splitlines() if line.strip()]
    if query.returncode != 0 or not modes:
        return None
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[0].strip()
    mode = modes[int(visible)] if visible.isdigit() and int(visible) < len(modes) else modes[0]
    if mode == 'Prohibited':
        return 'the GPU is in the compute mode Prohibited'
    if mode == 'Exclusive_Process':
        mps = bool(os.environ.get('CUDA_MPS_PIPE_DIRECTORY'))
        if not mps:
            try:
                mps = bool(subprocess.run(['pgrep', '-f', 'nvidia-cuda-mps'], capture_output=True, text=True,
                                          timeout=10).stdout.strip())
            except (OSError, subprocess.SubprocessError):
                mps = False
        if not mps:
            return ('the GPU is in the compute mode Exclusive_Process without MPS, which accepts a single process '
                    '(LSF: use -gpu "num=1:mode=exclusive_process:mps=yes" or mode=shared)')
    return None


def bear_checkout_commit(bear_path=None):
    """Commit of BeAR's git checkout (bear_path, $BEAR_PATH, or ~/BeAR; also a folder or file inside it), or None."""
    path = os.path.abspath(os.path.expanduser(bear_path or os.environ.get('BEAR_PATH', None) or DEFAULT_BEAR_PATH))
    for _ in range(4):
        head = os.path.join(path, '.git', 'HEAD')
        if os.path.isfile(head):
            try:
                with open(head, 'r') as f:
                    ref = f.read().strip()
                if not ref.startswith('ref:'):
                    return ref
                ref = ref.split(None, 1)[1]
                ref_file = os.path.join(path, '.git', ref)
                if os.path.isfile(ref_file):
                    with open(ref_file, 'r') as f:
                        return f.read().strip()
                packed = os.path.join(path, '.git', 'packed-refs')
                if os.path.isfile(packed):
                    with open(packed, 'r') as f:
                        for line in f:
                            parts = line.split()
                            if len(parts) == 2 and parts[1] == ref:
                                return parts[0]
            except OSError:
                return None
            return None
        path = os.path.dirname(path)
    return None


# ----------------------------------------------------------------------------------------------------------------------
#                       Temperature profiles (same formulas as the petitRADTRANS functions used by code='petit')
# ----------------------------------------------------------------------------------------------------------------------
## All functions take pressures in bar (ascending, as chatak's pressure grid) and return temperatures in K.

def guillot_global(pressures, infrared_mean_opacity, gamma, gravities, intrinsic_temperature, equilibrium_temperature,
                   redistribution_coefficient=0.25):
    ## Guillot (2010), Eq. 29, global average (redistribution coefficient 1/4), as petitRADTRANS'
    ## temperature_profile_function_guillot_global.
    tau = infrared_mean_opacity * pressures * 1e6 / gravities
    t_irr = equilibrium_temperature * 2.0**0.5
    return ( 0.75 * intrinsic_temperature**4. * ( 2. / 3. + tau )
             + 0.75 * t_irr**4. * redistribution_coefficient
             * ( 2. / 3. + 1. / gamma / 3.**0.5
                 + ( gamma / 3.**0.5 - 1. / 3.**0.5 / gamma ) * np.exp(-gamma * tau * 3.**0.5) ) )**0.25


def madhu_seager_2009(pressures, log_pressure_points, T_set, alpha_points, beta_points):
    ## Madhusudhan & Seager (2009), as petitRADTRANS' madhu_seager_2009 (based on POSEIDON). log_pressure_points:
    ## [log10 P_min, log10 P1, log10 P2, log10 P3, log10 P_set].
    temperatures = np.zeros_like(pressures)
    pressure_points = 10**np.array(log_pressure_points)
    ln_points = np.log(pressure_points)
    mask_1 = pressures < pressure_points[1]
    mask_2 = ( pressures >= pressure_points[1] ) & ( pressures < pressure_points[3] )
    mask_3 = pressures >= pressure_points[3]
    i_set = np.argmin(np.abs(pressures - pressure_points[4]))
    ln_p = np.log(pressures)
    ln_p_min = ln_points[0]
    ln_p_set_i = np.log(pressures[i_set])
    a, b = alpha_points, beta_points

    if ln_points[4] >= ln_points[3]:
        t3 = T_set
        t2 = t3 - ( ( 1.0 / a[1] ) * ( ln_points[3] - ln_points[2] ) )**( 1 / b[1] )
        t1 = t2 + ( ( 1.0 / a[1] ) * ( ln_points[1] - ln_points[2] ) )**( 1 / b[1] )
        t0 = t1 - ( ( 1.0 / a[0] ) * ( ln_points[1] - ln_p_min ) )**( 1 / b[0] )
    elif ln_points[4] >= ln_points[1]:
        t2 = T_set - ( ( 1.0 / a[1] ) * ( ln_p_set_i - ln_points[2] ) )**( 1 / b[1] )
        t1 = t2 + ( ( 1.0 / a[1] ) * ( ln_points[1] - ln_points[2] ) )**( 1 / b[0] )
        t3 = t2 + ( ( 1.0 / a[1] ) * ( ln_points[3] - ln_points[2] ) )**( 1 / b[1] )
        t0 = t1 - ( ( 1.0 / a[0] ) * ( ln_points[1] - ln_p_min ) )**( 1 / b[0] )
    else:
        t0 = T_set - ( ( 1.0 / a[0] ) * ( ln_p_set_i - ln_p_min ) )**( 1 / b[0] )
        t1 = t0 + ( ( 1.0 / a[0] ) * ( ln_points[1] - ln_p_min ) )**( 1 / b[0] )
        t2 = t1 - ( ( 1.0 / a[1] ) * ( ln_points[1] - ln_points[2] ) )**( 1 / b[1] )
        t3 = t2 + ( ( 1.0 / a[1] ) * ( ln_points[3] - ln_points[2] ) )**( 1 / b[1] )

    temperatures[mask_1] = t0 + ( ( ln_p[mask_1] - ln_points[0] ) / a[0] )**( 1 / b[0] )
    temperatures[mask_2] = t2 + ( ( ln_p[mask_2] - ln_points[2] ) / a[1] )**( 1 / b[1] )
    temperatures[mask_3] = t3
    return temperatures


def power_law_temperature_profile(press, alpha, T0):
    ## T = T0 (P / P[0])**alpha, as petitRADTRANS' power_law_temperature_profile.
    return T0 * ( press / press[0] )**alpha


def dtdp_temperature_profile(press, num_layer, layer_pt_slopes, t_bottom, top_of_atmosphere_pressure=-3,
                             bottom_of_atmosphere_pressure=3):
    ## Temperature from dlnT/dlnP slopes at num_layer points (Zhang et al. 2023), as petitRADTRANS'
    ## dtdp_temperature_profile; isothermal above top_of_atmosphere_pressure (log10 bar).
    id_sub = np.where(press >= 10**top_of_atmosphere_pressure)
    p_use_sub = press[id_sub]
    num_sub = len(p_use_sub)
    layer_pressures = np.logspace(top_of_atmosphere_pressure, bottom_of_atmosphere_pressure, int(num_layer))
    pt_slopes_sub = interp1d(np.log10(layer_pressures), layer_pt_slopes, 'quadratic')(np.log10(p_use_sub))
    temperatures_sub = np.ones(num_sub) * np.nan
    temperatures_sub[-1] = t_bottom
    for index in range(1, num_sub):
        temperatures_sub[-1 - index] = np.exp(np.log(temperatures_sub[-index]) - pt_slopes_sub[-index]
                                              * ( np.log(p_use_sub[-index]) - np.log(p_use_sub[-1 - index]) ))
    temperatures = np.ones_like(press) * temperatures_sub[0]
    temperatures[id_sub] = np.copy(temperatures_sub)
    return temperatures


## chatak's temperature-profile wrappers (same arguments as those in utils.py, which use petitRADTRANS)
def TP_guillot(pressures, T_int, T_eq, kappa_IR, surf_grav, g, **kwargs):
    return guillot_global(pressures=pressures, infrared_mean_opacity=kappa_IR, gamma=g, gravities=surf_grav,
                          intrinsic_temperature=T_int, equilibrium_temperature=T_eq)

def TP_madhu_seager09(pressures, a1, a2, log10P1, log10P2, log10P3, Tref, b1, b2, log10Pset=1., **kwargs):
    ## log10Pset: log10 of the pressure (bar) where T = Tref (default 10 bar, as utils.MADHU_SEAGER_LOG10PSET).
    return madhu_seager_2009(pressures=pressures,
                             log_pressure_points=[np.log10(pressures[0]), log10P1, log10P2, log10P3, log10Pset],
                             T_set=Tref, alpha_points=[a1, a2], beta_points=[b1, b2])

def TP_power_law(pressures, T0, alpha, **kwargs):
    return power_law_temperature_profile(press=pressures, alpha=alpha, T0=T0)

def TP_gradient(pressures, gradients, Tbottom, Ptop, **kwargs):
    return dtdp_temperature_profile(press=pressures, num_layer=len(gradients), layer_pt_slopes=gradients, t_bottom=Tbottom,
                                    top_of_atmosphere_pressure=Ptop, bottom_of_atmosphere_pressure=np.max(pressures))


def temperature_profile_functions():
    """Temperature-profile functions for code='bear', by chatak's profile name (no petitRADTRANS)."""
    from .utils import TP_isothermal, TP_isothermal_surface, TP_cubic_spline, TP_linear_interpolation
    return {'isothermal': TP_isothermal, 'isosurf': TP_isothermal_surface, 'guillot': TP_guillot,
            'madhu': TP_madhu_seager09, 'powerlaw': TP_power_law, 'tgrad': TP_gradient, 'tcs': TP_cubic_spline,
            'tls': TP_linear_interpolation}


# ----------------------------------------------------------------------------------------------------------------------
#                                   Hydrostatic altitudes and Rayleigh scattering (as BeAR)
# ----------------------------------------------------------------------------------------------------------------------

def _integrate_from_reference_pressure(pressure, f, p_ref):
    ## BeAR's Atmosphere::integrateFromReferencePressure: integral of f dln(p) from p_ref to each level (trapezoidal in
    ## ln p; positive above p_ref). pressure is descending (bottom to top).
    n = len(pressure)
    integral = np.zeros(n)
    if n < 2:
        return integral
    if p_ref <= 0.:
        p_ref = pressure[0]
    k = 0
    while k < n - 2 and pressure[k + 1] >= p_ref:
        k += 1
    weight = np.log(pressure[k] / p_ref) / np.log(pressure[k] / pressure[k + 1])
    f_ref = f[k] + weight * ( f[k + 1] - f[k] )
    integral[k + 1] = 0.5 * ( f_ref + f[k + 1] ) * np.log(p_ref / pressure[k + 1])
    integral[k] = -0.5 * ( f_ref + f[k] ) * np.log(pressure[k] / p_ref)
    for i in range(k + 2, n):
        integral[i] = integral[i - 1] + 0.5 * ( f[i] + f[i - 1] ) * np.log(pressure[i - 1] / pressure[i])
    for i in range(k - 1, -1, -1):
        integral[i] = integral[i + 1] - 0.5 * ( f[i] + f[i + 1] ) * np.log(pressure[i] / pressure[i + 1])
    return integral


def altitudes(pressure, temperature, mmw, gravity, reference_radius, reference_pressure, variable_gravity=True):
    """Altitudes (cm, relative to the bottom level) as computed by BeAR (Atmosphere::calcAltitude and
    calcAltitudeVariableGravity). pressure [bar] descending (bottom to top); gravity and reference_radius at
    reference_pressure [bar]. Returns (altitudes, unbound), unbound being True if the atmosphere is not
    gravitationally bound (variable gravity only)."""
    pressure, temperature, mmw = (np.asarray(a, dtype=float) for a in (pressure, temperature, mmw))
    if variable_gravity:
        integrand = GAS_CONSTANT * temperature / ( mmw * gravity * reference_radius**2 )
        inverse_radius = 1. / reference_radius - _integrate_from_reference_pressure(pressure, integrand, reference_pressure)
        if np.any(inverse_radius <= 0.):
            return np.full(pressure.size, np.nan), True
        radius = 1. / inverse_radius
        return radius - radius[0], False
    scale_height = GAS_CONSTANT * temperature / ( mmw * gravity )
    z = _integrate_from_reference_pressure(pressure, scale_height, reference_pressure)
    return z - z[0], False


def _rayleigh_general(reference_density, refractive_index, king_correction_factor, wavenumber):
    return 24. * np.pi**3 * wavenumber**4 / reference_density**2 \
           * ( ( refractive_index**2 - 1 ) / ( refractive_index**2 + 2 ) )**2 * king_correction_factor


def rayleigh_cross_section(species, wavelength):
    """Rayleigh scattering cross section (cm^2) of a BeAR Rayleigh species at wavelength [micron], with BeAR's formulas
    (src/transport_coeff/species_rayleigh_cross_sections.cpp)."""
    lam = np.asarray(wavelength, dtype=float)
    nu = 1e4 / lam
    sigma = np.zeros_like(lam)
    if species == 'H2':
        n = 13.58e-5 * ( 1. + 7.52e-3 / lam**2 ) + 1.
        return _rayleigh_general(2.651629e19, n, 1.0, nu)
    if species == 'He':
        n = ( 2283. + 1.8102e13 / ( 1.5342e10 - nu**2 ) ) * 1e-8 + 1
        return _rayleigh_general(2.546899e19, n, 1.0, nu)
    if species == 'H':
        f = 0.0912 / lam
        return 8.41e-25 * f**4 + 3.37e-24 * f**6 + 4.71e-22 * f**14
    valid = lam <= 2.0           # BeAR neglects Rayleigh scattering of the molecules beyond 2 micron
    if species == 'CO':
        n = ( 22851. + 0.456e14 / ( 71427.0**2 - nu**2 ) ) * 1e-8 + 1
        sigma[valid] = _rayleigh_general(2.546899e19, n, 1.0, nu)[valid]
    elif species == 'CO2':
        king = 1.1364 + 25.3e-12 * nu**2
        n = ( 5799.25 / ( 128908.9**2 - nu**2 ) + 120.05 / ( 89223.8**2 - nu**2 ) + 5.3334 / ( 75037.5**2 - nu**2 )
              + 4.3244 / ( 67837.7**2 - nu**2 ) + 0.1218145e-6 / ( 2418.136**2 - nu**2 ) ) * 1.1427e3 + 1.0
        sigma[valid] = _rayleigh_general(2.546899e19, n, king, nu)[valid]
    elif species == 'CH4':
        n = ( 46662. + 4.02e-6 * nu**2 ) * 1e-8 + 1
        sigma[valid] = _rayleigh_general(2.546899e19, n, 1.0, nu)[valid]
    elif species == 'H2O':
        a_c = [0.244257733, 0.974634476e-2, -0.373234996e-2, 0.268678472e-3, 0.158920570e-2, 0.245934259e-2,
               0.900704920, -0.166626219e-1]
        delta, theta, l_uv, l_ir = 1.0, 1.0, 0.229202, 5.432937
        king = ( 6 + 3 * 3e-4 ) / ( 6 - 7 * 3e-4 )
        x = lam / 0.589
        a_f = delta * ( a_c[0] + a_c[1] * delta + a_c[2] * theta + a_c[3] * x**2 * theta + a_c[4] * x**-2.
                        + a_c[5] / ( x**2 - l_uv**2 ) + a_c[6] / ( x**2 - l_ir**2 ) + a_c[7] * delta**2 )
        with np.errstate(invalid='ignore'):
            n = np.sqrt(( 2 * a_f + 1 ) / ( 1 - a_f ))
            s = _rayleigh_general(3.34279671749673e+22, n, king, nu)
        sigma[valid] = s[valid]
    else:
        raise ValueError(f'BeAR has no Rayleigh scattering for {species!r}; available: {BEAR_RAYLEIGH}.')
    return sigma


# ----------------------------------------------------------------------------------------------------------------------
#                                        Spectral helpers: binning and convolution
# ----------------------------------------------------------------------------------------------------------------------

def bin_edges(wavelength):
    """Contiguous bin edges (len + 1) of an ascending grid of bin centres (midpoints between neighbours; the outer
    edges are extended by half of the adjacent spacing)."""
    w = np.asarray(wavelength, dtype=float)
    d = np.diff(w)
    return np.concatenate([[w[0] - 0.5 * d[0]], 0.5 * ( w[1:] + w[:-1] ), [w[-1] + 0.5 * d[-1]]])


def bin_average(x, y, edges):
    """Flux-conserving average of y(x) (linear between the points, ascending x) over the bins [edges[i], edges[i+1]].
    Bins are clipped to the range of x; bins outside of it get NaN."""
    x, y, edges = np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(edges, dtype=float)
    cumulative = np.concatenate([[0.], np.cumsum(0.5 * ( y[1:] + y[:-1] ) * np.diff(x))])
    e = np.clip(edges, x[0], x[-1])
    i = np.clip(np.searchsorted(x, e, side='right') - 1, 0, x.size - 2)
    y_e = y[i] + ( y[i + 1] - y[i] ) * ( e - x[i] ) / ( x[i + 1] - x[i] )
    integral = cumulative[i] + 0.5 * ( y[i] + y_e ) * ( e - x[i] )
    width = np.diff(e)
    with np.errstate(invalid='ignore', divide='ignore'):
        average = np.diff(integral) / width
    average[width <= 0] = np.nan
    return average


def convolve_constant_resolution(wavelength, spectrum, resolving_power):
    """Gaussian convolution of a spectrum on a grid of constant resolution (wavelength / step) to the resolving power
    (wavelength / FWHM), as petitRADTRANS' SpectralModel._convolve_constant."""
    w = np.asarray(wavelength, dtype=float)
    input_resolving_power = np.mean(w[1:-1] / ( 0.5 * ( w[2:] - w[:-2] ) ))
    sigma = input_resolving_power / resolving_power / ( 2 * np.sqrt(2 * np.log(2)) )
    return gaussian_filter1d(np.asarray(spectrum, dtype=float), sigma=sigma, mode='reflect')


def planck_lambda(wavelength, temperature):
    """Planck function B_lambda (erg / s / cm^2 / sr / cm) at wavelength [micron]."""
    lam = np.asarray(wavelength, dtype=float) * 1e-4
    with np.errstate(over='ignore'):
        return 2. * H_PLANCK * C_LIGHT**2 / lam**5 / np.expm1(H_PLANCK * C_LIGHT / ( lam * BOLTZMANN_K * temperature ))


# ----------------------------------------------------------------------------------------------------------------------
#                                        Stellar spectrum grids (BeAR's format)
# ----------------------------------------------------------------------------------------------------------------------
## BeAR's stellar-grid format (src/forward_model/stellar_spectrum/stellar_spectrum_grid.cpp): a folder with
## grid_parameters.dat:
##     line 1: effective temperatures [K]
##     line 2: log g values [cgs]
##     line 3: metallicities [M/H]
##     line 4: name of the wavelength file
##     then one line per spectrum: Teff log_g [M/H] file_name
## The wavelength file and the spectra are binary float32 arrays: wavelengths in micron, surface fluxes in W m^-2 micron^-1.

STELLAR_GRID_PARAMETER_FILE = 'grid_parameters.dat'


class StellarGrid(object):
    """Stellar spectrum grid in BeAR's format; spectra are read when first needed and interpolated linearly in Teff
    (and log g and [M/H] if the grid has several values). At most max_loaded spectra are kept in memory (a
    high-resolution grid has several MB per spectrum)."""

    def __init__(self, folder, max_loaded=4):
        self.folder = os.path.abspath(os.path.expanduser(folder))
        path = os.path.join(self.folder, STELLAR_GRID_PARAMETER_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(f'Stellar grid parameter file not found: {path}. Build a grid with '
                                    'chatak.bear_utils.build_phoenix_grid.')
        with open(path, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]
        self.teff = np.array(lines[0].split(), dtype=float)
        self.logg = np.array(lines[1].split(), dtype=float)
        self.metallicity = np.array(lines[2].split(), dtype=float)
        wavelength_file = lines[3].split()[0]
        self.files = {}
        for line in lines[4:]:
            t, g, m, name = line.split()[:4]
            self.files[(float(t), float(g), float(m))] = os.path.join(self.folder, name)
        for t in self.teff:
            for g in self.logg:
                for m in self.metallicity:
                    if (t, g, m) not in self.files:
                        raise ValueError(f'Stellar grid {self.folder} has no spectrum for Teff = {t}, log g = {g}, '
                                         f'[M/H] = {m}.')
        self.wavelength = np.fromfile(os.path.join(self.folder, wavelength_file), dtype=np.float32).astype(float)
        self.max_loaded = max_loaded
        self._axes = [ sorted(float(a) for a in axis) for axis in (self.teff, self.logg, self.metallicity) ]
        self._spectra = collections.OrderedDict()           # least recently used first

    @property
    def teff_range(self):
        return float(np.min(self.teff)), float(np.max(self.teff))

    def _load(self, key):
        if key in self._spectra:
            self._spectra.move_to_end(key)
            return self._spectra[key]
        flux = np.fromfile(self.files[key], dtype=np.float32).astype(float)
        if flux.size != self.wavelength.size:
            raise ValueError(f'Stellar spectrum {self.files[key]} has {flux.size} points; the wavelength grid has '
                             f'{self.wavelength.size}.')
        self._spectra[key] = flux
        while len(self._spectra) > self.max_loaded:
            self._spectra.popitem(last=False)
        return flux

    @staticmethod
    def _bracket(axis, value, name):
        ## Grid values around value and their linear-interpolation weights (plain Python: called in every likelihood
        ## evaluation with stellar contamination).
        axis = sorted(float(a) for a in axis) if not isinstance(axis, list) else axis
        if len(axis) == 1:
            if abs(value - axis[0]) > 1e-8 * max(1., abs(axis[0])):
                raise ValueError(f'The stellar grid only has {name} = {axis[0]} (requested {value}).')
            return [(axis[0], 1.)]
        if not axis[0] <= value <= axis[-1]:
            raise ValueError(f'{name} = {value} is outside the stellar grid range [{axis[0]}, {axis[-1]}].')
        i = min(bisect.bisect_right(axis, value) - 1, len(axis) - 2)
        w = ( value - axis[i] ) / ( axis[i + 1] - axis[i] )
        return [(axis[i], 1. - w), (axis[i + 1], w)]

    def weights(self, teff, logg=None, metallicity=None):
        """Grid spectra ((Teff, log g, [M/H]) keys) and their weights in the linear interpolation at teff, logg, and
        metallicity (the grid's first log g and [M/H] if None)."""
        logg = self.logg[0] if logg is None else logg
        metallicity = self.metallicity[0] if metallicity is None else metallicity
        out = []
        for t, wt in self._bracket(self._axes[0], float(teff), 'Teff'):
            for g, wg in self._bracket(self._axes[1], float(logg), 'log g'):
                for m, wm in self._bracket(self._axes[2], float(metallicity), '[M/H]'):
                    if wt * wg * wm > 0:
                        out.append(((t, g, m), wt * wg * wm))
        return out

    def spectrum(self, teff, logg=None, metallicity=None):
        """Surface flux (W m^-2 micron^-1) on self.wavelength [micron]."""
        flux = 0.
        for key, weight in self.weights(teff, logg, metallicity):
            flux = flux + weight * self._load(key)
        return flux

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_spectra'] = collections.OrderedDict()
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__dict__.setdefault('max_loaded', 4)
        self._spectra = collections.OrderedDict()
        self._axes = [ sorted(float(a) for a in axis) for axis in (self.teff, self.logg, self.metallicity) ]


_GRID_CACHE = {}

def stellar_grid(folder):
    """Cached StellarGrid of a folder."""
    folder = os.path.abspath(os.path.expanduser(folder))
    if folder not in _GRID_CACHE:
        _GRID_CACHE[folder] = StellarGrid(folder)
    return _GRID_CACHE[folder]


class StellarSpectra(object):
    """Stellar spectra for a BeAR model: a StellarGrid at fixed log g and [M/H]. Full spectra (flux) are cached by
    temperature; bin-averaged spectra (binned) are computed from the grid spectra averaged once per set of bins."""

    def __init__(self, folder, logg=None, metallicity=None, max_cache=2, max_bin_sets=32):
        self.folder, self.logg, self.metallicity, self.max_cache = folder, logg, metallicity, max_cache
        self.max_bin_sets = max_bin_sets
        self._cache = {}
        self._binned = {}               # bin edges (bytes) -> {grid spectrum key: bin-averaged grid spectrum}

    @property
    def grid(self):
        return stellar_grid(self.folder)

    @property
    def teff_range(self):
        return self.grid.teff_range

    def flux(self, teff):
        teff = float(teff)
        if teff not in self._cache:
            if len(self._cache) >= self.max_cache:
                self._cache.clear()
            self._cache[teff] = self.grid.spectrum(teff, self.logg, self.metallicity)
        return self.grid.wavelength, self._cache[teff]

    def binned(self, teff, edges):
        """Surface flux averaged over the bins given by edges [micron, ascending].

        Each grid spectrum is averaged over the bins once (and cached for this set of bins); the averaged grid spectra
        are then interpolated in Teff. Averaging and interpolating are both linear, so this equals averaging the
        interpolated spectrum (to rounding), but each call only costs a few operations per bin, however fine the
        stellar grid is (stellar contamination evaluates this at new Tspot/Tfac values in every likelihood call)."""
        edges = np.ascontiguousarray(edges, dtype=float)
        key = edges.tobytes()
        nodes = self._binned.get(key)
        if nodes is None:
            if len(self._binned) >= self.max_bin_sets:
                self._binned.clear()
            nodes = self._binned[key] = {}
        grid = self.grid
        flux = 0.
        for node, weight in grid.weights(teff, self.logg, self.metallicity):
            if node not in nodes:
                nodes[node] = bin_average(grid.wavelength, grid._load(node), edges)
            flux = flux + weight * nodes[node]
        return flux

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_cache'] = {}
        state['_binned'] = {}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__dict__.setdefault('max_bin_sets', 32)
        self._cache, self._binned = {}, {}


def contamination_factor(stellar_spectra, wavelength, T_phot, f_spot=None, T_spot=None, f_fac=None, T_fac=None):
    """Stellar contamination factor epsilon = D_obs / D (Rackham et al. 2018) at the given wavelengths [micron], which are
    the centres of contiguous bins; the stellar spectra are averaged over each bin (as petitRADTRANS'
    rackham_stellar_spot_correction does for code='petit')."""
    wavelength = np.asarray(wavelength, dtype=float)
    order = np.argsort(wavelength)
    edges = bin_edges(wavelength[order])
    photosphere = stellar_spectra.binned(T_phot, edges)
    denominator = np.ones(wavelength.size)
    for fraction, temperature in ((f_spot, T_spot), (f_fac, T_fac)):
        if fraction is None:
            continue
        denominator -= fraction * ( 1. - stellar_spectra.binned(temperature, edges) / photosphere )
    epsilon = np.empty(wavelength.size)
    epsilon[order] = 1. / denominator
    return epsilon


## ------------------------------- Building a grid from PHOENIX spectra (Husser et al. 2013)
PHOENIX_URL = 'https://ftp.gwdg.de/pub/misc/phoenix/HiResFITS/'
PHOENIX_WAVELENGTH_FILE = 'WAVE_PHOENIX-ACES-AGSS-COND-2011.fits'
PHOENIX_TEFF = tuple(range(2300, 7000, 100)) + tuple(range(7000, 12001, 200))


def _phoenix_name(teff, logg, metallicity):
    z = '-0.0' if metallicity == 0 else f'{metallicity:+.1f}'
    return f'PHOENIX-ACES-AGSS-COND-2011/Z{z}/lte{int(teff):05d}-{logg:.2f}{z}.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits'


def _download(url, path, verbose=True):
    if os.path.exists(path):
        return path
    if verbose:
        print(f'Downloading {url}')
    tmp = path + '.part'
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)
    return path


def phoenix_resolving_power(wavelength):
    """Resolving power of the PHOENIX HiRes spectra (Husser et al. 2013) at wavelength [micron]: a step of 0.1 Angstrom
    below 0.3 micron, R = 500,000 at 0.3-2.5 micron, and R = 100,000 at 2.5-5.5 micron. (Their wavelength points are
    about twice as dense: R ~ 500,000-1,000,000 below 2.5 micron and ~200,000 beyond.)"""
    wavelength = np.asarray(wavelength, dtype=float)
    return np.where(wavelength < 0.3, wavelength / 1e-5, np.where(wavelength < 2.5, 5e5, 1e5))


def _resolution_ranges(wavelength, mask):
    ## Contiguous wavelength ranges [(min, max), ...] where mask is True.
    ranges, start = [], None
    for w, m in zip(wavelength, mask):
        if m and start is None:
            start = w
        if not m and start is not None:
            ranges.append((start, previous))
            start = None
        previous = w
    if start is not None:
        ranges.append((start, previous))
    return ranges


def build_phoenix_grid(out_dir, teff=None, teff_range=(2300., 7000.), logg=(4.5,), metallicity=(0.0,),
                       resolution=1e5, wavelength_range=(0.3, 30.), raw_dir=None, keep_raw=True, verbose=True):
    """Build a stellar spectrum grid in BeAR's format from PHOENIX-ACES-AGSS-COND spectra (Husser et al. 2013),
    downloaded from the Goettingen PHOENIX library (about 6 MB per spectrum).

    resolution: the spectra are averaged (flux-conserving) onto a grid of constant resolution (lambda / delta lambda)
    over wavelength_range [micron]; None keeps PHOENIX's own wavelength points (for high-resolution models; about
    1.7 million points, 6.9 MB per spectrum over 0.3-30 micron). PHOENIX's resolving power (phoenix_resolving_power) is
    R = 5000-30000 at 0.05-0.3 micron (a step of 0.1 Angstrom), 500,000 at 0.3-2.5 micron, and 100,000 at 2.5-5.5
    micron; where `resolution` is higher, the grid only interpolates PHOENIX (more points, no more detail), and a
    warning says where. The default, R = 100,000 over 0.3-30 micron, is the highest constant resolution with PHOENIX
    detail everywhere up to 5.5 micron (1.8 MB per spectrum). Beyond 5.5 micron, where PHOENIX ends, the flux is a
    blackbody at Teff scaled to the average PHOENIX flux over 5.0-5.5 micron (an approximation), at `resolution`
    (with None: at R = 100,000).
    Temperatures: `teff` (a list) or all PHOENIX temperatures in teff_range (2300-12000 K are available).
    Returns the StellarGrid."""
    from astropy.io import fits

    teffs = sorted(float(t) for t in teff) if teff is not None else \
            [float(t) for t in PHOENIX_TEFF if teff_range[0] <= t <= teff_range[1]]
    if len(teffs) == 0:
        raise ValueError(f'No PHOENIX temperatures in {teff_range}; available: {PHOENIX_TEFF[0]}-{PHOENIX_TEFF[-1]} K.')
    unknown = [t for t in teffs if int(t) not in PHOENIX_TEFF]
    if unknown:
        raise ValueError(f'No PHOENIX spectra for Teff = {unknown}; available: 2300-7000 K in steps of 100 K, '
                         '7000-12000 K in steps of 200 K.')
    loggs, metallicities = [float(g) for g in np.atleast_1d(logg)], [float(m) for m in np.atleast_1d(metallicity)]
    lo, hi = wavelength_range
    if not 0 < lo < hi:
        raise ValueError(f'wavelength_range must be (min, max) with 0 < min < max, not {wavelength_range}.')
    if resolution is not None and not resolution > 0:
        raise ValueError(f'resolution must be positive (or None for PHOENIX\'s own wavelengths), not {resolution}.')

    out_dir = os.path.abspath(os.path.expanduser(out_dir))
    raw_dir = os.path.join(out_dir, 'raw') if raw_dir is None else os.path.abspath(os.path.expanduser(raw_dir))
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)

    wave_path = _download(PHOENIX_URL + PHOENIX_WAVELENGTH_FILE, os.path.join(raw_dir, PHOENIX_WAVELENGTH_FILE), verbose)
    with fits.open(wave_path) as hdul:
        phoenix_wavelength = np.asarray(hdul[0].data, dtype=float) * 1e-4        # Angstrom -> micron
    if lo < phoenix_wavelength[0]:
        raise ValueError(f'PHOENIX spectra start at {phoenix_wavelength[0]:.3f} micron; increase wavelength_range[0].')
    w_end = phoenix_wavelength[-1]

    ## Output wavelength grid: PHOENIX's points (resolution None) or bin centres of constant resolution, and the bins
    ## beyond PHOENIX's end (blackbody tail)
    if resolution is None:
        keep = ( phoenix_wavelength >= lo ) & ( phoenix_wavelength <= hi )
        native = phoenix_wavelength[keep]
        tail_resolution = float(phoenix_resolving_power(w_end))
        start = w_end
    else:
        tail_resolution = resolution
        start = lo
    n = max(int(np.ceil(np.log(hi / start) * tail_resolution)), 0) if hi > start else 0
    edges = start * np.exp(np.arange(n + 1) / tail_resolution)
    centres = np.sqrt(edges[1:] * edges[:-1])
    if resolution is None:
        inside = np.zeros(centres.size, dtype=bool)
        centres, edges = centres[centres > w_end], edges[np.concatenate([[True], centres > w_end])]
        wavelength = np.concatenate([native, centres])
        tail = np.concatenate([np.zeros(native.size, dtype=bool), np.ones(centres.size, dtype=bool)])
    else:
        inside = edges[1:] <= w_end
        tail = ~inside
        wavelength = centres
        ## Where the requested resolution is above PHOENIX's own, the grid only interpolates PHOENIX
        too_fine = inside & ( resolution > 1.01 * phoenix_resolving_power(centres) )
        if np.any(too_fine):
            ranges = ', '.join(f'{a:.3g}-{b:.3g}' for a, b in _resolution_ranges(centres, too_fine))
            warnings.warn(f'R = {resolution:g} is above the resolution of the PHOENIX spectra at {ranges} micron: '
                          'there the grid only interpolates them (more points, no more detail). Use a lower '
                          'resolution, wavelength_range, or resolution=None (PHOENIX\'s own wavelengths).')

    wavelength_file = 'wavelengths.bin'
    wavelength.astype(np.float32).tofile(os.path.join(out_dir, wavelength_file))
    lines = []
    for t in teffs:
        for g in loggs:
            for m in metallicities:
                name = _phoenix_name(t, g, m)
                raw = os.path.join(raw_dir, os.path.basename(name))
                _download(PHOENIX_URL + name, raw, verbose)
                with fits.open(raw) as hdul:
                    flux = np.asarray(hdul[0].data, dtype=float) * 1e-7      # erg/s/cm^2/cm -> W/m^2/micron
                out = np.zeros(wavelength.size)
                if resolution is None:
                    out[~tail] = flux[keep]
                else:
                    out[inside] = bin_average(phoenix_wavelength, flux, edges[:np.count_nonzero(inside) + 1])
                if np.any(tail):
                    ## Blackbody tail scaled to the PHOENIX flux over the last 0.5 micron
                    reference = ( phoenix_wavelength > w_end - 0.5 )
                    scale = np.mean(flux[reference]) / np.mean(np.pi * planck_lambda(phoenix_wavelength[reference], t) * 1e-7)
                    out[tail] = scale * np.pi * planck_lambda(wavelength[tail], t) * 1e-7
                file_name = f'spectrum_{int(t):05d}_{g:.2f}_{m:+.2f}.bin'
                out.astype(np.float32).tofile(os.path.join(out_dir, file_name))
                lines.append(f'{t:g} {g:g} {m:g} {file_name}')
                if not keep_raw:
                    os.remove(raw)

    with open(os.path.join(out_dir, STELLAR_GRID_PARAMETER_FILE), 'w') as f:
        f.write(' '.join(f'{t:g}' for t in teffs) + '\n')
        f.write(' '.join(f'{g:g}' for g in loggs) + '\n')
        f.write(' '.join(f'{m:g}' for m in metallicities) + '\n')
        f.write(wavelength_file + '\n')
        f.write('\n'.join(lines) + '\n')
    with open(os.path.join(out_dir, 'README.txt'), 'w') as f:
        f.write('Stellar spectrum grid in BeAR\'s format, built by chatak.bear_utils.build_phoenix_grid from\n'
                'PHOENIX-ACES-AGSS-COND-2011 spectra (Husser et al. 2013, A&A 553, A6), '
                + ( f'at their own wavelengths over {lo:g}-{min(hi, w_end):.2f} micron'
                    if resolution is None else f'averaged to R = {resolution:g} over {lo:g}-{hi:g} micron' )
                + f'.\nBeyond {w_end:.2f} micron: blackbody at Teff scaled to the '
                'PHOENIX flux over the last 0.5 micron.\nWavelengths: micron (float32); fluxes: surface flux in '
                'W m^-2 micron^-1 (float32).\n')
    _GRID_CACHE.pop(out_dir, None)
    return stellar_grid(out_dir)
