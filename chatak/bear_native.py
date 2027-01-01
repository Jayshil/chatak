"""BeAR's own retrieval path for chatak (code='bear-native').

With code='bear-native', chatak keeps its front end (data, priors, samplers, outputs) but computes the models with
BeAR's retrieval object (bear.Retrieval of BeAR's Python module): BeAR computes the atmosphere (temperature profile,
chemistry, clouds), the spectrum, the stellar contamination, and the binning to the data, on the GPU with a CUDA build
(use_gpu). chatak only translates its parameter values into BeAR's parameter vector. BeAR is not modified, and
petitRADTRANS is not needed.

Two routes, chosen with bear_settings['likelihood']:
    - 'chatak' (default): BeAR returns the binned spectra (Retrieval.computeModel), and chatak computes the likelihood
      with its own noise model (offsets, sigma_w, linear and non-linear models, GPs).
    - 'bear': BeAR computes the likelihood itself (Retrieval.computeLikelihood). Its noise model has an offset per
      instrument (BeAR's shift_const) and one error inflation for all data (10^x added to the variances), so sigma_w is
      only possible with one instrument, and linear models, non-linear models, and GPs are not.

The atmosphere is the same for all instruments (one BeAR model): instrument-specific atmosphere priors are not possible,
and the instruments are all transmission or all occultation spectra.

Translation of chatak's model (what is not listed raises an error when the data are loaded):
    - Planet: log g from surfgrav, or from mp with the radius rprs x rst; reference radius rprs x rst at the reference
      pressure refP, which must be fixed (BeAR's reference pressure is part of its model configuration).
    - Occultations: BeAR's secondary-eclipse model (OccultationModel): planet surface flux with the short-characteristics
      radiative transfer (no scattering) at constant gravity log g; depth = F_planet / F_star x rprs^2, with both fluxes
      integrated over the data bins first (chatak's code='bear' divides on the model grid and then bins; the difference
      is below 0.2 ppm at R = 400,000). refP has no effect (a free refP prior is an error). The star is BeAR's stellar
      grid model with the grid of bear_settings['stellar_grid'] at star_effective_temperature and the grid's (or
      bear_settings') log g and [M/H]; BeAR interpolates the grid spectra at the model wavelengths. Agreement with
      code='bear' at R = 100,000 (four NIRCam instruments, depths 560-1290 ppm): 0.2-0.5 ppm rms, free and eq, clear,
      opaque and finite decks, isothermal, Guillot and Madhusudhan & Seager profiles.
    - Free chemistry: the line species (line-* priors, VMRs) are BeAR's isoprofiles, and the filling species must be H2
      and He in BeAR's solar ratio (BeAR's H2He background: H2/He = 0.5/0.085114).
    - Equilibrium chemistry (chemistry='fastchem', direct mode, gas phase): BeAR's FastChem module with the same input
      files (also for a reduced network); logZ -> metallicity factor 10**logZ; CtoO (chatak changes O) -> BeAR's O/C
      ratio 1/CtoO; element ratios XtoY -> BeAR's X/Y ratios (BeAR gives X/H relative to the solar value). BeAR rejects
      models for which FastChem does not converge (chatak keeps them).
    - Temperature profiles: isothermal (BeAR's const), tcs (BeAR's cubic B-spline through the points, at least 5; its
      end conditions differ from chatak's cubic spline), tls (BeAR's piecewise linear polynomial, the same as
      chatak's), guillot (BeAR's isotropic Guillot profile with f = 1/4 and T_irr = sqrt(2) Teq: chatak's global
      average), and madhu (BeAR's Madhusudhan & Seager profile, which has b1 = b2 = 0.5 and its temperature T0 at the
      top of the atmosphere; T0 is chatak's temperature at the top level for Tref at log10Pset). The guillot, madhu,
      and tls profiles are the same as chatak's to 1e-12 K.
    - Grey cloud deck (ctp): BeAR's grey cloud, opaque, from just below the first model level with P > ctp to below the
      bottom of the atmosphere. BeAR places its cloud on whole layers (the layer that contains its cloud top is cloudy);
      this choice gives the same deck as chatak's own (opaque at the levels with P > ctp), so ctp has the same meaning
      as with code='bear' and code='petit'.
    - Stellar contamination: BeAR's stellar contamination module with the stellar grid of bear_settings['stellar_grid'],
      with one set of parameters for all instruments (priors without instrument suffix). BeAR samples the stellar
      spectra at the model wavelengths (chatak's own contamination averages them over the model bins).
    - Binning: BeAR integrates the model over each data bin (edges at the midpoints between the data wavelengths, as
      chatak's band integration) with the trapezoidal rule. BeAR adds the bin edges to its model grid, so its grid
      differs from that of code='bear' (and the opacities are sampled at other wavelengths); on the same grid, both
      binnings agree (0.05 ppm rms).
    - Response functions (wav_band, res_func; spectroscopic data): BeAR's filter response of the observation, with
      the detector type (photon-counting: weighted by the wavelength, as chatak). BeAR normalises the filter by its
      integral over the whole filter (it is meant for photometry), not over each bin; for occultations this cancels
      (planet and stellar fluxes are both filtered and binned before their ratio), for transmission spectra chatak
      divides each binned depth by BeAR's binned value of a constant spectrum of 1 (computed once with BeAR's flat-line
      model on the same grid), which gives the response-weighted mean over the bin. Route 'bear' cannot apply this
      correction, so transmission spectra with response functions need route 'chatak'. BeAR applies the response
      before the convolution (chatak's code='bear': after it); the difference is of second order. Photometric data and
      stellar_weighting are not available.
    - Convolution (model(..., convolve=True, resolving_power=...)): BeAR's Gaussian instrument profile with FWHM =
      lambda / R at each data bin centre (BeAR interpolates the FWHM linearly onto its grid, which gives lambda / R at
      every grid point for a constant R). R is one value per instrument or one value per data point (an array; the
      same profile as chatak's convolution for code='petit' and 'bear'). BeAR has no profile outside the outermost bin centres, so chatak adds one bin
      at each end of each instrument (likelihood weight 0, removed from the binned spectra). With convolution, BeAR
      also extends its grid by 5 sigma beyond the data, so the grid differs from that of the model without convolution.
      The high-resolution spectrum (rebin=False) is not convolved.

Ground-based high-resolution data (highres, see highres_model.py):
    - Route 'chatak': one BeAR model for all data, whose grid also covers the high-resolution data (through observations
      without data, which only define the grid), so all data have the same model resolution. chatak shifts, broadens, and
      filters the spectrum and computes the likelihood, as for code='bear'.
    - Route 'bear': BeAR computes the whole likelihood. It reads high-resolution data only from files, so chatak writes a
      BeAR folder (<pout>/bear_native/folder; see _write_folder) with all data and settings. The high-resolution spectrum
      has its own grid and resolution. Differences from chatak's likelihood: BeAR
        * does not remove the level of the planet signal (HighResData.filter has remove_level=False for this), and subtracts
          a quadratic polynomial in pixel (unweighted; masked pixels are left out) from each filtered spectrum
          (row_degree=2);
        * keeps the star at rest in the observatory frame (chatak: at v_sys + v_bary), and interpolates linearly. In eclipses,
          the stellar spectrum is therefore smoothed by 240 km/s by default (highres_settings['star_smoothing']).
      The level that BeAR leaves in the model passes the time filter if the weights of the exposures change: it then looks like a
      signal at all stellar and telluric lines, which the (normalised) data do not have. Eclipses therefore have no phase
      function by default (highres_settings['phase_function']; a warning otherwise), and transits whose transit_weight changes
      (exposures out of transit) are an error: they need route 'chatak'.
      Not possible: clouds (BeAR's high-resolution spectra are always clear), planet velocities beyond ~280 km/s, and
      different velocities, broadening, line scales, noise factors, or resolving powers of several high-resolution data sets.
"""
import copy
import hashlib
import json
import os
import tempfile

import numpy as np
from astropy import constants as con
from astropy import units as u

from . import bear_model
from . import bear_utils as bu
from . import chemistry as chem
from . import clouds
from . import crosscorr
from . import highres_model
from . import stellar_contamination as tlse
from .utils import bin_edges_from_centres

LIKELIHOODS = ('chatak', 'bear')

## BeAR's H2He background (background_chemistry.cpp): H2 and He in the solar ratio 0.5 : 0.085114.
BEAR_H2_HE = {'H2': 0.5, 'He': 0.085114}
H2_HE_TOLERANCE = 1e-3

## Guillot profile: chatak's (petitRADTRANS') global average, i.e. BeAR's isotropic source with f = 1/4
GUILLOT_REDISTRIBUTION = 0.25
## Madhusudhan & Seager (2009) profile: BeAR's exponents beta1 = beta2, and chatak's default log10 P_set [bar]
MADHU_SEAGER_BETA = 0.5
MADHU_SEAGER_LOG10PSET = 1.

## Grey cloud: total optical depth of the deck (finite, for the GPU's float32), and the cloud bottom as a multiple of the
## cloud top pressure (far below the bottom of any atmosphere: the deck extends to the bottom).
CLOUD_OPTICAL_DEPTH = 1e10
CLOUD_BOTTOM_FACTOR = 1e30
## BeAR's cloud top is placed this fraction below a model level (see NativeRetrieval._plan_clouds).
CLOUD_LEVEL_OFFSET = 1e-4

## Prior bounds given to BeAR. chatak samples the parameters and gives BeAR their physical values; BeAR's priors only
## define the number of parameters (BeAR does not check the bounds when computing models or likelihoods).
BEAR_PRIOR_BOUNDS = [-1e300, 1e300]

## Spectral bins of the observation that defines the wavelength grid of forward runs (no data).
FORWARD_BIN_RESOLUTION = 100.

## FastChem settings of chatak's FastChem (pyfastchem's defaults), written into BeAR's FastChem parameter file.
FASTCHEM_PARAMETERS = {'chem_accuracy': 1e-5, 'element_conserve_accuracy': 1e-4, 'max_chem_iterations': 3000,
                       'max_solver_iterations': 3000}

## High-resolution data on route 'bear': BeAR's grid covers the data and Doppler shifts up to this velocity (km/s; hard-coded
## in retrieval_load_observations.cpp), and its GPU likelihood has at most this number of exposures.
BEAR_HIGHRES_VELOCITY = 300.
BEAR_HIGHRES_EXPOSURES = 512
## BeAR's parameters of the high-resolution data: of its velocity broadening module, and of the likelihood
BEAR_BROADENING_PARAMETERS = ('vsini', 'sigma_inst', 'epsilon', 'v_wind')
BEAR_VELOCITY_PARAMETERS = ('kp', 'vsys', 'dphi', 'alpha')

RSUN_CM = ( 1. * u.R_sun ).to(u.cm).value
GM_EARTH_CGS = ( con.G * u.M_earth ).to(u.cm**3 / u.s**2).value


class BeARNativeError(ValueError):
    ## A chatak setting that code='bear-native' cannot translate to BeAR's model.
    pass


def _fixed_value(priors, name):
    prior = priors.get(name, None)
    if prior is None or str(prior['distribution']).lower() != 'fixed':
        return None
    return float(prior['hyperparameters'])


def _abundance_ratio_to_h(abundance_file, element):
    ## Number ratio X/H of the FastChem abundance file (log epsilon, with H = 12).
    eps = {}
    with open(abundance_file, 'r') as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            parts = line.split()
            eps[parts[0]] = float(parts[1])
    if element not in eps or 'H' not in eps:
        raise BeARNativeError(f'Element {element} is not in the FastChem abundance file {abundance_file}.')
    return 10.**( eps[element] - eps['H'] )


def write_fastchem_parameter_file(path, abundance_file, logK_file):
    """FastChem parameter file (the format of the FastChem version in BeAR) for BeAR's equilibrium chemistry."""
    for name in (abundance_file, logK_file):
        if any(c.isspace() for c in name):
            raise BeARNativeError(f'FastChem reads its parameter file word by word, so the path {name!r} must not '
                                  'contain spaces.')
    p = FASTCHEM_PARAMETERS
    with open(path, 'w') as f:
        f.write(f"#element abundance file\n{abundance_file}\n\n"
                f"#species data file\n{logK_file}\n\n"
                f"#accuracy of chemistry iteration\n{p['chem_accuracy']:.1e}\n\n"
                f"#element conservation accuracy\n{p['element_conserve_accuracy']:.1e}\n\n"
                f"#max number of chemistry iterations\n{p['max_chem_iterations']}\n\n"
                f"#max number internal solver iterations\n{p['max_solver_iterations']}\n")
    return path


def _write_file(path, text):
    ## Other processes (MPI, worker processes) can write or read the same file: it is replaced in one step.
    temporary = f'{path}.{os.getpid()}.tmp'
    with open(temporary, 'w') as f:
        f.write(text)
    os.replace(temporary, path)


def _rows(values):
    ## Text of a 2D array, one line per row
    values = np.atleast_2d(values)
    line = ' '.join(['%.9g'] * values.shape[1])
    return ''.join(line % tuple(row) + '\n' for row in values.tolist())


def _toml(value):
    ## A string, a boolean, a number, or a list of strings in TOML
    return json.dumps(value) if isinstance(value, (str, bool, list)) else repr(value)


def _models_toml(name, models):
    return f'{name} = [' + ', '.join('{ model = ' + _toml(m) + ', params = ' + _toml([str(p) for p in params]) + ' }'
                                     for m, params in models) + ']\n'


def highres_patterns(night, order):
    """Time patterns of an order of a HighResData object, as BeAR needs them (exposures, patterns): linearly independent of
    each other and of a constant, which BeAR adds itself. They span, with the constant, the same space as night.basis."""
    u = np.asarray(night.basis[order], dtype=float)
    u = u / np.where(np.any(u != 0, axis=0), np.linalg.norm(u, axis=0), 1.)
    q, s, _ = np.linalg.svd(u - np.mean(u, axis=0), full_matrices=False)
    return q[:, s > 1e-8]


def write_highres_files(folder, name, night, model):
    """Writes a HighResData object (after its filter()) to files in BeAR's high-resolution format, and returns their names:
    one file for each number of time patterns (BeAR has one number per file; its likelihood is the sum over the files). Only
    the used pixels are written. model: the HighResModel (weights of the exposures). BeAR multiplies its model spectrum with
    the background S_hat times these weights: it computes the background from the data (#reinject_model) and has the
    dayside phase function (#phase_function); other weights (transits) are in a #model_scale section."""
    patterns = { k: highres_patterns(night, k) for k in night.orders }
    own = not model.transmission and model.settings['phase_function'] in ('dayside', None)
    names = []
    for n in sorted({ u.shape[1] for u in patterns.values() }):
        orders = [k for k in night.orders if patterns[k].shape[1] == n]
        path = os.path.join(folder, f'highres_{name}_{n}.dat')
        header = (f'#name\n{name}\n#resolving_power\n{night.resolving_power!r}\n#nb_orders\n{len(orders)}\n#nb_exposures\n'
                  f'{night.n_exposures}\n#orbital_phases\n' + ' '.join(repr(float(v)) for v in night.phase) +
                  f'\n#kp_ref\n0\n#vsys_ref\n{night.v_sys!r}\n#barycentric_velocities\n' +
                  ' '.join(repr(float(v)) for v in night.v_bary) + f'\n#filter_model\n1\n#reinject_model\n{int(own)}\n'
                  f"#phase_function\n{int(own and model.settings['phase_function'] == 'dayside')}\n")

        ## The files are large: they are only written if the data have changed
        digest = hashlib.sha1(header.encode())
        for values in (night.good[orders], night.wavelength[orders], night.flux[orders], night.flux_err, model.weight):
            digest.update(b'none' if values is None else np.ascontiguousarray(values).tobytes())
        for k in orders:
            digest.update(np.ascontiguousarray(night.basis[k]).tobytes())
        digest, record = digest.hexdigest(), path + '.sha1'
        names.append(os.path.basename(path))
        if os.path.isfile(path) and os.path.isfile(record):
            with open(record, 'r') as f:
                if f.read().strip() == digest:
                    continue
            _write_file(record, '')

        text = [header]
        for i, k in enumerate(orders):
            use = night.good[k]
            text += [f'#order {i}\n#wavelengths\n', ' '.join(repr(float(v)) for v in 1e3 * night.wavelength[k, use]), '\n#flux\n',
                     _rows(night.flux[k][:, use])]
            if night.flux_err is not None:
                text += ['#flux_uncertainties\n', _rows(night.flux_err[k][:, use])]
        text.append(f'#filtering_basis\n#nb_basis_vectors\n{n}\n')
        for i, k in enumerate(orders):
            text += [f'#order {i}\n#basis_vectors\n'] + [' '.join(repr(float(v)) for v in row) + '\n' for row in patterns[k]]
            if night.flux_err is not None:
                text += ['#uncertainties\n', ' '.join(repr(float(v)) for v in 1. / night._time_weights[k]), '\n']
        if not own:
            text.append('#model_scale\n')
            for i, k in enumerate(orders):
                text += [f'#order {i}\n#scale\n', _rows(model.weight[:, None] * night.background[k][:, night.good[k]])]
        _write_file(path, ''.join(text))
        _write_file(record, digest)
    return names


def grid_slice(wavelength, lo, hi):
    """Slice of the ascending grid wavelength with the points between lo and hi, and the points closest to lo and hi
    (BeAR's grid of a range includes the grid points closest to its edges, also just outside of it)."""
    i0, i1 = np.searchsorted(wavelength, lo, side='left'), np.searchsorted(wavelength, hi, side='right')
    if i0 > 0 and abs(wavelength[i0 - 1] - lo) < abs(wavelength[min(i0, wavelength.size - 1)] - lo):
        i0 -= 1
    if i1 < wavelength.size and abs(wavelength[i1] - hi) < abs(wavelength[i1 - 1] - hi):
        i1 += 1
    return slice(int(i0), int(i1))


## BeAR's GPU convolution (src/CUDA_kernels/convolution_kernels.cu, SpectralBands::convolveSpectrumGPU): one thread per
## grid point in blocks of 256, the union of the block's windows (a "tile", wavelength and spectrum as float) staged in
## shared memory. A tile of more than 48 KB makes BeAR request exactly 96 KB of dynamic shared memory
## (cudaFuncSetAttribute); with the kernel's 8 bytes of static shared memory that exceeds the opt-in limit of a V100
## (98,304 bytes) or T4 (65,536 bytes), and BeAR ends the process ("GPUassert: invalid argument ... convolution_kernels.cu
## 241"). Tiles above 96 KB use the direct kernel (no request). Bug #6 of chatak/Notes/bear_gpu_speed_notes.md.
BEAR_CONVOLUTION_BLOCK = 256
BEAR_CONVOLUTION_DEFAULT_BYTES = 48 * 1024
BEAR_CONVOLUTION_REQUESTED_BYTES = 96 * 1024
BEAR_CONVOLUTION_STATIC_BYTES = 8
BEAR_CONVOLUTION_SOURCE = os.path.join('src', 'CUDA_kernels', 'convolution_kernels.cu')


def _closest_index_descending(values, x, start=0):
    ## BeAR's SpectralGrid::findClosestIndex for its descending wavelength list (std::lower_bound with std::greater from
    ## the iterator start, then the closer of the two neighbours; a tie gives the later one), for arrays x and start.
    neg = -values
    i = np.searchsorted(neg, -np.asarray(x, dtype=float), side='left')
    i = np.minimum(i, values.size - 1)
    start = np.broadcast_to(np.asarray(start), i.shape)
    a, b = values[np.maximum(i - 1, 0)], values[i]
    closest = np.where(np.abs(x - a) < np.abs(x - b), i - 1, i)
    return np.where(i <= start, start, closest)


def bear_convolution_tiles(wavelength, observations):
    """Largest tile of BeAR's GPU convolution, in grid points, of each observation: wavelength is BeAR's grid
    (spectral_grid.wavelength_list, micron, descending); observations are dicts with 'lower' and 'upper' (bin edges,
    ascending, padding bins included) and 'fwhm' (one value per bin, micron). Follows Observation::setObservationEdges,
    SpectralBands::init, setInstrumentProfileFWHW, setConvolutionQuadratureIntervals and convolutionTileSize."""
    wavelength = np.asarray(wavelength, dtype=float)
    wavenumber = 1e4 / wavelength
    tiles = []
    for obs in observations:
        lower, upper = np.asarray(obs['lower'], dtype=float), np.asarray(obs['upper'], dtype=float)
        fwhm = np.asarray(obs['fwhm'], dtype=float)
        ## observation range: the bin edges extended by 5 sigma of the outermost bins; its closest grid points
        red, blue = upper[-1] + 5. * fwhm[-1] / 2.355, lower[0] - 5. * fwhm[0] / 2.355
        first, second = (int(_closest_index_descending(-wavenumber, -1e4 / w)) for w in (red, blue))
        index = np.arange(first, second + 1)
        wl = wavelength[index]
        ## FWHM interpolated linearly between the bin centres, 0 outside of them
        centre = upper - 0.5 * ( upper - lower )
        sigma = np.interp(wl, centre, fwhm, left=0., right=0.) / 2.355
        start = _closest_index_descending(wavelength, wl + 5. * sigma)
        end = _closest_index_descending(wavelength, wl - 5. * sigma, start)
        start, end = np.where(sigma > 0, start, index), np.where(sigma > 0, end, index)
        blocks = np.arange(0, index.size, BEAR_CONVOLUTION_BLOCK)
        tiles.append(int(np.max(np.maximum.reduceat(end, blocks) - np.minimum.reduceat(start, blocks) + 1)))
    return tiles


def gpu_shared_memory_optin(device=0):
    """Largest shared memory per block (bytes) that a kernel can opt in to on the CUDA device (BeAR's: the first
    visible one), from the CUDA driver; None if the driver cannot be asked."""
    import ctypes
    import ctypes.util
    names = ['libcuda.so.1', 'libcuda.so', 'nvcuda.dll', ctypes.util.find_library('cuda')]
    for name in names:
        if not name:
            continue
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        dev, value = ctypes.c_int(), ctypes.c_int()
        ## CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97
        if ( lib.cuInit(0) == 0 and lib.cuDeviceGet(ctypes.byref(dev), int(device)) == 0
             and lib.cuDeviceGetAttribute(ctypes.byref(value), 97, dev) == 0 ):
            return int(value.value)
        return None
    return None


def bear_convolution_request_fixed(bear_module):
    """Whether BeAR's source next to its Python module no longer requests a fixed 96 KB of shared memory for the
    convolution (True), still does (False), or cannot be found (None)."""
    import re
    path = os.path.dirname(os.path.abspath(getattr(bear_module, '__file__', '') or '.'))
    for _ in range(4):
        source = os.path.join(path, BEAR_CONVOLUTION_SOURCE)
        if os.path.isfile(source):
            with open(source, 'r') as f:
                text = f.read()
            return re.search(r'cudaFuncAttributeMaxDynamicSharedMemorySize\s*,\s*convolution_max_shared_bytes\s*\)',
                             text) is None
        path = os.path.dirname(path)
    return None


class NativeRetrieval(object):
    """BeAR retrieval object for the data and model of a chatak.load instance (code='bear-native')."""

    def __init__(self, data, pressures):
        self.settings = data.bear_settings
        self.likelihood = self.settings['likelihood']
        self.use_gpu = bool(self.settings['use_gpu'])
        self.verbose = data.verbose
        self.pressures = np.asarray(pressures, dtype=float)                 # bar, ascending
        self.output_dir = os.path.join(data.pout, 'bear_native')
        os.makedirs(self.output_dir, exist_ok=True)

        self._check_instruments(data)
        self.leader = ( self.instruments + self.highres )[0]
        self.dd = data.data_dict[self.leader]
        self.resolution = float(data.resolution[self.leader])
        self.highres_resolution = float(data.resolution[self.highres[0]]) if self.highres else None
        self.forward = 'FORWARD' in data.mode
        ## High-resolution data in BeAR's likelihood: BeAR reads all data and settings from a folder
        self.use_folder = self.likelihood == 'bear' and len(self.highres) > 0

        ## Translation of the parameters: BeAR's parameter vector is [general | chemistry | temperature | clouds |
        ## modules | observation shifts | error inflation] (BeAR's TransmissionModel::extractParameters); each term is
        ## (BeAR's parameter name, kind, arguments), evaluated by _term (plain data, so that the object can be pickled
        ## for the sampler's worker processes).
        self.terms = []
        self._plan_planet(data)
        first = len(self.terms)
        self._plan_chemistry(data)
        self._plan_temperature(data)
        self.atmosphere_terms = self.terms[first:]
        self._plan_clouds(data)
        self._plan_stellar_contamination(data)
        self._plan_highres(data)
        self._plan_observations(data)
        self._plan_highres_velocities()
        self._plan_noise(data)
        self.opacity = self._opacity(data)

        self._reset()

    def _reset(self):
        ## No BeAR objects yet (in this process)
        self._retrieval, self._retrieval_pid = None, None
        self._grid_wavelengths, self._grid_order = None, None
        self._highres_object, self._structure_object = None, None
        self._highres_parts, self._star_nodes = {}, {}

    # ------------------------------------------------------------------------------------------------ checks
    def _check_instruments(self, data):
        self.instruments, self.highres = list(data.instruments), list(data.highres_instruments)
        instruments = self.instruments + self.highres
        missing = [ins for ins in instruments if data.data_dict[ins]['temperature_profile'] is None]
        if missing:
            raise BeARNativeError(f"code='bear-native' needs a planet model for every instrument, but instruments "
                                  f"{missing} have no temperature profile prior.")
        modes = { ins: 'transmission' if data.data_dict[ins]['petitTrans'] else 'occultation' for ins in instruments }
        if len(set(modes.values())) > 1:
            raise BeARNativeError("code='bear-native' computes one BeAR model for all instruments, so they must all be "
                                  f"transmission or all occultation spectra (modes: {modes}); use code='bear' to fit "
                                  "both together.")
        self.mode = modes[instruments[0]]
        if len(data.spectrum_members) != 1:
            groups = '; '.join(', '.join(members) for members in data.spectrum_members.values())
            raise BeARNativeError("code='bear-native' computes one atmosphere for all instruments (one BeAR model), but "
                                  f"the instruments have different atmospheres or model settings (groups: {groups}). "
                                  "Use the same priors (without instrument suffixes) and settings for all instruments, "
                                  "or code='bear'.")
        for ins in instruments:
            dd = data.data_dict[ins]
            if dd['photometric'] or dd['stellar_weighting']:
                raise NotImplementedError(f"code='bear-native' does not support photometric data or stellar_weighting "
                                          f"yet (instrument {ins}); use code='bear'.")
            if self.likelihood == 'bear' and self.mode == 'transmission' and isinstance(data.wav_band, dict) \
                    and ins in data.wav_band:
                raise BeARNativeError(f"With bear_settings['likelihood'] = 'bear', BeAR computes the likelihood with its "
                                      f"filter response normalised over the whole filter, not over each bin, which is "
                                      f"wrong for transmission spectra with a response function (instrument {ins}); "
                                      "use bear_settings['likelihood'] = 'chatak' (chatak corrects the normalisation).")
            if dd['haze']:
                raise BeARNativeError("The haze factor (hazefac) is not available with code='bear-native' (BeAR's "
                                      "retrieval has no scaled Rayleigh haze); use code='bear'.")
            if dd['cloud_species']:
                raise BeARNativeError("Cloud species (cloud-* priors) are not available with code='bear-native'.")
            if self.likelihood == 'bear' and ( dd['has_LM'] or dd['has_NLM'] or dd['has_GP'] ):
                raise BeARNativeError(f"With bear_settings['likelihood'] = 'bear', BeAR computes the likelihood, which "
                                      f"has no linear models, non-linear models, or GPs (instrument {ins}); use "
                                      "bear_settings['likelihood'] = 'chatak'.")
        if data.composition is not None:
            raise BeARNativeError("clr/dirichlet composition priors are not available with code='bear-native'.")
        if len(data.filling_line) > 0:
            raise BeARNativeError("filling_line is not available with code='bear-native'.")

    def _prior_name(self, data, base):
        ## Name of the prior with first token base that applies to the instruments (global, or with all instruments in
        ## its suffix), or None.
        for pri in data.priors:
            vec = pri.split('_')
            if vec[0] == base and ( len(vec) == 1 or self.leader in vec[1:] ):
                return pri
        return None

    # ------------------------------------------------------------------------------------------------ plan
    def _plan_planet(self, data):
        if self.mode == 'occultation':
            self._plan_occultation(data)
            return
        refP = _fixed_value(data.priors, 'refP')
        if refP is None:
            raise BeARNativeError("code='bear-native' needs a fixed reference pressure (a 'fixed' refP prior): BeAR's "
                                  "reference pressure is part of its model configuration. Fit rprs instead.")
        p_lo, p_hi = self.pressures[0], self.pressures[-1]
        if not p_lo <= refP <= p_hi:
            raise BeARNativeError(f'refP = {refP} bar is outside the pressure range [{p_lo:.1e}, {p_hi:.1e}] bar.')
        self.reference_pressure = refP

        self.terms.append(('log_g', 'log_g_mass' if data.data_dict['mass_fit'] else 'log10', ('surfgrav',)))
        self.terms.append(('reference_radius', 'planet_radius', ()))
        self.terms.append(('star_radius', 'scaled', ('rst', RSUN_CM)))

    def _plan_occultation(self, data):
        ## BeAR's OccultationModel: [log_g, radius_ratio | stellar spectrum | ...]. The planet's flux is computed at
        ## constant gravity without a radius, so refP has no effect; the star is BeAR's stellar grid model at fixed
        ## T_eff, log g, and [M/H] (the grid of bear_settings['stellar_grid'], as for code='bear').
        self.reference_pressure = None
        refP = data.priors.get('refP', None)
        if refP is not None and str(refP['distribution']).lower() != 'fixed':
            raise BeARNativeError("The reference pressure (refP) has no effect on occultation spectra (BeAR computes the "
                                  "planet's flux at constant gravity): fix it or remove the prior.")
        self.terms.append(('log_g', 'log_g_mass' if data.data_dict['mass_fit'] else 'log10', ('surfgrav',)))
        self.terms.append(('radius_ratio', 'value', ('rprs',)))

        folder = self.settings['stellar_grid']
        teff = data.star_effective_temperature
        if folder is None or teff is None:
            raise BeARNativeError("Occultations with code='bear-native' need the stellar grid (bear_settings"
                                  "['stellar_grid']) and star_effective_temperature.")
        self.stellar_spectra, self.star_temperature = data.bear_stellar_spectra(), float(teff)
        grid = self.stellar_spectra.grid
        logg = float(grid.logg[0] if self.settings['star_logg'] is None else self.settings['star_logg'])
        metallicity = float(grid.metallicity[0] if self.settings['star_metallicity'] is None
                            else self.settings['star_metallicity'])
        for name, value, axis in (('T_eff', teff, grid.teff), ('log g', logg, grid.logg),
                                  ('[M/H]', metallicity, grid.metallicity)):
            if not np.min(axis) <= value <= np.max(axis):
                raise BeARNativeError(f'The stellar {name} = {value} is outside the stellar grid ({np.min(axis)} to '
                                      f'{np.max(axis)}; BeAR would clamp it).')
        ## (BeAR's grid model appends '+' instead of '/' to a folder without a trailing '/'.)
        self.stellar_model = ('grid', [folder.rstrip('/') + '/'])
        self.terms.append(('star_t_eff', 'constant', (float(teff),)))
        self.terms.append(('star_log_g', 'constant', (logg,)))
        self.terms.append(('star_metallicity', 'constant', (metallicity,)))

    def _plan_chemistry(self, data):
        dd = self.dd
        if data.chemistry == 'free':
            weights = dd['filling_species_weights']
            if set(dd['filling_species']) != set(BEAR_H2_HE):
                raise BeARNativeError("With code='bear-native' and free chemistry, the filling species must be H2 and He "
                                      f"in BeAR's solar ratio (filling_species = {BEAR_H2_HE}), not "
                                      f"{dict(weights) if weights else dd['filling_species']}.")
            ratio, solar = weights['H2'] / weights['He'], BEAR_H2_HE['H2'] / BEAR_H2_HE['He']
            if abs(ratio / solar - 1.) > H2_HE_TOLERANCE:
                raise BeARNativeError(f"With code='bear-native', H2 and He fill the atmosphere in BeAR's solar ratio "
                                      f"H2/He = {solar:.5f} (filling_species = {BEAR_H2_HE}), but filling_species gives "
                                      f"{ratio:.5f}; BeAR's background has no other ratio. Use code='bear' for other "
                                      "ratios.")
            self.chemistry_models = [('iso', list(dd['line_species'])), ('bg', ['H2He'])]
            for ls in dd['line_species']:
                if ls in dd['log_line_species']:
                    self.terms.append((f'chem_{ls.lower()}_mr', 'pow10', (self._prior_name(data, 'line-log' + ls),)))
                else:
                    self.terms.append((f'chem_{ls.lower()}_mr', 'value', (self._prior_name(data, 'line-' + ls),)))
            self.fastchem_parameter_file = None
            return

        if data.chemistry != 'fastchem':
            raise BeARNativeError(f"code='bear-native' supports chemistry='free' and 'fastchem', not {data.chemistry!r}.")
        settings = data.chemistry_settings
        if settings['mode'] != 'direct':
            raise BeARNativeError("With code='bear-native', BeAR runs FastChem itself for each model: use "
                                  "chemistry_settings['mode'] = 'direct' (chatak's FastChem grid is not used).")
        if settings['condensation'] is not None:
            raise BeARNativeError("BeAR's FastChem chemistry is gas-phase only: use chemistry_settings['condensation'] "
                                  "= None with code='bear-native'.")
        if self._prior_name(data, 'logPquench') is not None:
            raise BeARNativeError("Quenching (logPquench) is not available with code='bear-native'.")
        if dd['free_line_species']:
            raise BeARNativeError("Free species on top of equilibrium chemistry (line-* priors with chemistry='fastchem') "
                                  "are not available with code='bear-native'.")

        files = chem.fastchem_input_files(settings)
        if settings['elements'] is not None:
            files = chem.build_reduced_network(files, settings['elements'], settings['ions'],
                                               os.path.join(self.output_dir, 'fastchem'))
        self.fastchem_parameter_file = write_fastchem_parameter_file(
            os.path.join(self.output_dir, 'fastchem_parameters.dat'), os.path.abspath(files['abundance_file']),
            os.path.abspath(files['logK_file']))

        ## Element ratios in the order chatak applies them (BeAR applies them in the given order, too): CtoO sets O from
        ## C (BeAR's O/C), XtoY sets X from Y (BeAR's X/Y; relative to the solar value when Y is H).
        ratios = chem.order_element_ratios(['CtoO'] + list(data.element_ratios))
        specs = []
        self.terms.append(('fc_metallicity', 'pow10', (self._prior_name(data, 'logZ'),)))
        for name in ratios:
            element, reference = chem.ratio_elements(name)
            specs.append(f'{element}/{reference}')
            prior = self._prior_name(data, name)
            bear_name = f'fc_{element.lower()}_{reference.lower()}_ratio'
            if name == 'CtoO':
                self.terms.append((bear_name, 'inverse', (prior,)))
            elif reference == 'H':
                solar = _abundance_ratio_to_h(files['abundance_file'], element)
                self.terms.append((bear_name, 'scaled', (prior, 1. / solar)))
            else:
                self.terms.append((bear_name, 'value', (prior,)))
        self.chemistry_models = [('eq', [self.fastchem_parameter_file] + specs)]

    def _plan_temperature(self, data):
        profile = self.dd['temperature_profile']
        if profile == 'isothermal':
            name = self._prior_name(data, 'isotemp')
            self.temperature_model = ('const', [])
            self.terms.append(('temperature', 'value', (name,)))
            return
        if profile in ('tcs', 'tls'):
            prefix = 'Tcs' if profile == 'tcs' else 'Tls'
            ## chatak's points go from the top (lowest pressure) to the bottom of the atmosphere, in the order of the
            ## priors; BeAR's go from the bottom to the top.
            names = [pri for pri in data.priors if pri.startswith(prefix)][::-1]
            n = len(names)
            if profile == 'tcs':
                if n < 5:
                    raise BeARNativeError(f"BeAR's cubic B-spline temperature profile needs at least 5 points, but "
                                          f"there are {n} Tcs priors.")
                self.temperature_model = ('cubicbspline', [str(n), 'absolute'])
            else:
                if n < 2:
                    raise BeARNativeError(f'The linear temperature profile needs at least 2 points (Tls priors), not {n}.')
                self.temperature_model = ('poly', [str(n - 1), '1', 'absolute'])
            for k, name in enumerate(names):
                self.terms.append((f'temp_t{k}', 'value', (name,)))
            return
        if profile == 'guillot':
            ## chatak's (pRT's) global average = BeAR's isotropic source with f = 1/4 and T_irr = sqrt(2) T_eq; both use
            ## tau = kappa_IR P / g with BeAR's surface gravity (log_g).
            self.temperature_model = ('guillot', ['isotropic'])
            self.terms.append(('temp_kappa_ir', 'value', (self._prior_name(data, 'kappaIR'),)))
            self.terms.append(('temp_irr', 'scaled', (self._prior_name(data, 'Teq'), np.sqrt(2.))))
            self.terms.append(('temp_int', 'value', (self._prior_name(data, 'Tint'),)))
            self.terms.append(('temp_gamma', 'value', (self._prior_name(data, 'gamma'),)))
            self.terms.append(('temp_f', 'constant', (GUILLOT_REDISTRIBUTION,)))
            return
        if profile == 'madhu':
            ## BeAR's Madhusudhan & Seager (2009) profile has beta1 = beta2 = 1/2 and its temperature T0 at the top of
            ## the atmosphere; chatak's has T = Tref at P_set (log10Pset, 10 bar by default). With beta = 1/2 both are
            ## the same profile, and T0 is chatak's temperature at the top level.
            for name in ('b1', 'b2'):
                prior = self._prior_name(data, name)
                if prior is not None and _fixed_value(data.priors, prior) != MADHU_SEAGER_BETA:
                    raise BeARNativeError(f"BeAR's Madhusudhan & Seager profile has beta1 = beta2 = {MADHU_SEAGER_BETA}: "
                                          f"fix {prior} at {MADHU_SEAGER_BETA} or remove it (or use code='bear').")
            names = { key: self._prior_name(data, key) for key in ('a1', 'a2', 'log10P1', 'log10P2', 'log10P3', 'Tref',
                                                                   'log10Pset') }
            self.temperature_model = ('madhusudhan_seager', [])
            self.terms.append(('temp_t0', 'madhu_t0', (names,)))
            for bear_name, key in (('temp_log_p1', 'log10P1'), ('temp_log_p2', 'log10P2'), ('temp_log_p3', 'log10P3'),
                                   ('temp_alpha1', 'a1'), ('temp_alpha2', 'a2')):
                self.terms.append((bear_name, 'value', (names[key],)))
            return
        raise BeARNativeError(f"The {profile} temperature profile is not available with code='bear-native' (available: "
                              "isothermal, guillot, madhu, tcs, and tls); use code='bear'.")

    def _plan_clouds(self, data):
        self.cloud_models = []
        self.cloud_names = None
        if not self.dd['gray_cloud']:
            return
        self.cloud_models = [('grey', [])]
        if self.dd['cloud_tau']:
            ## Finite gray deck (clouds.py): BeAR's grey cloud with the total optical depth tauc, the top ctp, and the
            ## bottom as a fraction of the top (cbp / ctp, or exp(cth), or e: one scale height), both kept inside the
            ## pressure grid (BeAR writes past its arrays for a cloud top above the grid).
            bottom = self.dd['cloud_bottom']
            self.cloud_names = (self._prior_name(data, 'ctp'), self._prior_name(data, 'tauc'),
                                self._prior_name(data, 'cbp') if bottom == 'cbp' else None,
                                self._prior_name(data, 'cth') if bottom == 'cth' else None)
            self.terms.append(('cloud_optical_depth', 'value', (self.cloud_names[1],)))
            self.terms.append(('cloud_top_pressure', 'finite_cloud', ('top',)))
            self.terms.append(('cloud_bottom_fraction', 'finite_cloud', ('fraction',)))
            return
        self.terms.append(('cloud_optical_depth', 'constant', (CLOUD_OPTICAL_DEPTH,)))
        self.terms.append(('cloud_top_pressure', 'cloud_top', (self._prior_name(data, 'ctp'),)))
        self.terms.append(('cloud_bottom_fraction', 'constant', (CLOUD_BOTTOM_FACTOR,)))

    def _plan_stellar_contamination(self, data):
        self.modules = []
        self.stellar_check = None
        flags = [data.data_dict[ins]['stellar_contamination'] for ins in self.instruments]
        if not any(flags):
            return
        if self.mode == 'occultation':
            raise BeARNativeError("Stellar contamination applies to transmission spectra, not to occultations.")
        specific = [pri for pri in data.priors if pri.split('_')[0] in tlse.STELLAR_CONTAMINATION_PRIORS
                    and len(pri.split('_')) > 1]
        if specific or not all(flags):
            raise BeARNativeError("With code='bear-native', the stellar contamination is the same for all instruments "
                                  f"(BeAR's stellar contamination module): use priors without instrument suffixes "
                                  f"(not {specific}).")
        folder = self.settings['stellar_grid']
        spectra = self.stellar_spectra = data.bear_stellar_spectra()
        grid = spectra.grid
        logg = float(grid.logg[0] if self.settings['star_logg'] is None else self.settings['star_logg'])
        metallicity = float(grid.metallicity[0] if self.settings['star_metallicity'] is None
                            else self.settings['star_metallicity'])
        ## (BeAR's grid model appends '+' instead of '/' to a folder without a trailing '/'.)
        self.modules = [('stellar_contamination', ['grid', folder.rstrip('/') + '/'])]
        self.stellar_check = tlse.StellarContamination(stellar_spectra=spectra)

        self.star_temperature = data.star_effective_temperature
        self.stellar_names = { key: self._prior_name(data, key) for key in tlse.STELLAR_CONTAMINATION_PRIORS }
        self.terms.append(('tls_star_t_eff', 'stellar', ('T_phot',)))
        self.terms.append(('tls_star_log_g', 'constant', (logg,)))
        self.terms.append(('tls_star_metallicity', 'constant', (metallicity,)))
        self.terms.append(('tls_delta_t_faculae', 'stellar', ('dT_fac',)))
        self.terms.append(('tls_delta_t_spot', 'stellar', ('dT_spot',)))
        self.terms.append(('tls_fraction_faculae', 'stellar', ('f_fac',)))
        self.terms.append(('tls_fraction_spot', 'stellar', ('f_spot',)))

    def _plan_highres(self, data):
        ## Route 'bear' with high-resolution data: the checks of what BeAR's likelihood cannot do, and BeAR's velocity
        ## broadening module (it only acts on the high-resolution spectrum).
        self.highres_data, self.highres_noise_factor = {}, 1.
        if not self.use_folder:
            return
        hint = "; use bear_settings['likelihood'] = 'chatak'"
        if self.dd['gray_cloud']:
            raise BeARNativeError("BeAR's high-resolution spectra have no clouds, so cloud priors are not possible with "
                                  "high-resolution data and bear_settings['likelihood'] = 'bear'" + hint + '.')
        first = self.highres[0]
        models, names = data.highres_models, data.highres_names
        self.highres_data = { ins: ( data.highres[ins], models[ins] ) for ins in self.highres }
        for ins in self.highres[1:]:
            different = [f'{name} priors' for name in highres_model.PARAMETERS if names[ins].get(name) != names[first].get(name)]
            if data.highres[ins].resolving_power != data.highres[first].resolving_power:
                different.append('resolving powers')
            different += [f"highres_settings['{key}']" for key in ('limb_darkening', 'star_smoothing', 'noise_factor')
                          if models[ins].settings[key] != models[first].settings[key]]
            if different:
                raise BeARNativeError(f"With bear_settings['likelihood'] = 'bear', all high-resolution data have the same velocities, "
                                      f"broadening, line scale, and noise factor, but {first} and {ins} have different "
                                      f"{', '.join(different)}{hint}.")
        used = [data.highres[ins].wavelength[data.highres[ins].good] for ins in self.highres]
        limits = ( min(np.min(w) for w in used) * ( 1. - BEAR_HIGHRES_VELOCITY / highres_model.C_KMS ),
                   max(np.max(w) for w in used) * ( 1. + BEAR_HIGHRES_VELOCITY / highres_model.C_KMS ) )
        for ins in self.highres:
            lo, hi = data.highres_model_range(ins)
            if lo < limits[0] or hi > limits[1]:
                raise BeARNativeError(f"The priors of the high-resolution data {ins} need a model from {lo:.5f} to {hi:.5f} micron, but "
                                      f"BeAR's ends at {limits[0]:.5f} and {limits[1]:.5f} micron ({BEAR_HIGHRES_VELOCITY:g} km/s "
                                      f"beyond the data): use narrower Kp, dv, vrot, or sigwind priors, or{hint[1:]}.")
            if self.use_gpu and data.highres[ins].n_exposures > BEAR_HIGHRES_EXPOSURES:
                raise BeARNativeError(f"BeAR's GPU likelihood has at most {BEAR_HIGHRES_EXPOSURES} exposures, but {ins} has "
                                      f"{data.highres[ins].n_exposures}: divide the data into several data sets{hint}.")
        settings = [data.highres[ins].filter_settings for ins in self.highres]
        if self.verbose or any(f.get('remove_level', True) or f['row_degree'] != 2 for f in settings):
            print("BeAR's likelihood of the high-resolution data has the time patterns of their filter(), but always a quadratic "
                  'polynomial in pixel (row_degree=2), and it does not remove the level of the planet signal (remove_level=False).')

        ## chatak's stellar flux has the resolution of the instrument; BeAR smooths it with sigma in points of its grid.
        settings = models[first].settings
        self.highres_noise_factor = settings['noise_factor']
        sigma = np.hypot(models[first].sigma_inst, settings['star_smoothing'] or 0.)
        self.star_smoothing_points = float(sigma / highres_model.C_KMS * self.highres_resolution)
        self.highres_names = dict(names[first])
        value = lambda name: ('abs', (names[first][name],)) if name in names[first] else ('constant', (0.,))
        self.modules.append(('velocity_broadening', []))
        self.terms.append(('vsini', *value('vrot')))
        self.terms.append(('sigma_inst', 'constant', (float(models[first].sigma_inst),)))
        self.terms.append(('epsilon', 'constant', (float(settings['limb_darkening']),)))
        self.terms.append(('v_wind', *value('sigwind')))

    def _plan_highres_velocities(self):
        ## Route 'bear': BeAR's parameters of the high-resolution likelihood. vsys is relative to the v_sys of the data.
        if not self.use_folder:
            return
        names = self.highres_names
        self.terms.append(('kp', 'value', (names['Kp'],)))
        self.terms.append(('vsys', 'value', (names['dv'],)) if 'dv' in names else ('vsys', 'constant', (0.,)))
        self.terms.append(('dphi', 'constant', (0.,)))
        scale = names.get(crosscorr.LINE_SCALE, None)
        self.terms.append(('alpha', 'constant', (1.,)) if scale is None else ('alpha', 'value', (scale,)))

    @staticmethod
    def _grid_observation(name, lo, hi):
        ## An observation without data that makes BeAR's model grid cover lo to hi (micron).
        n = max(int(np.ceil(np.log(hi / lo) * FORWARD_BIN_RESOLUTION)), 2)
        edges = np.geomspace(lo, hi, n + 1)
        return {'name': name, 'lower': edges[:-1], 'upper': edges[1:], 'data': np.zeros(n), 'error': np.ones(n),
                'response': None, 'fwhm': None, 'padded': False, 'highres': False}

    def _plan_observations(self, data):
        ## One BeAR observation per instrument: the data bins (edges at the midpoints between the data wavelengths, as
        ## chatak's band integration), the data, and their errors. Forward runs have one observation whose bins define
        ## the model's wavelength range, and so do high-resolution data (route 'chatak'; 'highres' marks them).
        self.observations = []
        self.ranges = { ins: ( float(data.data_dict[ins]['wav_min']), float(data.data_dict[ins]['wav_max']) )
                        for ins in self.instruments + self.highres }
        for ins in self.instruments:
            if self.forward:
                self.observations.append(self._grid_observation(ins, *self.ranges[ins]))
                continue
            lower, upper = bin_edges_from_centres(data.wavelength[ins])
            values = np.asarray(data.depth[ins], dtype=float)
            errors = np.asarray(data.depth_err[ins], dtype=float)
            response = None
            if isinstance(data.wav_band, dict) and ins in data.wav_band:
                response = (np.asarray(data.wav_band[ins], dtype=float), np.asarray(data.res_func[ins], dtype=float),
                            data.data_dict[ins]['detector_type'])
            self.observations.append({'name': ins, 'lower': np.asarray(lower, dtype=float),
                                      'upper': np.asarray(upper, dtype=float), 'data': values, 'error': errors,
                                      'response': response, 'fwhm': None, 'padded': False, 'highres': False})
        if not self.use_folder:
            self.observations += self._highres_observations()
        ## Route 'bear': BeAR adds the offsets (shift_const of every observation).
        self.shift_names = []
        if self.likelihood == 'bear':
            for k, ins in enumerate(self.instruments):
                name = 'offset_' + ins if 'offset_' + ins in data.priors else None
                self.shift_names.append(name)
                self.terms.append((f'spectrum_shift_{k + 1}', 'shift', (name,)))

    def _highres_observations(self):
        return [dict(self._grid_observation(ins, *self.ranges[ins]), highres=True) for ins in self.highres]

    def _plan_noise(self, data):
        ## Route 'bear': BeAR's error inflation (10**x added to all variances) from sigma_w (one instrument only).
        self.error_inflation = False
        if self.likelihood != 'bear':
            return
        sigma = [pri for pri in data.priors if pri.split('_')[0] == 'sigma' and pri.startswith('sigma_w_')]
        used = [pri for pri in sigma if not ( _fixed_value(data.priors, pri) == 0. )]
        if not used:
            return
        if len(self.instruments) > 1:
            raise BeARNativeError("With bear_settings['likelihood'] = 'bear', BeAR has one error inflation for all "
                                  f"data, so sigma_w is only possible with one instrument (priors {used}); use "
                                  "bear_settings['likelihood'] = 'chatak'.")
        self.error_inflation = True
        self.terms.append(('error exponent', 'log10_square', (used[0],)))

    def _opacity(self, data):
        ## (BeAR symbol, folder) of the opacity sources, checked as for code='bear' (BeAR itself skips missing data).
        settings = dict(self.settings)
        settings['backend'] = 'python'          # only the opacity list is used (no BeAR object is built)
        ranges = [[min(o['lower']), max(o['upper'])] for o in self.observations]
        if self.use_folder:
            ranges += [list(self.ranges[ins]) for ins in self.highres]
        reference = bear_model.BeARSpectralModel(
            mode='transmission', pressures=self.pressures, wavelength_boundaries=ranges, resolution=self.resolution,
            settings=settings, line_species=self.dd['line_species'], cia=data.cia, rayleigh_species=data.rayleigh_species,
            free_species=list(self.dd['line_species']) + ( ['H2', 'He'] if data.chemistry == 'free' else [] ),
            verbose=False)
        return list(reference.opacity)

    # ------------------------------------------------------------------------------------------------ BeAR objects
    @property
    def parameter_names(self):
        return [name for name, _, _ in self.terms]

    def _build(self):
        bear = bu.import_bear(self.settings['bear_path'])
        if self.use_folder:
            return self._build_from_folder(bear)
        config = bear.Config()
        config.use_gpu = self.use_gpu
        config.forward_model_type = 'transmission' if self.mode == 'transmission' else 'secondary_eclipse'
        ## The opacity folders and the FastChem parameter file are absolute paths.
        config.cross_section_file_path = ''
        config.wavenumber_file_path = ''
        config.retrieval_folder_path = ''
        config.spectral_disecretisation = 2          # constant resolution
        config.spectral_resolution = self.resolution
        config.nb_omp_processes = int(self.settings['nb_omp_processes'])
        config.output_path = self.output_dir.rstrip('/') + '/'
        config.use_error_inflation = self.error_inflation

        observations = self._bear_observations(bear)

        symbols, folders = [s for s, _ in self.opacity], [f for _, f in self.opacity]
        if self.mode == 'transmission':
            model = bear.TransmissionModelConfig(int(self.pressures.size), float(self.pressures[-1]),
                                                 float(self.pressures[0]), self.temperature_model[0],
                                                 list(self.temperature_model[1]), [m for m, _ in self.chemistry_models],
                                                 [list(p) for _, p in self.chemistry_models], symbols, folders)
            model.reference_pressure = float(self.reference_pressure)
            model.cloud_model = [m for m, _ in self.cloud_models]
            model.cloud_model_parameters = [list(p) for _, p in self.cloud_models]
            model.modules = [m for m, _ in self.modules]
            model.modules_parameters = [list(p) for _, p in self.modules]
        else:
            ## Secondary eclipse: short-characteristics radiative transfer (as code='bear'), BeAR's stellar grid model
            model = bear.OccultationConfig(int(self.pressures.size), float(self.pressures[-1]), float(self.pressures[0]),
                                           self.temperature_model[0], list(self.temperature_model[1]), 'scm', [],
                                           [m for m, _ in self.chemistry_models],
                                           [list(p) for _, p in self.chemistry_models], symbols, folders,
                                           self.stellar_model[0], list(self.stellar_model[1]),
                                           [m for m, _ in self.cloud_models], [list(p) for _, p in self.cloud_models])

        priors = [bear.Prior('uniform', name, list(BEAR_PRIOR_BOUNDS)) for name in self.parameter_names]
        retrieval = bear.Retrieval(config, model, observations, priors)
        if retrieval.nbParameters() != len(self.terms):
            raise RuntimeError(f'BeAR expects {retrieval.nbParameters()} parameters, chatak gives {len(self.terms)} '
                               f'({self.parameter_names}).')
        self._check_gpu_convolution(bear, retrieval)
        normalisation = self._bin_normalisation(bear, retrieval)
        ## keep the configuration objects alive with the retrieval object (it keeps pointers to them)
        return {'retrieval': retrieval, 'config': config, 'model': model, 'observations': observations,
                'priors': priors, 'normalisation': normalisation}

    def _build_from_folder(self, bear):
        ## Route 'bear' with high-resolution data
        folder = self._write_folder()
        config = bear.Config(folder)
        ## (as in _build: the opacity folders are absolute paths)
        config.cross_section_file_path = ''
        config.wavenumber_file_path = ''
        ## BeAR writes its order of the parameters to a file. All sampler processes do this at the same time, so each one uses its own
        ## folder (otherwise, one may read the file while another one is writing it).
        with tempfile.TemporaryDirectory(dir=self.output_dir, prefix='process_') as own:
            config.output_path = own + '/'
            retrieval = bear.Retrieval(config)
            with open(os.path.join(own, 'cube_parameters.dat'), 'r') as f:
                names = [line.rstrip('\n').split('\t', 1)[1] for line in f if line.strip() and not line.startswith('#')]
            os.replace(os.path.join(own, 'cube_parameters.dat'), os.path.join(self.output_dir, 'cube_parameters.dat'))
        config.output_path = self.output_dir.rstrip('/') + '/'
        if names != self.parameter_names:
            raise RuntimeError(f"BeAR's parameters {names} are not those that chatak gives ({self.parameter_names}).")
        self._check_gpu_convolution(bear, retrieval)
        normalisation = self._bin_normalisation(bear, retrieval) if self.observations else None
        return {'retrieval': retrieval, 'config': config, 'normalisation': normalisation}

    def _write_folder(self):
        ## The folder that BeAR reads with high-resolution data (route 'bear'), with the same model settings as in _build:
        ## retrieval.toml, forward_model.toml, priors.config, observations.list, and the data files.
        folder = os.path.join(os.path.abspath(self.output_dir), 'folder') + '/'
        os.makedirs(folder, exist_ok=True)
        _write_file(folder + 'retrieval.toml',
                    f'[general]\nuse_gpu = {_toml(self.use_gpu)}\nnb_omp_threads = {int(self.settings["nb_omp_processes"])}\n\n'
                    f'[retrieval]\nforward_model_type = "{"transmission" if self.mode == "transmission" else "phase_curve"}"\n'
                    f'spectral_discretisation = "const_resolution"\nspectral_resolution = {self.resolution!r}\n'
                    f'spectral_resolution_highres = {self.highres_resolution!r}\nopacity_data_folder = "/"\n'
                    f'use_error_inflation = {_toml(self.error_inflation)}\n')

        atmosphere = (f'nb_grid_points = {self.pressures.size}, bottom_pressure = {float(self.pressures[-1])!r}, '
                      f'top_pressure = {float(self.pressures[0])!r}')
        model = lambda name, params: f'model = {_toml(name)}, params = {_toml([str(p) for p in params])}'
        if self.mode == 'transmission':
            text = (f'fit_mode = "no"\natmosphere = {{ {atmosphere}, reference_pressure = {float(self.reference_pressure)!r} }}\n')
        else:
            text = (f'atmosphere = {{ {atmosphere} }}\nradiative_transfer = {{ {model("scm", [])} }}\n'
                    f'stellar_spectrum = {{ {model(*self.stellar_model)}, highres_stellar_smooth_sigma = '
                    f'{self.star_smoothing_points!r} }}\n')
        text += f'temperature = {{ {model(*self.temperature_model)} }}\n'
        text += _models_toml('clouds', self.cloud_models) + _models_toml('modules', self.modules)
        ## (BeAR puts its folder in front of the path of the FastChem parameter file)
        chemistry = [( name, [os.path.relpath(p, folder) if p == self.fastchem_parameter_file else p for p in params] )
                     for name, params in self.chemistry_models]
        text += _models_toml('chemistry', chemistry)
        text += 'opacity = [' + ', '.join(f'{{ species = {_toml(s)}, folder = {_toml(f)} }}' for s, f in self.opacity) + ']\n'
        _write_file(folder + 'forward_model.toml', text)

        ## (BeAR adds the prior of its error inflation itself)
        _write_file(folder + 'priors.config', ''.join(f'uniform {name} {BEAR_PRIOR_BOUNDS[0]:g} {BEAR_PRIOR_BOUNDS[1]:g}\n'
                                                      for name in self.parameter_names if name != 'error exponent'))

        files = []
        for k, obs in enumerate(self._padded_observations()):
            response = 'None'
            if obs['response'] is not None:
                wavelength, values, detector = obs['response']
                response = f'response_{k + 1}.dat'
                _write_file(folder + response, f'#filter response of {obs["name"]}\n\n#detector type\n{detector}\n' + ''.join(
                    f'{w!r} {v!r}\n' for w, v in zip(wavelength.tolist(), values.tolist())))
            columns = [obs['lower'], obs['upper'], obs['data'], obs['error']]
            if obs['fwhm'] is not None or np.any(obs['weight'] != 1.):
                ## (a fwhm of 0: no convolution)
                columns += [np.zeros(obs['weight'].size) if obs['fwhm'] is None else np.asarray(obs['fwhm'], dtype=float), obs['weight']]
            _write_file(folder + f'data_{k + 1}.dat',
                        f'#observation\n#name\n{obs["name"]}\n\n#type\nband-spectroscopy\n\n#filter response\n{response}\n\n'
                        '#lower upper data error (fwhm weight)\n' + ''.join(
                            ' '.join(repr(v) for v in row) + '\n' for row in np.column_stack(columns).tolist()))
            files.append(f'data_{k + 1}.dat shift_const')
        for ins, (night, model_) in self.highres_data.items():
            files += [name + ' high_resolution' for name in write_highres_files(folder, ins, night, model_)]
        _write_file(folder + 'observations.list', '\n'.join(files) + '\n')
        return folder

    def _padded_observations(self):
        ## The observations as BeAR gets them: with padding bins (likelihood weight 0) of the width of the outermost bins
        ## at both ends when convolving. BeAR returns the sum of the log-likelihoods of the low- and high-resolution data, which
        ## loglike divides by the noise factor of the latter: the weights of the low-resolution data cancel this for them.
        out = []
        for obs in self.observations:
            lower, upper, data, error = obs['lower'], obs['upper'], obs['data'], obs['error']
            weight = np.full(lower.size, self.highres_noise_factor)
            if obs['padded']:
                lower, upper = ( np.concatenate([[2 * lower[0] - upper[0]], lower, [upper[-1]]]),
                                 np.concatenate([[lower[0]], upper, [2 * upper[-1] - lower[-1]]]) )
                data, error = np.concatenate([[0.], data, [0.]]), np.concatenate([[1.], error, [1.]])
                weight = np.concatenate([[0.], weight, [0.]])
            out.append(dict(obs, lower=lower, upper=upper, data=data, error=error, weight=weight))
        return out

    def _check_gpu_convolution(self, bear, retrieval):
        ## BeAR's GPU convolution ends the process for some tile sizes on GPUs with little shared memory (V100, T4; see
        ## bear_convolution_tiles): raise an error with the reason before BeAR computes the first model.
        if not self.use_gpu or all(obs['fwhm'] is None for obs in self.observations):
            return
        if bear_convolution_request_fixed(bear) is True:
            return
        optin = gpu_shared_memory_optin()
        if optin is not None and optin >= BEAR_CONVOLUTION_REQUESTED_BYTES + BEAR_CONVOLUTION_STATIC_BYTES:
            return
        observations = [obs for obs in self._padded_observations() if obs['fwhm'] is not None]
        tiles = bear_convolution_tiles(np.asarray(retrieval.spectral_grid.wavelength_list, dtype=float), observations)
        bad = [(obs['name'], tile, 2 * 4 * tile) for obs, tile in zip(observations, tiles)
               if BEAR_CONVOLUTION_DEFAULT_BYTES < 2 * 4 * tile <= BEAR_CONVOLUTION_REQUESTED_BYTES]
        if not bad:
            return
        limit = (f'this GPU allows {optin:,} bytes' if optin is not None else
                 'the GPU could not be asked for its limit (CUDA driver not found); a V100 allows 98,304 bytes')
        raise BeARNativeError(
            "BeAR's GPU convolution would end the process (\"GPUassert: invalid argument ... convolution_kernels.cu\") "
            f"for {', '.join(f'{n} ({t} grid points, {b / 1024:.1f} KB)' for n, t, b in bad)}: when the shared-memory "
            "tile of an instrument needs 48-96 KB, BeAR requests exactly 96 KB plus the kernel's 8 bytes, and "
            f"{limit} (V100 and T4 are affected; A100, H100, A10 and A40 are not). The tile grows with BeAR's "
            "resolution / the instrument resolving power (here BeAR R = "
            f"{self.resolution:g}). Options: a GPU with more shared memory, code='bear' (chatak convolves), "
            "use_gpu=False, or another instrument resolving power.")

    def _bear_observations(self, bear):
        ## BeAR's observations (bear.Observation, i.e. ObservationInput): bins, data, errors, and the filter response
        ## and instrument profile.
        observations = []
        for obs in self._padded_observations():
            edges = np.column_stack([obs['upper'], obs['lower']]).tolist()
            o = bear.Observation(obs['name'], 'band-spectroscopy', edges, obs['data'].tolist(), obs['error'].tolist())
            o.likelihood_weight = obs['weight'].tolist()
            if obs['fwhm'] is not None:
                o.instrument_profile_fwhm = np.asarray(obs['fwhm'], dtype=float).tolist()
            if obs['response'] is not None:
                wavelength, response, detector = obs['response']
                o.filter_response = [wavelength.tolist(), response.tolist()]
                o.filter_detector_type = detector
            if self.likelihood == 'bear':
                o.spectrum_modifier_id = 'shift_const'
            observations.append(o)
        return observations

    def _bin_normalisation(self, bear, retrieval):
        ## BeAR's binned values of a constant spectrum of 1, {ins: array in the data order} (None without response
        ## functions and convolution): with BeAR's flat-line model on the same observations, hence the same grid. With a
        ## filter response, BeAR's binned value of a constant spectrum is (integral of the filter over the bin) / (its
        ## integral over the whole filter); transmission spectra are divided by it (see the module docstring).
        if not any(obs['response'] is not None or obs['fwhm'] is not None for obs in self.observations):
            return None
        config = bear.Config()
        config.use_gpu = self.use_gpu
        config.forward_model_type = 'flat_line'
        config.cross_section_file_path = ''
        config.wavenumber_file_path = ''
        config.retrieval_folder_path = ''
        config.spectral_disecretisation = 2
        config.spectral_resolution = self.resolution
        config.nb_omp_processes = int(self.settings['nb_omp_processes'])
        output = os.path.join(self.output_dir, 'flat_line')
        os.makedirs(output, exist_ok=True)
        config.output_path = output.rstrip('/') + '/'
        observations = self._bear_observations(bear)
        priors = [bear.Prior('uniform', 'value', list(BEAR_PRIOR_BOUNDS))]
        flat = bear.Retrieval(config, None, observations, priors)
        if not np.array_equal(np.asarray(flat.spectral_grid.wavelength_list),
                              np.asarray(retrieval.spectral_grid.wavelength_list)):
            raise RuntimeError("BeAR's flat-line model has another wavelength grid than the retrieval model, so the "
                               "normalisation of the filter responses cannot be computed.")
        result = flat.computeModel([1.0], False)
        normalisation = {}
        for k, obs in enumerate(self.observations):
            values = np.asarray(result.spectrum_obs[k], dtype=float)
            values = values[1:-1] if obs['padded'] else values
            if obs['response'] is not None and np.any(~( values > 0 )):
                bad = np.flatnonzero(~( values > 0 ))
                raise BeARNativeError(f"The response function of instrument {obs['name']} is zero over data bins "
                                      f"{bad.tolist()[:10]}{' ...' if bad.size > 10 else ''}: extend wav_band/res_func "
                                      "over all data bins.")
            normalisation[obs['name']] = values
        del flat, observations, config
        return normalisation

    def with_convolution(self, resolving_power):
        """A copy of this object whose spectra are convolved with Gaussian instrument profiles of resolving power
        lambda / FWHM: resolving_power is a number (forward runs), or {ins: number or array with one value per data
        point} (see the module docstring). The copy has its own BeAR objects (built at its first use)."""
        other = copy.copy(self)
        other._reset()
        other.output_dir = os.path.join(self.output_dir, 'convolved')
        os.makedirs(other.output_dir, exist_ok=True)
        other.observations = []
        for obs in self.observations:
            ins = obs['name']
            if obs['highres']:
                other.observations.append(obs)          # (chatak convolves high-resolution data)
                continue
            if self.forward:
                value = resolving_power
            else:
                if not isinstance(resolving_power, dict) or ins not in resolving_power:
                    raise ValueError(f"resolving_power must be a dict with a value for every instrument ({ins} missing).")
                value = resolving_power[ins]
            r = np.asarray(value, dtype=float)
            centre = 0.5 * ( obs['lower'] + obs['upper'] )
            if r.ndim == 0:
                r = np.full(centre.size, float(r))
            elif self.forward or r.shape != centre.shape:
                raise ValueError(f"resolving_power of instrument {ins} must be a number or an array with one value per "
                                 f"data point ({centre.size}), not shape {r.shape}"
                                 + (' (forward runs: a number)' if self.forward else '') + '.')
            if not np.all(np.isfinite(r) & ( r > 0 )):
                raise ValueError(f'resolving_power of instrument {ins} must be positive and finite.')
            ## padding bins (one bin width beyond each end) with the resolving power of the outermost data points
            lo_pad, hi_pad = 2 * obs['lower'][0] - obs['upper'][0], 2 * obs['upper'][-1] - obs['lower'][-1]
            centres = np.concatenate([[0.5 * ( lo_pad + obs['lower'][0] )], centre, [0.5 * ( obs['upper'][-1] + hi_pad )]])
            r = np.concatenate([[r[0]], r, [r[-1]]])
            other.observations.append(dict(obs, fwhm=centres / r, padded=True))
        return other

    @property
    def retrieval(self):
        ## BeAR's retrieval object, built at the first use in each process (it cannot be pickled or shared after a fork).
        if self._retrieval is None or self._retrieval_pid != os.getpid():
            self._retrieval = self._build()
            self._retrieval_pid = os.getpid()
            wavelengths = np.array(self._retrieval['retrieval'].spectral_grid.wavelength_list, dtype=float)
            self._grid_order = np.argsort(wavelengths)
            self._grid_wavelengths = wavelengths[self._grid_order]
        return self._retrieval['retrieval']

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_retrieval=None, _retrieval_pid=None, _highres_object=None, _structure_object=None, _highres_parts={}, _star_nodes={})
        return state

    @property
    def grid_wavelengths(self):
        """Wavelengths of BeAR's model grid (micron, ascending)."""
        self.retrieval
        return self._grid_wavelengths

    # ------------------------------------------------------------------------------------------------ models
    def _stellar_parameters(self, pv):
        ## Stellar contamination parameters (arguments of stellar_contamination.StellarContamination.check).
        names = self.stellar_names
        value = lambda key: None if names[key] is None else float(pv[names[key]])
        t_phot = float(self.star_temperature) if names['Tphot'] is None else value('Tphot')
        return {'T_phot': t_phot, 'f_spot': value('fspot'), 'T_spot': value('Tspot'), 'f_fac': value('ffac'),
                'T_fac': value('Tfac')}

    def _term(self, kind, args, pv):
        ## Value of one parameter of BeAR's vector from chatak's parameter values pv.
        if kind == 'value':
            return float(pv[args[0]])
        if kind == 'abs':
            return abs(float(pv[args[0]]))
        if kind == 'pow10':
            return 10.**float(pv[args[0]])
        if kind == 'log10':
            return np.log10(float(pv[args[0]]))
        if kind == 'scaled':
            return float(pv[args[0]]) * args[1]
        if kind == 'inverse':
            return 1. / float(pv[args[0]])
        if kind == 'constant':
            return args[0]
        if kind == 'planet_radius':
            return float(pv['rprs']) * float(pv['rst']) * RSUN_CM
        if kind == 'log_g_mass':
            rp = float(pv['rprs']) * float(pv['rst']) * RSUN_CM
            return np.log10(GM_EARTH_CGS * float(pv['mp']) / rp**2)
        if kind == 'madhu_t0':
            names = args[0]
            value = lambda key, default=None: default if names[key] is None else float(pv[names[key]])
            temperatures = bu.madhu_seager_2009(
                self.pressures, [np.log10(self.pressures[0]), value('log10P1'), value('log10P2'), value('log10P3'),
                                 value('log10Pset', MADHU_SEAGER_LOG10PSET)],
                value('Tref'), [value('a1'), value('a2')], [MADHU_SEAGER_BETA, MADHU_SEAGER_BETA])
            return float(temperatures[0])
        if kind == 'finite_cloud':
            top, bottom = self._finite_cloud(pv)
            return top if args[0] == 'top' else bottom / top
        if kind == 'cloud_top':
            ## chatak's deck is opaque at the levels with P > ctp. BeAR makes the layer that contains its cloud top
            ## cloudy (and all layers below), so its cloud top is set just below the first level with P > ctp: the deck
            ## is then the same as chatak's (within 1 ppm at R = 20000). A deck below the atmosphere has no cloud.
            ctp = float(pv[args[0]])
            k = int(np.searchsorted(self.pressures, ctp, side='right'))
            return ctp if k >= self.pressures.size else float(self.pressures[k]) * ( 1. + CLOUD_LEVEL_OFFSET )
        if kind == 'stellar':
            p = self._stellar_parameters(pv)
            if args[0] == 'T_phot':
                return p['T_phot']
            if args[0] == 'dT_fac':
                return 0. if p['T_fac'] is None else p['T_fac'] - p['T_phot']
            if args[0] == 'dT_spot':
                return 0. if p['T_spot'] is None else p['T_phot'] - p['T_spot']
            return 0. if p[args[0]] is None else p[args[0]]
        if kind == 'shift':
            return 0. if args[0] is None else float(pv[args[0]])
        if kind == 'log10_square':
            with np.errstate(divide='ignore'):
                return float(np.log10(float(pv[args[0]])**2))
        raise ValueError(f'Unknown parameter kind {kind!r}.')

    def _cloud_values(self, pv):
        ## (ctp, tauc, cbp, cth) of the finite gray deck (cbp, cth: None when not given).
        return tuple(None if name is None else float(pv[name]) for name in self.cloud_names)

    def _finite_cloud(self, pv):
        ## Top and bottom pressures [bar] of the finite gray deck, inside the pressure grid (see clouds.py).
        ctp, _, cbp, cth = self._cloud_values(pv)
        return clouds.cloud_pressures_in_grid(ctp, clouds.cloud_bottom_pressure(ctp, cbp=cbp, cth=cth),
                                              float(np.min(self.pressures)))

    def parameter_vector(self, parameter_values, shifts=True):
        """BeAR's physical parameter vector for chatak's parameter values, or (None, reason) if they are invalid. With
        shifts=False, the observation shifts (route 'bear') are zero (chatak adds the offsets itself)."""
        if self.stellar_check is not None:
            reason = self.stellar_check.check(**{k: v for k, v in self._stellar_parameters(parameter_values).items()
                                                 if v is not None or k == 'T_phot'})
            if reason is not None:
                return None, f'invalid stellar contamination parameters ({reason})'
        if self.cloud_names is not None:
            ctp, tauc, cbp, cth = self._cloud_values(parameter_values)
            reason = clouds.check_cloud(ctp, tauc, cbp=cbp, cth=cth)
            if reason is not None:
                return None, f'invalid cloud parameters ({reason})'
        vector = []
        for name, kind, args in self.terms:
            if not shifts and kind == 'shift':
                vector.append(0.)
            else:
                vector.append(float(self._term(kind, args, parameter_values)))
        return vector, None

    def model(self, parameter_values, high_resolution=False):
        """Binned spectra (ppm) of the instruments, {ins: array in the data order}, and, with high_resolution, the
        spectrum (ppm) on BeAR's model grid (ascending wavelengths, see grid_wavelengths), as (spectra, high-resolution
        spectrum or None, reason): spectra is None (with the reason) for an invalid model."""
        vector, reason = self.parameter_vector(parameter_values, shifts=False)
        if vector is None:
            return None, None, reason
        output = self.retrieval.computeModel(vector, bool(high_resolution))
        if output.neglect_model:
            return None, None, 'BeAR rejects the model (e.g., FastChem did not converge, abundances sum to more than 1, ' \
                               'or temperatures below 50 K)'
        normalisation = self._retrieval['normalisation']
        spectra = {}
        for k, obs in enumerate(self.observations):
            if obs['highres']:
                continue
            values = np.asarray(output.spectrum_obs[k], dtype=float)
            if obs['padded']:
                values = values[1:-1]
            if self.mode == 'transmission' and obs['response'] is not None:
                ## response-weighted mean over each bin (see _bin_normalisation). Without a response function, BeAR's
                ## binned spectra are used as they are (also by route 'bear'): BeAR's convolution of a constant gives
                ## 1 - 1e-6 (its truncated Gaussian), i.e., 0.015 ppm at 15,000 ppm.
                values = values / normalisation[obs['name']]
            spectra[obs['name']] = values
        high = None
        if high_resolution:
            high = np.asarray(output.spectrum, dtype=float)[self._grid_order]
        return spectra, high, None

    # ------------------------------------------------------------------------------------------------ high-resolution data
    @property
    def highres_object(self):
        """The object that computes the spectra of the high-resolution data for chatak: this one, or, on route 'bear' (whose
        BeAR object only returns likelihoods), a copy with BeAR's model on their grid (built at its first use)."""
        if not self.use_folder:
            return self
        if self._highres_object is None:
            other = copy.copy(self)
            other._reset()
            other.output_dir = os.path.join(self.output_dir, 'highres')
            os.makedirs(other.output_dir, exist_ok=True)
            other.likelihood, other.use_folder, other.error_inflation = 'chatak', False, False
            other.instruments, other.resolution = [], self.highres_resolution
            own = BEAR_BROADENING_PARAMETERS + BEAR_VELOCITY_PARAMETERS + ('error exponent',)
            other.terms = [term for term in self.terms if term[0] not in own and term[1] != 'shift']
            other.modules = [module for module in self.modules if module[0] != 'velocity_broadening']
            other.observations = self._highres_observations()
            self._highres_object = other
        return self._highres_object

    def _star(self, ins, part, temperature):
        ## Flux of the stellar grid at the part of the model grid that belongs to high-resolution data ins, as BeAR computes
        ## it: linear interpolation in the wavelength of the grid spectra, which are kept.
        spectra = self.stellar_spectra
        nodes, flux = self._star_nodes.setdefault(ins, {}), 0.
        for node, weight in spectra.grid.weights(temperature, spectra.logg, spectra.metallicity):
            if node not in nodes:
                nodes[node] = np.interp(self._grid_wavelengths[part], spectra.grid.wavelength, spectra.grid._load(node))
            flux = flux + weight * nodes[node]
        return flux

    def highres_part(self, ins, parameter_values, spectrum):
        """Part of the spectrum on BeAR's grid (from model) that belongs to high-resolution data ins ('FORWARD' in forward runs):
        (wavelength, depth [ppm], stellar flux (occultations) or None), without the stellar contamination."""
        if ins not in self._highres_parts:
            self._highres_parts[ins] = grid_slice(self.grid_wavelengths, *self.ranges[ins])
        part = self._highres_parts[ins]
        value, star = spectrum[part], None
        if self.mode == 'occultation':
            star = self._star(ins, part, self.star_temperature)
        elif self.stellar_check is not None:
            ## BeAR's module divides the spectrum by this factor
            p = self._stellar_parameters(parameter_values)
            photosphere, factor = self._star(ins, part, p['T_phot']), 1.
            for fraction, temperature in ((p['f_spot'], p['T_spot']), (p['f_fac'], p['T_fac'])):
                if fraction:
                    factor = factor - fraction * ( 1. - self._star(ins, part, temperature) / photosphere )
            value = value * factor
        return self._grid_wavelengths[part], value, star

    def loglike(self, parameter_values):
        """BeAR's log-likelihood (route 'bear'), or None for invalid parameters."""
        vector, _ = self.parameter_vector(parameter_values, shifts=True)
        if vector is None:
            return None
        log_like = self.retrieval.computeLikelihood(vector)
        ## BeAR returns -1e30 for the models it rejects
        return None if log_like <= -1e30 else float(log_like) / self.highres_noise_factor

    @property
    def structure_object(self):
        """The object that gives the atmospheric structure: this one, or, for occultations (BeAR returns nothing for them), a copy with
        BeAR's transmission model and the same temperatures and chemistry (built at its first use, on the CPU; no spectra)."""
        if self.mode == 'transmission' and not self.use_folder:
            return self
        if self._structure_object is None:
            other = copy.copy(self)
            other._reset()
            other.output_dir = os.path.join(self.output_dir, 'structure')
            os.makedirs(other.output_dir, exist_ok=True)
            other.mode, other.likelihood, other.use_folder, other.error_inflation, other.use_gpu = 'transmission', 'chatak', False, False, False
            other.instruments, other.resolution, other.stellar_check, other.cloud_names = [], FORWARD_BIN_RESOLUTION, None, None
            other.cloud_models, other.modules = [], []
            ## (the radii and the reference pressure only set the altitudes, which are not used)
            other.reference_pressure = float(self.pressures[self.pressures.size // 2])
            other.terms = [ term for term in self.terms if term[0] == 'log_g' ] + \
                          [('reference_radius', 'constant', (RSUN_CM / 10.,)), ('star_radius', 'constant', (RSUN_CM,))] + self.atmosphere_terms
            lower = min([ np.min(o['lower']) for o in self.observations ] + [ self.ranges[ins][0] for ins in self.highres ])
            other.observations = [self._grid_observation('structure', lower, 1.01 * lower)]
            self._structure_object = other
        return self._structure_object

    def atmosphere(self, parameter_values, species):
        """Atmospheric structure of BeAR's model: {'pressures' [bar], 'temperatures' [K], 'vmr': {species: VMR}} over
        the levels (ascending pressures), or None for invalid parameters."""
        vector, _ = self.parameter_vector(parameter_values, shifts=False)
        if vector is None:
            return None
        structure = self.structure_object
        if structure is not self:
            vector, _ = structure.parameter_vector(parameter_values, shifts=False)
        out = structure.retrieval.computeAtmosphereStructure(vector, list(species))
        if out.neglect_model:
            return None
        pressures = np.asarray(out.pressure, dtype=float)
        order = np.argsort(pressures)
        mixing = np.asarray(out.mixing_ratios, dtype=float)
        if mixing.shape[0] != len(species):
            mixing = mixing.T
        vmr = { sp: mixing[k][order] for k, sp in enumerate(species) }
        return {'pressures': pressures[order], 'temperatures': np.asarray(out.temperature, dtype=float)[order],
                'vmr': vmr}
