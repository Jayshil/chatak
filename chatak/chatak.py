import numpy as np
import ast
import copy
import inspect

try:
    from petitRADTRANS.spectral_model import SpectralModel
    from petitRADTRANS.chemistry.utils import compute_mean_molar_masses_from_volume_mixing_ratios
    from petitRADTRANS.chemistry.utils import volume_mixing_ratios2mass_fractions
except ImportError:
    print('Warning: petitRADTRANS not found. Forward models from petitRADTRANS cannot be used.')

try:
    from ultranest import ReactiveNestedSampler
except:
    print('Warning: UltraNest not found. UltraNest sampler cannot be used.')

try:
    import pymultinest
except:
    print('Warning: MultiNest (pymultinest) not found. MultiNest sampler cannot be used.')

try:
    import celerite2
    from celerite2 import terms
except ImportError:
    print('Warning: celerite2 not found. celerite2 cannot be used for GP detrending.')

try:
    import dynesty
    from dynesty.utils import resample_equal
except ImportError:
    print('Warning: dynesty not found. dynesty sampler cannot be used.')

import astropy.units as u
import astropy.constants as con
from tqdm import tqdm
import pickle
import os
import warnings
import multiprocessing
from .utils import *
from . import composition
from . import chemistry as chem
from . import stellar_contamination as tlse
from . import bear_utils as bu
from . import bear_model
from . import bear_native
from . import clouds
from . import crosscorr
from . import highres
from . import highres_model
from . import sampling

log2pi = np.log(2. * np.pi)  # ln(2*pi)


## ---------------------------------------------------------------------------------------------------------------------
## Multiprocessing pool for the samplers.
## A plain multiprocessing.Pool given to dynesty pickles the likelihood with every task. chatak's likelihood is a bound
## method of the fit object, so every task would copy the whole model (all pRT opacities, ~200 MB) through a pipe from the
## main process, which then limits the speed of the whole run. LikelihoodPool sends the likelihood and the prior transform
## to each worker once (as dynesty.pool.Pool does), and the tasks only refer to the small module-level functions below.
## Unlike dynesty.pool.Pool (always 'spawn'), it uses the platform's default start method ('fork' on Linux), so scripts
## without an `if __name__ == '__main__':` guard keep working on Linux.
class _FunctionCache(object):
    loglike = None
    prior_transform = None

def _pool_initializer(loglike, prior_transform):
    _FunctionCache.loglike = loglike
    _FunctionCache.prior_transform = prior_transform

def cached_loglike(x):
    return _FunctionCache.loglike(x)

def cached_prior_transform(x):
    return _FunctionCache.prior_transform(x)


class LikelihoodPool(object):
    ## Context manager: with LikelihoodPool(n, loglike, prior_transform) as pool: give pool.loglike,
    ## pool.prior_transform, and pool (for map) to the sampler.
    check_every = 5.        # seconds between two checks that all workers are alive, while waiting for results

    def __init__(self, njobs, loglike, prior_transform, start_method=None):
        self.njobs = self.size = int(njobs)
        self._functions = (loglike, prior_transform)
        self.start_method = start_method
        self.loglike = cached_loglike
        self.prior_transform = cached_prior_transform
        self.pool = None

    def __enter__(self):
        context = multiprocessing.get_context(self.start_method)
        if context.get_start_method() == 'fork':
            ## numba looks through the installed packages at its first compilation. Forked workers that do this at the same
            ## time share the open files of the main process (zipped packages), and can fail: do it here, before the fork.
            try:
                from numba.core.entrypoints import init_all
                init_all()
            except Exception:
                pass
        self.pool = context.Pool(self.njobs, _pool_initializer, self._functions)
        self._workers = list(getattr(self.pool, '_pool', []))
        ## Also in the main process (used by the sampler outside of the pool, e.g., when restoring a checkpoint).
        _pool_initializer(*self._functions)
        return self

    def map(self, F, x):
        ## multiprocessing.Pool replaces a worker that ended (e.g., BeAR ends its process if the GPU memory is full), but
        ## waits forever for the result of its task. Stop with an error instead.
        result = self.pool.map_async(F, x, chunksize=1)
        while True:
            result.wait(self.check_every)
            if result.ready():
                return result.get()
            codes = [ worker.exitcode for worker in self._workers if worker.exitcode is not None ]
            if codes:
                raise RuntimeError(f'{len(codes)} of the {self.njobs} sampler processes ended unexpectedly (exit codes {codes}); '
                                   'see the messages above. If the memory (of the GPU) was full, use fewer processes (nthreads).')

    def __exit__(self, exc_type, exc_value, traceback):
        self.pool.terminate()
        self.pool.join()
        self.pool = None


def _use_cached_functions(sampler):
    ## Point a (restored) dynesty sampler to the cached functions, so that checkpoints written before LikelihoodPool
    ## existed (which store the full fit object) do not bring back the per-task pickling.
    for obj in (sampler, getattr(sampler, 'sampler', None)):
        if obj is None:
            continue
        if hasattr(obj, 'loglikelihood') and hasattr(obj.loglikelihood, 'loglikelihood'):
            obj.loglikelihood.loglikelihood = cached_loglike
        if hasattr(obj, 'prior_transform'):
            obj.prior_transform = cached_prior_transform


## Equal-weighted posterior samples and their log-likelihoods, read from the sampler outputs. The samplers store the
## log-likelihood of every point they evaluate, so it does not need to be computed again after the run.
def dynesty_equal_weighted(results):
    ## Resample the row indices (instead of the samples), so that the samples and the log-likelihoods stay matched.
    weights = np.exp(results['logwt'] - results['logz'][-1])
    idx = resample_equal(np.arange(len(weights)), weights)
    return results['samples'][idx], np.asarray(results['logl'])[idx]

def ultranest_equal_weighted(results):
    ## UltraNest draws results['samples'] as copies of the weighted points, so each row is looked up there.
    points = np.ascontiguousarray(results['weighted_samples']['points'])
    logl = np.asarray(results['weighted_samples']['logl'])
    lookup = { row.tobytes(): ll for row, ll in zip(points, logl) }
    samples = np.ascontiguousarray(results['samples'], dtype=points.dtype)
    return results['samples'], np.array([ lookup[row.tobytes()] for row in samples ])

def multinest_equal_weighted(equal_weighted_posterior):
    ## pymultinest.Analyzer.get_equal_weighted_posterior() has (samples, n_params+1); the last column is the log-likelihood.
    return equal_weighted_posterior[:, :-1], equal_weighted_posterior[:, -1]

## Spectrum modes: 'transmission' (transit depths) and 'occultations' (secondary eclipse depths, Fp/Fs), for retrievals;
## 'forward-transmission' and 'forward-occultations' for forward models.
RETRIEVAL_MODES = ['transmission', 'occultations']
FORWARD_MODES = ['forward-transmission', 'forward-occultations']
OCCULTATION_MODES = ['occultations', 'forward-occultations']
## Forward-model codes: 'petit' (petitRADTRANS), 'bear' (BeAR's radiative transfer with chatak's atmosphere, see
## bear_model.py), and 'bear-native' (BeAR's own retrieval models, see bear_native.py).
SUPPORTED_CODES = ('petit', 'bear', 'bear-native')
BEAR_CODES = ('bear', 'bear-native')
## Default resolving power of BeAR's models (resolution=None), and the one below which chatak warns: BeAR samples its
## opacity tables at this resolving power, and the sampling error biases retrievals at lower ones (injection tests:
## 3.7-13 sigma at R = 20,000, up to ~3 sigma at 50,000, < 1 sigma at 100,000 for NIRCam data at R ~ 250 with
## 5-16 ppm errors). See model.check_sampling.
BEAR_DEFAULT_RESOLUTION = 100000
BEAR_WARN_RESOLUTION = 50000
## Default model resolving power with high-resolution data (highres; also BeAR's): BeAR's sampling, and the closest one of
## petitRADTRANS' line-by-line opacities (R = 1,000,000 / HIGHRES_LBL_SAMPLING).
HIGHRES_RESOLUTION = 250000
HIGHRES_LBL_SAMPLING = 4
## Default (log-uniform) line scale prior of high-resolution data in fits
HIGHRES_LINE_SCALE = (0.01, 100.)

class load(object):
    ## Model settings that are saved in (and restored from) setup.txt. A value of None means "use the default".
    _setup_defaults = {
        'pressure_range': [-6, 2],
        'pressure_points': 100,
        'wavelength_range': None,
        'filling_species': {},
        'filling_line': [],
        'cia': [],
        'rayleigh_species': [],
        'lbl_line_sampling': 1,
        'code': 'petit',
        'petit_vmr': False,
        'matern_eps': 0.01,
        'star_effective_temperature': None,
        'photometric': None,
        'detector_type': 'photon',
        'stellar_weighting': False,
        'chemistry': 'free',
        'line_species': [],
        'chemistry_settings': {},
        'bear_settings': {},
        'share_spectra': True,
        'likelihood': None,
        'crosscorr_settings': {},
        'highres_settings': {},
        'highres_resolution': {},
    }

    def __init__(self, wavelength=None, depth=None, depth_err=None, wav_band=None, res_func=None, priors=None, mode=None,\
                 pressure_range=None, pressure_points=None, wavelength_range=None, filling_species=None, filling_line=None,\
                 cia=None, rayleigh_species=None, resolution=None, lbl_line_sampling=None, code=None, petit_vmr=None,\
                 LM_regressors=None, GP_regressors=None, NLM=None, pout=None, pin=None, matern_eps=None, star_effective_temperature=None,\
                 photometric=None, detector_type=None, stellar_weighting=None, chemistry=None, line_species=None,\
                 chemistry_settings=None, bear_settings=None, share_spectra=None, likelihood=None, crosscorr_settings=None,\
                 highres=None, highres_settings=None, verbose=False):
        # Instrument response functions (wav_band [micron], res_func) are optional dicts with instrument names as keys.
        # When provided for an instrument, the forward model is integrated over the response function within each data
        # bin (bin edges are the midpoints between neighbouring wavelengths), following BeAR.
        # photometric: instrument name(s) (str, list, or {ins: bool} dict, or True for all) whose data are photometric.
        #              Each photometric instrument has exactly one data point, and its response function is mandatory;
        #              the model is integrated over the full extent of the response function.
        # detector_type: 'photon' (default; photon-counting, response weighted by wavelength) or 'energy'
        #                (energy-counting), either a single string or a {ins: type} dict.
        # stellar_weighting: if True (or a list/dict of transmission instruments), the transit depth is weighted by the
        #                    stellar spectrum (PHOENIX at star_effective_temperature) during the band integration.
        #                    Off by default. Secondary eclipse (occultation) spectra are always integrated as the ratio of
        #                    the band-integrated planet and stellar fluxes.
        # mode: 'transmission' (transit depths) or 'occultations' (secondary eclipse depths, Fp/Fs), either a single
        #       string or a {ins: mode} dict, for retrievals; 'forward-transmission' or 'forward-occultations' for
        #       forward models. Occultations need star_effective_temperature.
        # chemistry: 'free' (default; abundances from line-* priors), 'easychem' (pRT's pre-calculated equilibrium
        #            chemistry table) or 'fastchem' (FastChem). Equilibrium chemistry needs logZ ([M/H] in dex) and CtoO
        #            priors, and optionally logPquench (log10 of the quench pressure in bar, for CH4, CO and H2O).
        #            With FastChem (direct mode), optional element ratio priors XtoY (e.g., NtoO, SitoO, MgtoSi) set the
        #            number ratio X/Y by changing X (CtoO changes O, as in pRT's table); see chemistry.py.
        #            line-* priors on top of equilibrium chemistry impose free (vertically constant) abundances of these
        #            species (hybrid chemistry; VMRs if petit_vmr, otherwise mass fractions).
        # Clouds: a ctp prior (cloud top pressure, bar) alone is an opaque gray deck (opaque below ctp). With a tauc prior
        #         (the cloud's total vertical optical depth; e.g., loguniform 1e-5 to 1e3: the slant path in transmission is
        #         ~50-100 times longer), the deck is finite: it ends at a cbp prior (bottom pressure, bar, > ctp) or after
        #         a cth prior (thickness in scale heights: bottom = ctp * exp(cth)), or one scale height below ctp without
        #         either. Its optical depth is shared equally by the whole layers of the pressure grid between top and
        #         bottom, as in BeAR's grey cloud model, in all codes (see clouds.py). Instrument suffixes as for ctp.
        # line_species: species with line opacities whose abundances come from the equilibrium chemistry (e.g.,
        #               ['H2O', 'CO', 'CO2', 'CH4']); only used with equilibrium chemistry.
        # chemistry_settings: FastChem settings (see chemistry.FASTCHEM_DEFAULTS), e.g., {'mode': 'direct' or 'grid',
        #                     'input_path': FastChem's input/ folder, 'elements': ['H', 'He', 'C', 'N', 'O'] for a
        #                     reduced network, 'condensation': None, 'equilibrium' or 'rainout'}.
        # Stellar contamination (transit light source effect; Rackham et al. 2018) of transmission spectra by unocculted
        # spots and/or faculae is included with the priors fspot (spot covering fraction) and Tspot (spot temperature,
        # K), and/or ffac and Tfac (faculae); the optional Tphot prior is the photosphere temperature (K), which is
        # star_effective_temperature otherwise. The transit depth is multiplied by
        #     epsilon = 1 / [ 1 - fspot (1 - F_spot/F_phot) - ffac (1 - F_fac/F_phot) ],
        # with PHOENIX spectra (pRT's rackham_stellar_spot_correction) averaged over the model (or data) bins. These
        # priors can have instrument suffixes (e.g., fspot_NIRSpec, for visits with different spot coverage); priors
        # without a suffix apply to all transmission instruments (and not to occultation instruments). Only with
        # code='petit' (pRT's PHOENIX table, 2002 to 34080 K), or of the stellar grid with code='bear'
        # (bear_settings['stellar_grid']). The temperatures must be in the range of these spectra.
        # code: 'petit' (petitRADTRANS, default) or 'bear' (BeAR; see bear_model.py). With code='bear':
        #       - petitRADTRANS is not needed; species are BeAR symbols (e.g., H2O, CO, CO2, CH4), CIA are 'H2--H2',
        #         'H2--He', 'H--He', and 'H-' (continuum), and Rayleigh species are H, H2, He, CO, CO2, CH4, H2O;
        #       - all abundances are VMRs (petit_vmr is always True);
        #       - resolution must be an integer: BeAR's constant resolving power (opacity sampling) of the model;
        #         default (resolution=None) R = 100,000 (BEAR_DEFAULT_RESOLUTION); chatak warns below R = 50,000, where
        #         the opacity sampling biases retrievals (check with model.check_sampling);
        #       - equilibrium chemistry is only with chemistry='fastchem';
        #       - the model is always integrated over the data bins (as BeAR does);
        #       - bear_settings (see bear_model.BEAR_DEFAULTS) gives the opacity folder ('opacity_path', or separate
        #         'molecule_path', 'atom_path', and 'cia_path', each defaulting to 'opacity_path'), BeAR's folder
        #         ('bear_path', or the BEAR_PATH environment variable), 'use_gpu', 'nb_omp_processes', and the stellar
        #         spectrum grid in BeAR's format ('stellar_grid', built with bear_utils.build_phoenix_grid; needed for
        #         occultations, stellar_weighting, and stellar contamination), and the 'backend' of transmission
        #         spectra: 'auto' (default; chatak's compiled BeAR extension if it is built, see bear_ext/build.sh,
        #         otherwise BeAR's Python module), 'extension', or 'python'. Both give the same spectra; the extension
        #         is faster with clouds or haze (no cloud optical-depth array is passed to BeAR's Python module).
        #       code='bear-native': BeAR's own retrieval models (bear.Retrieval; see bear_native.py): BeAR computes the
        #       atmosphere, the spectrum, the stellar contamination, and the binning to the data, for all instruments at
        #       once (one atmosphere: no instrument-specific atmosphere priors). The same settings as code='bear', and
        #       bear_settings['likelihood']: 'chatak' (default; BeAR's binned spectra with chatak's likelihood and noise
        #       models) or 'bear' (BeAR's likelihood: offsets, and sigma_w only with one instrument). Transmission only,
        #       with a fixed refP, isothermal, tcs, or tls temperature profiles, free chemistry with H2 and He in BeAR's
        #       solar ratio (filling_species = {'H2': 0.5, 'He': 0.085114}) or FastChem (direct mode, gas phase, no
        #       quenching or free species), a grey cloud deck (ctp; finite with tauc and cbp or cth), and stellar
        #       contamination priors without instrument suffixes; no haze, response functions, photometry, or convolution
        #       yet.
        # share_spectra: if True (default), instruments with the same atmosphere and model settings share one forward
        #                model spectrum, computed once per likelihood evaluation; each instrument then convolves,
        #                contaminates (stellar contamination), and bins its part of it. Instruments share a spectrum when
        #                they have the same model settings (mode, temperature profile, species, clouds, haze, resolution)
        #                and the same instrument-specific priors, apart from the priors that only act on their own spectrum
        #                (offset, sigma_w, linear models, GP, stellar contamination). With code='bear', all such
        #                instruments share one spectrum, whose grid leaves out the gaps between their wavelength ranges
        #                (with chatak's BeAR extension); with code='petit', only instruments with overlapping wavelength
        #                ranges share one (a pRT spectrum costs in proportion to its wavelength range). False: one
        #                spectrum per instrument (the default when restoring a run saved before this option existed).
        # likelihood: likelihood of each instrument (one name for all, or a {ins: name} dict; the others are 'gaussian'):
        #             'gaussian' (default; the standard one, with the noise models above), or 'crosscorr': the
        #             cross-correlation likelihood of high-resolution spectra, for depths. It compares data and model after
        #             removing a smooth continuum from both, with the noise level eliminated: only the spectral features
        #             count, not the depth level or slopes (robust against continuum systematics, but the information in
        #             the continuum is lost). See crosscorr.py. No offset_<ins>, sigma_w_<ins>, or GP priors for these
        #             instruments. An optional linescale (or linescale_<ins>) prior multiplies their model spectrum (1
        #             without it). With code='bear-native', it needs bear_settings['likelihood'] = 'chatak'.
        # crosscorr_settings: settings of the 'crosscorr' likelihood, one dict for all of these instruments or {ins: dict}:
        #             'degree' (default 2) of the continuum polynomials, 'breaks' (default None): wavelengths (micron) at
        #             which a new polynomial starts, and 'noise_scale': 'free' (default; the noise scale is integrated
        #             out) or 'fixed' (the uncertainties are taken as they are).
        # highres: ground-based high-resolution data, {ins: HighResData} (after their filter(); see highres.py and
        #             highres_model.py). In fits, their cross-correlation log-likelihood is added
        #             to that of the spectra in wavelength/depth/depth_err (leave these out to fit only high-resolution data).
        #             They are not part of instruments, and do not need a mode (HighResData has it). Forward runs: see
        #             generate_highres_models.
        #             Priors: Kp (km/s; needed), dv (constant velocity shift, km/s), vrot (rotation, km/s), sigwind (Gaussian
        #             broadening by winds, km/s), linescale (multiplies the planet's signal); each can be given for single
        #             data sets (e.g., dv_IGRINS). Fits need bounded (or normal) priors for the first four, which set the
        #             wavelength range of the model. Data sets without a linescale prior get a log-uniform one from 0.01 to 100
        #             in fits (give a fixed prior of 1 to leave it out), and 1 in forward runs.
        #             Their model has resolution=250000 ('bear') or 'lbl' with lbl_line_sampling=4 ('petit', the same resolving
        #             power). A resolution for all instruments does not change this in joint fits; use {ins: resolution} with
        #             the names of high-resolution data for other values. (lbl_line_sampling is the same for all instruments.)
        #             code='bear-native': with bear_settings['likelihood'] = 'chatak', all data have the same resolution (250000
        #             by default); with 'bear', BeAR computes the cross-correlation likelihood, too (without clouds, and the
        #             same Kp, dv, vrot, sigwind, and linescale priors for all high-resolution data; transits only if all
        #             exposures have the same transit_weight). See bear_native.py.
        # highres_settings: one dict for all of them or {ins: dict}: 'phase_function' of the dayside flux ('dayside'; None:
        #             constant; a function of the phase; or one value per exposure. Default: 'dayside', but None with BeAR's
        #             likelihood, which is wrong if the weights of the exposures change; for the same reason, transits whose
        #             transit_weight changes are an error with it), 'limb_darkening' (default 0) of the rotation profile,
        #             'star_smoothing' (km/s) of the stellar spectrum in eclipses (default: 0, but 240 with BeAR's likelihood, which does not shift the stellar lines to the velocity of the star), and 'noise_factor'
        #             (default 1): the log-likelihood of the high-resolution data is divided by it, for noise that is correlated
        #             between pixels. Uncertainties become about sqrt(noise_factor) times larger; it is (the ratio of true to
        #             quoted uncertainties)^2, from injections of planets or about the square of RetrievalPlots.noise_test's factor.
        #             It is a constant, not a free parameter (a fit would always choose the smallest value).
        # Normal runs save wavelength-space inputs and per-instrument modes.
        # Forward runs only need priors and output location.
        # Model settings (pressure grid, filling/CIA/Rayleigh species, etc.) are saved in setup.txt for every run;
        # when pin is provided, they are restored from there.
        passed_setup = {
            'pressure_range': pressure_range,
            'pressure_points': pressure_points,
            'wavelength_range': wavelength_range,
            'filling_species': filling_species,
            'filling_line': filling_line,
            'cia': cia,
            'rayleigh_species': rayleigh_species,
            'lbl_line_sampling': lbl_line_sampling,
            'code': code,
            'petit_vmr': petit_vmr,
            'matern_eps': matern_eps,
            'star_effective_temperature': star_effective_temperature,
            'photometric': photometric,
            'detector_type': detector_type,
            'stellar_weighting': stellar_weighting,
            'chemistry': chemistry,
            'line_species': line_species,
            'chemistry_settings': chemistry_settings,
            'bear_settings': bear_settings,
            'share_spectra': share_spectra,
            'likelihood': likelihood,
            'crosscorr_settings': crosscorr_settings,
        }
        ## BeAR uses volume mixing ratios only (petit_vmr is always True with code='bear').
        if code in BEAR_CODES and petit_vmr is False:
            raise ValueError(f"code='{code}' uses volume mixing ratios only; do not pass petit_vmr=False (all abundances "
                             f"are VMRs with code='{code}').")

        self.wavelength = wavelength
        self.depth = depth
        self.depth_err = depth_err
        self.wav_band = wav_band
        self.res_func = res_func
        self.priors = priors
        self.LM_regressors = LM_regressors
        self.GP_regressors = GP_regressors
        self.NLM = NLM
        self.pout = pout
        self.pin = pin
        self.mode = mode
        self.instruments = []
        self.highres = highres or {}
        self.highres_settings = highres_settings or {}
        self.highres_models = {}
        self.highres_instruments = []       # high-resolution data sets of a fit (instruments: only the other data)
        self.highres_resolution = {}        # and the resolution of their models
        if self.highres_settings and not self.highres:
            raise ValueError('highres_settings are only used with highres data.')
        if self.highres:
            if self.pin is not None:
                raise ValueError('When pin is provided, do not pass highres; the data will be restored from disk.')
            self._check_highres()
            if self.mode in FORWARD_MODES:
                resolution = self._check_highres_resolution(resolution, code)
            else:
                resolution = self._separate_highres(resolution, code, (bear_settings or {}).get('likelihood', None) == 'bear')
            if code not in BEAR_CODES and lbl_line_sampling is None:
                passed_setup['lbl_line_sampling'] = HIGHRES_LBL_SAMPLING
        self.resolution = resolution

        if self.pout is not None and self.pout[-1] != '/':
            self.pout = self.pout + '/'

        ## Setting the above model settings (with their defaults if not provided).
        for key, value in passed_setup.items():
            if value is None:
                value = self._setup_defaults[key]
                # Copy mutable defaults so that instances do not share them.
                value = type(value)(value) if isinstance(value, (list, dict)) else value
            setattr(self, key, value)

        ## Default resolution (resolution=None): petitRADTRANS' correlated-k tables, BeAR's R = 100,000
        if self.pin is None and self.resolution is None:
            self.resolution = BEAR_DEFAULT_RESOLUTION if self.code in BEAR_CODES else 'c-k'

        self._spectrum_file = 'spectrum_data.txt'
        self._response_file = 'response_data.txt'
        self._priors_file = 'priors.txt'
        self._setup_file = 'setup.txt'
        self._lm_file = 'lm.txt'
        self._gp_file = 'gp.txt'
        self._nlm_file = 'nlm.txt'
        self._nlm_func_file = 'nlm_functions.pkl'
        self.verbose = verbose

        ## Check a single mode string before it decides between a forward run and a retrieval.
        if isinstance(self.mode, str):
            self._normalize_mode(self.mode, [])

        ## Secondary eclipse (occultation) spectra need the star's effective temperature.
        modes = self.mode.values() if isinstance(self.mode, dict) else [self.mode]
        if any(m in OCCULTATION_MODES for m in modes) and self.star_effective_temperature is None:
            raise ValueError('The occultations modes (secondary eclipse spectra) require star_effective_temperature.')

        if self.pin is not None:
            # Rerun mode: restore everything from the saved files.
            provided = [wavelength, depth, depth_err, wav_band, res_func, priors, pout, mode, LM_regressors, GP_regressors, NLM]
            if any(value is not None for value in provided):
                raise ValueError('When pin is provided, do not pass wavelength, depth, depth_err, wav_band, res_func, priors, pout, mode, LM_regressors, GP_regressors, or NLM.')
            if resolution is not None:
                raise ValueError('When pin is provided, do not pass resolution explicitly; it will be restored from disk.')
            self.read(passed_setup)
            if self.pout is None:
                self.pout = self.pin if self.pin[-1] == '/' else self.pin + '/'
            if isinstance(self.mode, (str, dict)):
                self.mode = self._normalize_mode(self.mode, self.instruments)
            if isinstance(self.resolution, (str, int, np.integer)):
                self.resolution = self._normalize_resolution(self.resolution, self.instruments)
            self._init_code()
            self._init_composition()
            self._init_chemistry()
            self._init_highres()
            self.datadict_preparation()
            self._set_wavelength_ranges()
            self.init_models()
            return

        if self.mode in FORWARD_MODES:
            # Forward-model runs only need priors and an output directory.
            if any(value is not None for value in [wavelength, depth, depth_err, wav_band, res_func]):
                raise ValueError('Forward mode does not use wavelength, depth, depth_err, wav_band, or res_func.')
            if photometric or stellar_weighting:
                raise ValueError('Forward mode does not use photometric or stellar_weighting.')
            if likelihood or crosscorr_settings:
                raise ValueError('Forward mode does not use likelihood or crosscorr_settings.')
            if self.priors is None or self.pout is None:
                raise ValueError('Forward mode requires priors and pout.')
            self._validate_priors()
            self._init_highres()
            self._init_code()
            self._init_composition()
            if self.composition is not None:
                raise ValueError('clr/dirichlet priors are only for retrievals; for forward models, provide fixed abundances (VMRs with petit_vmr=True).')
            self._init_chemistry()
            if not os.path.exists(self.pout):
                os.makedirs(self.pout)
            self.instruments = ['FORWARD']
            self.mode = self._normalize_mode(self.mode, self.instruments)
            if self.resolution is not None and isinstance(self.resolution, (str, int, np.integer)):
                self.resolution = self._normalize_resolution(self.resolution, self.instruments)
            self.save()
            self.datadict_preparation()

            ## Wavelength ranges for forward runs are not defined by data, so we set them to None. The forward model code will need to handle this appropriately (e.g., by using the full wavelength range of the opacity files or a user-specified range).
            if self.wavelength_range is not None:
                self.data_dict['FORWARD']['wav_min'] = self.wavelength_range[0]
                self.data_dict['FORWARD']['wav_max'] = self.wavelength_range[1]
            else:
                self.data_dict['FORWARD']['wav_min'] = 0.1
                self.data_dict['FORWARD']['wav_max'] = 30.

            # Initialize the models
            self.init_models()
            return

        if self.wavelength is None or self.depth is None or self.depth_err is None:
            raise ValueError('For a new run, wavelength, depth, and depth_err are required.')
        if self.priors is None or self.pout is None or self.mode is None:
            raise ValueError('For a new run, provide wavelength, depth, depth_err, priors, pout, and mode.')

        if self.wav_band is None and self.res_func is None:
            self.wav_band, self.res_func = {}, {}
        elif (self.wav_band is None) != (self.res_func is None):
            raise ValueError('wav_band and res_func must both be provided or both be None.')

        self.mode = self._normalize_mode(self.mode, self.wavelength.keys())
        self.resolution = self._normalize_resolution(self.resolution, self.wavelength.keys())
        if any(value is None for value in self.resolution.values()):
            raise ValueError('resolution must be provided for all instruments in normal runs.')
        self._validate_inputs()
        self._init_code()
        self._init_composition()
        self._init_chemistry()
        self.instruments = sorted(self.wavelength.keys())
        self._init_highres()

        if not os.path.exists(self.pout):
            os.makedirs(self.pout)

        self.save()
        self.datadict_preparation()
        self._set_wavelength_ranges()

        # Initialize the models
        self.init_models()

    def _check_highres(self):
        ## Checks of the high-resolution data (highres) that do not need the other settings.
        if not isinstance(self.highres, dict):
            raise TypeError('highres must be a dict of HighResData objects with instrument names as keys.')
        for ins, night in self.highres.items():
            if not isinstance(night, highres.HighResData):
                raise TypeError(f'highres[{ins!r}] must be a HighResData object.')
            if '_' in ins:
                raise ValueError(f'The name of high-resolution data cannot contain an underscore: {ins}.')
            if ins == 'FORWARD' or ( isinstance(self.wavelength, dict) and ins in self.wavelength ):
                raise ValueError(f'The high-resolution data {ins} need another name: it is already used.')

    def _check_highres_resolution(self, resolution, code):
        ## Resolution of the model of high-resolution data, with its default (None).
        if code in BEAR_CODES:
            return HIGHRES_RESOLUTION if resolution is None else resolution
        if resolution not in (None, 'lbl'):
            raise ValueError("High-resolution data (highres) need line-by-line opacities with petitRADTRANS: "
                             f"resolution='lbl', not {resolution!r}.")
        return 'lbl'

    def _separate_highres(self, resolution, code, bear_likelihood):
        ## Fits with high-resolution data: leaves only the other data in self.mode, sets highres_resolution, and returns the
        ## resolution of the other data. Fits of high-resolution data alone get empty wavelength, depth, and depth_err.
        ## bear_likelihood: bear_settings['likelihood'] = 'bear'.
        if self.wavelength is None and self.depth is None and self.depth_err is None:
            self.wavelength, self.depth, self.depth_err = {}, {}, {}
        alone = not self.wavelength
        modes = self.mode if isinstance(self.mode, dict) else { ins: self.mode for ins in self.highres if self.mode is not None }
        for ins, night in self.highres.items():
            if modes.get(ins, night.mode) != night.mode:
                raise ValueError(f"The high-resolution data {ins} have mode {night.mode!r}, not {modes[ins]!r} (in joint fits "
                                 "with different modes, give mode as a dict of the other instruments).")
        if isinstance(self.mode, dict) or alone:
            self.mode = { ins: value for ins, value in modes.items() if ins not in self.highres }

        if code == 'bear-native' and not bear_likelihood:
            ## One BeAR spectrum, so one resolution, for all data
            values = set(resolution.values()) if isinstance(resolution, dict) else {resolution}
            if len(values) > 1:
                raise ValueError("code='bear-native' computes one spectrum for all data, so they need the same resolution, not "
                                 f"{resolution} (with bear_settings['likelihood'] = 'bear', high-resolution data have their own).")
            value = self._check_highres_resolution(values.pop() if values else None, code)
            if resolution is None and not alone:
                print(f"The model of all data has resolution {value}, which the high-resolution data need (code='bear-native').")
            self.highres_resolution = { ins: value for ins in sorted(self.highres) }
            return None if alone else value

        given = {}
        if isinstance(resolution, dict):
            given = { ins: value for ins, value in resolution.items() if ins in self.highres }
            resolution = { ins: value for ins, value in resolution.items() if ins not in self.highres } or None
        elif alone:
            given, resolution = { ins: resolution for ins in self.highres }, None
        self.highres_resolution = { ins: self._check_highres_resolution(given.get(ins, None), code) for ins in sorted(self.highres) }
        if code == 'bear-native' and len(set(self.highres_resolution.values())) > 1:
            raise ValueError(f"code='bear-native' needs the same resolution for all high-resolution data, not {self.highres_resolution}.")
        return resolution

    def _init_highres(self):
        ## High-resolution data: their models (highres_model.HighResModel), the names of their priors, and the wavelength
        ## range of the forward model. In fits, also the default line scale priors, and the entries in mode and resolution.
        if not self.highres:
            return
        forward = self.mode in FORWARD_MODES
        for ins, night in self.highres.items():
            if forward and night.mode != self.mode[len('forward-'):]:
                raise ValueError(f"The high-resolution data {ins} have mode {night.mode!r}, but the run has mode {self.mode!r}.")
            if night.mode in OCCULTATION_MODES and self.star_effective_temperature is None:
                raise ValueError(f'The high-resolution data {ins} (secondary eclipse spectra) require star_effective_temperature.')
        settings = highres_model.normalize_settings(self.highres_settings, self.highres)
        bear_likelihood = not forward and self.code == 'bear-native' and self.bear_settings['likelihood'] == 'bear'
        constant = []
        for ins in sorted(self.highres):
            if isinstance(settings[ins]['phase_function'], str) and settings[ins]['phase_function'] == 'default':
                if bear_likelihood and self.highres[ins].mode in OCCULTATION_MODES:
                    constant.append(ins)
                settings[ins]['phase_function'] = None if ins in constant else 'dayside'
        if constant:
            print(f"The model of {', '.join(constant)} has no phase function, because BeAR's likelihood only removes the level of the planet "
                  "signal if it is constant in time (highres_settings['phase_function']).")
        if bear_likelihood:
            smoothed = [ins for ins in sorted(self.highres) if self.highres[ins].mode in OCCULTATION_MODES and settings[ins]['star_smoothing'] is None]
            for ins in smoothed:
                settings[ins]['star_smoothing'] = highres_model.BEAR_STAR_SMOOTHING
            if smoothed:
                print(f"The stellar spectrum of {', '.join(smoothed)} is smoothed by {highres_model.BEAR_STAR_SMOOTHING:g} km/s, because BeAR's "
                      "likelihood does not shift the stellar lines to the velocity of the star (highres_settings['star_smoothing']; 0: no smoothing).")
        self._check_highres_priors()
        if not forward:
            self._add_highres_priors()
        self.highres_names = highres_model.parameter_names(self.priors, self.highres)
        self.highres_models = { ins: highres_model.HighResModel(night, name=ins, **settings[ins])
                                for ins, night in self.highres.items() }
        for ins, hr in self.highres_models.items():
            ## A phase function given as a function or an array: its values (they can be saved in setup.txt, and pickled)
            if settings[ins]['phase_function'] is not None and not isinstance(settings[ins]['phase_function'], str):
                settings[ins]['phase_function'] = None if hr.transmission else [float(value) for value in hr.weight]
                hr.settings['phase_function'] = settings[ins]['phase_function']
        if bear_likelihood:
            self._check_highres_weights()
        self.highres_settings = settings

        ranges = { ins: self._highres_range(ins) for ins in self.highres }
        if forward:
            if self.wavelength_range is None:
                self.wavelength_range = [min(lo for lo, _ in ranges.values()), max(hi for _, hi in ranges.values())]
            return
        self.highres_instruments = sorted(self.highres)
        self._highres_ranges = ranges
        for ins in self.highres_instruments:
            self.mode[ins] = self.highres[ins].mode
            self.resolution[ins] = self.highres_resolution[ins]

    def _check_highres_weights(self):
        ## BeAR's likelihood leaves the level of the planet signal (transit depth, continuum of Fp/Fs) in the model. If the weights of the
        ## exposures change, the time filter does not remove it: false lines at all stellar and telluric lines, which normalised data
        ## do not have (Notes/high_resolution_retrieval_notes.md, 8f).
        for ins, hr in sorted(self.highres_models.items()):
            lo, hi = np.min(hr.weight), np.max(hr.weight)
            if hi - lo <= highres_model.BEAR_MAX_WEIGHT_CHANGE * np.max(np.abs(hr.weight)):
                continue
            reason = ( f"bear_settings['likelihood'] = 'bear' leaves the level of the planet signal in the model, and the time filter only removes "
                       f"it if all exposures have the same weight, but the {'transit weights' if hr.transmission else 'phase function'} of {ins} "
                       f"{'go' if hr.transmission else 'goes'} from {lo:.3g} to {hi:.3g}" )
            if hr.transmission:
                raise ValueError(f"{reason}. The model would have false signals at the stellar and telluric lines: use "
                                 "bear_settings['likelihood'] = 'chatak'.")
            warnings.warn(f"{reason}. This favours too hot planets and too large line scales: use highres_settings['phase_function'] = None "
                          "(the default with this likelihood), or bear_settings['likelihood'] = 'chatak'.")

    def _check_highres_priors(self):
        ## Priors with the name of a high-resolution data set that have no meaning for it, and priors of the high-resolution
        ## model that apply to no data set.
        for pri in self.priors:
            first, *suffix = pri.split('_')
            named = [ins for ins in suffix if ins in self.highres]
            if named and ( first in ('offset', 'sigma', 'GP') or first.lower().startswith('theta') or
                           first in tlse.STELLAR_CONTAMINATION_PRIORS ):
                raise ValueError(f'The prior {pri} does not apply to high-resolution data ({", ".join(named)}).')
            if first in highres_model.PARAMETERS and suffix and not named and not \
                    ( first == crosscorr.LINE_SCALE and isinstance(self.wavelength, dict) and set(suffix) & set(self.wavelength) ):
                raise ValueError(f'The prior {pri} does not apply to any data; high-resolution data: {", ".join(sorted(self.highres))}.')

    def _add_highres_priors(self):
        ## Fits: a log-uniform line scale prior for the high-resolution data without one.
        names = highres_model.parameter_names(self.priors, self.highres)
        missing = [ins for ins in sorted(self.highres) if crosscorr.LINE_SCALE not in names[ins]]
        if missing:
            if self.code == 'bear-native' and self.bear_settings['likelihood'] == 'bear':
                missing = ['_'.join(missing)]           # (BeAR's likelihood has one line scale for all of them)
            self.priors = {**self.priors, **{ f'{crosscorr.LINE_SCALE}_{ins}': {'distribution': 'loguniform',
                                              'hyperparameters': list(HIGHRES_LINE_SCALE)} for ins in missing }}
            print(f'Added log-uniform line scale priors from {HIGHRES_LINE_SCALE[0]} to {HIGHRES_LINE_SCALE[1]} for the '
                  'high-resolution data without one: ' + ', '.join(f'{crosscorr.LINE_SCALE}_{ins}' for ins in missing) + '.')

    def _highres_range(self, ins):
        ## Wavelength range (micron) of the model of high-resolution data set ins: what it needs (highres_model_range), and
        ## a margin of 30 km/s (the first and last points of a model grid can be just inside its range).
        lo, hi = self.highres_model_range(ins)
        return lo * ( 1. - 1e-4 ), hi * ( 1. + 1e-4 )

    def highres_model_range(self, ins):
        """Wavelength range (micron) that the model of high-resolution data set ins needs for all values its priors allow."""
        ranges = {}
        for name, pri in self.highres_names[ins].items():
            if name == crosscorr.LINE_SCALE:
                continue
            prior = self.priors[pri]
            ranges[name] = self._prior_support(prior)
            if prior['distribution'].lower() == 'normal':
                ## (the samplers' numbers between 0 and 1 cannot give values further away than ~8.2 sigma)
                mean, sigma = prior['hyperparameters']
                ranges[name] = ( mean - 10. * sigma, mean + 10. * sigma )
            if not np.all(np.isfinite(ranges[name])):
                raise ValueError(f"The {pri} prior needs bounds (e.g., 'uniform' or 'truncatednormal'): they set the wavelength "
                                 'range of the model.')
        lo, hi = self.highres_models[ins].wavelength_range(**ranges)
        return float(lo), float(hi)

    def highres_copy(self, Kp, dv, folder='highres_maps'):
        """A copy of this object with only its high-resolution data, whose model covers the velocities Kp and dv (ranges, km/s; for all
        values of vrot and sigwind that the priors allow) instead of only those in the priors. For velocity maps after a fit; its
        models are set up again (the opacities are read again), in the sub-folder `folder` of pout."""
        if not self.highres_instruments:
            raise ValueError('highres_copy needs a fit with high-resolution data (highres).')
        out = copy.copy(self)
        out.pout = os.path.join(self.pout, folder)
        os.makedirs(out.pout, exist_ok=True)
        out.instruments, out.mode, out.resolution = [], {}, {}
        out.wavelength, out.depth, out.depth_err, out.wav_band, out.res_func = {}, {}, {}, {}, {}
        out.likelihood, out.crosscorr_settings = {}, {}
        if self.code in BEAR_CODES:
            out.bear_settings = {**self.bear_settings, 'likelihood': 'chatak'}
        out._init_highres()
        for ins, hr in out.highres_models.items():
            wide = { name: self._prior_support(self.priors[pri]) for name, pri in out.highres_names[ins].items() if name in ('vrot', 'sigwind') }
            wide = { name: value if np.all(np.isfinite(value)) else (0., 50.) for name, value in wide.items() }
            lo, hi = hr.wavelength_range(Kp=Kp, dv=dv, **wide)
            out._highres_ranges[ins] = ( min(lo * ( 1. - 1e-4 ), self._highres_ranges[ins][0]), max(hi * ( 1. + 1e-4 ), self._highres_ranges[ins][1]) )
        out.datadict_preparation()
        out._set_wavelength_ranges()
        out.init_models()
        return out

    def highres_parameters(self, ins, parameter_values):
        """Parameters of the high-resolution model of data set ins ({Kp, dv, vrot, sigwind, linescale: value})."""
        names = self.highres_names[ins]
        return { name: float(parameter_values[names[name]]) if name in names else default
                 for name, default in highres_model.PARAMETERS.items() }

    def _set_wavelength_ranges(self):
        ## Calculating the wavelength ranges for each instrument and saving them in the data dictionary.
        for ins in self.instruments:
            if self.photometric.get(ins, False):
                ## Photometric data: the model must cover the full (non-zero) extent of the response function.
                lo, hi = response_extent(self.wav_band[ins], self.res_func[ins])
                pad = 0.01 * ( hi - lo )
                self.data_dict[ins]['wav_min'] = lo - pad
                self.data_dict[ins]['wav_max'] = hi + pad
            else:
                ## Spectroscopic data: cover the outer bin edges (half of the spacing) with some margin.
                self.data_dict[ins]['wav_min'] = np.min(self.wavelength[ins]) - ( 1.2 * np.median( np.abs( np.diff( self.wavelength[ins] ) ) ) )
                self.data_dict[ins]['wav_max'] = np.max(self.wavelength[ins]) + ( 1.2 * np.median( np.abs( np.diff( self.wavelength[ins] ) ) ) )
        ## High-resolution data: all Doppler shifts and broadening that the priors allow.
        for ins in self.highres_instruments:
            self.data_dict[ins]['wav_min'], self.data_dict[ins]['wav_max'] = self._highres_ranges[ins]

    def model_range(self, ins):
        """Wavelength range (micron) of the model spectrum of instrument ins: its range (wav_min, wav_max), extended by
        the margin needed for the convolution with its instrument profile (see extend_model_ranges)."""
        dd = self.data_dict[ins]
        return min(dd['wav_min'], dd.get('conv_min', np.inf)), max(dd['wav_max'], dd.get('conv_max', -np.inf))

    def extend_model_ranges(self, ranges):
        """Extend the model wavelength ranges ({ins: (lo, hi)}, micron) to cover the convolution with the instrument
        profiles (set by model() with convolve=True: 5 sigma beyond the outer bin edges); the ranges only grow. If a
        range grows, the models are set up again (code='petit' and 'bear'; bear-native extends its own grid).
        Returns whether they were."""
        if self.code == 'bear-native':
            return False
        changed = []
        for ins, (lo, hi) in ranges.items():
            old_lo, old_hi = self.model_range(ins)
            dd = self.data_dict[ins]
            dd['conv_min'] = min(lo, dd.get('conv_min', np.inf))
            dd['conv_max'] = max(hi, dd.get('conv_max', -np.inf))
            if self.model_range(ins) != ( old_lo, old_hi ):
                changed.append(ins)
        if changed:
            if self.verbose:
                print('Extending the model wavelength range of ' + ', '.join(changed) + ' by 5 sigma of the instrument '
                      'profile for the convolution; setting up the models again.')
            self.init_models()
        return bool(changed)

    def _init_code(self):
        ## Validate the forward-model code and its settings.
        if self.code not in SUPPORTED_CODES:
            raise ValueError(f"Unknown code {self.code!r}; must be one of {SUPPORTED_CODES}.")
        if self.code not in BEAR_CODES:
            return
        self.bear_settings = bear_model.normalize_settings(self.bear_settings)
        self.petit_vmr = True
        if self.chemistry == 'easychem':
            raise ValueError(f"chemistry='easychem' (pRT's equilibrium chemistry table) is not available with "
                             f"code='{self.code}'; use chemistry='fastchem'.")
        likelihood = self.bear_settings['likelihood']
        if likelihood not in bear_native.LIKELIHOODS:
            raise ValueError(f"bear_settings['likelihood'] must be one of {bear_native.LIKELIHOODS}, not {likelihood!r}.")
        if self.code == 'bear' and likelihood != 'chatak':
            raise ValueError("bear_settings['likelihood'] = 'bear' (BeAR's likelihood) needs code='bear-native'.")
        if likelihood == 'bear' and isinstance(self.likelihood, dict) and 'crosscorr' in self.likelihood.values():
            raise ValueError("With bear_settings['likelihood'] = 'bear', BeAR computes the likelihood, which has no "
                             "'crosscorr' likelihood for depths; use bear_settings['likelihood'] = 'chatak'.")
        self._check_bear_resolution()

    def _check_bear_resolution(self):
        ## Warns if a BeAR resolving power is below BEAR_WARN_RESOLUTION (opacity sampling, see BEAR_DEFAULT_RESOLUTION).
        values = self.resolution.values() if isinstance(self.resolution, dict) else [self.resolution]
        low = sorted({ int(v) for v in values if isinstance(v, (int, np.integer)) and v < BEAR_WARN_RESOLUTION })
        if low:
            warnings.warn(f"code='{self.code}' with resolution {low}: BeAR samples its opacity tables at this resolving "
                          f"power, and below R ~ {BEAR_WARN_RESOLUTION} the sampling error can bias retrievals by "
                          f"several sigma (injection tests with NIRCam data: 3.7-13 sigma at R = 20,000). The default "
                          f"is R = {BEAR_DEFAULT_RESOLUTION}. Check your data with model(data).check_sampling(parameter_values) "
                          "(chatak.sampling).")

    def bear_stellar_spectra(self):
        ## Stellar spectra of bear_settings['stellar_grid'] (code='bear'), at the grid's log g and [M/H].
        if getattr(self, '_bear_stellar_spectra', None) is None:
            folder = self.bear_settings.get('stellar_grid', None)
            if folder is None:
                raise ValueError("With code='bear', occultations, stellar_weighting, and stellar contamination need a "
                                 "stellar spectrum grid: set bear_settings['stellar_grid'] (build one with "
                                 "chatak.bear_utils.build_phoenix_grid).")
            self._bear_stellar_spectra = bu.StellarSpectra(folder, self.bear_settings['star_logg'],
                                                           self.bear_settings['star_metallicity'])
        return self._bear_stellar_spectra

    def _init_composition(self):
        ## Detect composition (clr/dirichlet, with optional metal fraction) priors on the line species and validate them.
        ## self.composition is None if no such priors are given.
        self.composition = composition.composition_from_priors(self.priors, filling_species=self.filling_species,\
                                                               filling_line=self.filling_line, petit_vmr=self.petit_vmr)
        if self.composition is not None and self.verbose:
            print(f"Using {self.composition['scheme']} composition priors on {self.composition['species']} with background {self.composition['background']}.")

    @staticmethod
    def _prior_support(prior):
        ## Range of values a prior can take (used to check/define the equilibrium chemistry ranges).
        dist, hyper = prior['distribution'].lower(), prior['hyperparameters']
        if dist == 'fixed':
            return float(hyper), float(hyper)
        if dist in ('uniform', 'loguniform', 'jeffreys'):
            return float(hyper[0]), float(hyper[1])
        if dist == 'truncatednormal':
            return float(hyper[2]), float(hyper[3])
        if dist in ('beta', 'logituniform'):
            return 0., 1.
        return -np.inf, np.inf

    def _init_chemistry(self):
        ## Validate the chemistry model ('free', 'easychem', or 'fastchem') and its settings.
        self.chemistry_settings = chem.normalize_settings(self.chemistry, self.chemistry_settings)
        self.line_species = list(self.line_species)
        self._chemistry_ranges = {}
        ## Element ratio priors (XtoY other than CtoO, e.g., NtoO), by name without instrument suffix.
        self.element_ratios = sorted({ pri.split('_')[0] for pri in self.priors
                                       if chem.element_ratio(pri.split('_')[0]) is not None } - {'CtoO'})
        if self.element_ratios and ( self.chemistry != 'fastchem' or self.chemistry_settings['mode'] != 'direct' ):
            raise ValueError(f"Element ratio priors ({', '.join(self.element_ratios)}) need chemistry='fastchem' in "
                             f"direct mode (chemistry_settings['mode'] = 'direct').")
        if self.chemistry == 'free':
            if len(self.line_species) > 0:
                raise ValueError("line_species is only used with equilibrium chemistry; with chemistry='free', the line "
                                 "species are set by the line-* priors.")
            return

        if self.composition is not None:
            raise ValueError('clr/dirichlet composition priors are only for free chemistry.')
        if len(self.filling_species) > 0 or len(self.filling_line) > 0:
            raise ValueError('filling_species and filling_line are not used with equilibrium chemistry '
                             '(H2, He, and the other species come from the chemistry).')
        for species in self.line_species:
            if not isinstance(species, str):
                raise TypeError(f'line_species must be a list of species names, not {self.line_species}.')

        ## Equilibrium chemistry priors: logZ and CtoO are required, logPquench is optional.
        for name in chem.EQUILIBRIUM_PRIORS:
            names = [pri for pri in self.priors if pri.split('_')[0] == name]
            if len(names) == 0:
                if name != 'logPquench':
                    raise ValueError(f"chemistry='{self.chemistry}' requires a {name} prior "
                                     f"({'[M/H] in dex' if name == 'logZ' else 'C/O number ratio'}).")
                continue
            supports = [self._prior_support(self.priors[pri]) for pri in names]
            self._chemistry_ranges[name] = (min(s[0] for s in supports), max(s[1] for s in supports))
            if name == 'CtoO' and self._chemistry_ranges[name][0] <= 0:
                raise ValueError('The CtoO prior must only allow positive values.')

        ## Element ratios: positive priors, and a consistent set (each element set once, no loops; see chemistry.py).
        for name in self.element_ratios:
            supports = [self._prior_support(self.priors[pri]) for pri in self.priors if pri.split('_')[0] == name]
            if min(s[0] for s in supports) <= 0:
                raise ValueError(f'The {name} prior must only allow positive values.')
        chem.order_element_ratios(['CtoO'] + self.element_ratios)

        if self.chemistry == 'easychem':
            ## pRT clips values outside its pre-calculated table without warning, so check the ranges here.
            bounds = chem.PRTTableChemistry().bounds()
            for name in ('logZ', 'CtoO'):
                lo, hi = self._chemistry_ranges[name]
                ## Tolerance: the table bounds are stored in single precision (e.g., C/O = 0.1000000015).
                if lo < bounds[name][0] - 1e-6 or hi > bounds[name][1] + 1e-6:
                    raise ValueError(f'The {name} priors allow [{lo}, {hi}], outside the range of pRT\'s equilibrium '
                                     f'chemistry table [{bounds[name][0]:.3g}, {bounds[name][1]:.3g}].')
            p_lo, p_hi = 10.**self.pressure_range[0], 10.**self.pressure_range[1]
            if p_lo < bounds['P'][0] * ( 1 - 1e-6 ) or p_hi > bounds['P'][1] * ( 1 + 1e-6 ):
                raise ValueError(f'pressure_range {self.pressure_range} is outside the pressure range of pRT\'s '
                                 f'equilibrium chemistry table [{bounds["P"][0]:.1e}, {bounds["P"][1]:.1e}] bar.')

    def _normalize_mode(self, mode, instrument_keys):
        # Allow either a single mode string (for all instruments) or a per-instrument mode dict.
        valid = RETRIEVAL_MODES + FORWARD_MODES
        if isinstance(mode, str):
            if mode not in valid:
                raise ValueError(f"Invalid mode '{mode}': mode must be one of {valid}, or a dict of "
                                 f"{RETRIEVAL_MODES} values with instrument names as keys.")
            return {ins: mode for ins in instrument_keys}
        if isinstance(mode, dict):
            if set(mode.keys()) != set(instrument_keys):
                raise ValueError('mode must have the same instrument keys as wavelength, depth, and depth_err.')
            normalized = {}
            for ins, value in mode.items():
                if value not in valid:
                    raise ValueError(f"Invalid mode for instrument {ins}: {value} (must be one of {valid}).")
                normalized[ins] = value
            return normalized
        raise TypeError(f"mode must be either a dict of instrument modes or one of {valid}.")

    def _normalize_resolution(self, resolution, instrument_keys):
        # Allow a single resolution value/string for all instruments or a per-instrument dict.
        if resolution is None:
            return {ins: None for ins in instrument_keys}
        if isinstance(resolution, (str, int, np.integer)):
            return {ins: resolution for ins in instrument_keys}
        if isinstance(resolution, dict):
            if set(resolution.keys()) != set(instrument_keys):
                raise ValueError('resolution must have the same instrument keys as wavelength, depth, and depth_err.')
            normalized = {}
            for ins, value in resolution.items():
                if not isinstance(value, (str, int, np.integer)):
                    raise TypeError(f'resolution for instrument {ins} must be a string or integer.')
                normalized[ins] = value
            return normalized
        raise TypeError("resolution must be either a dict, a string, an integer, or None.")

    def _validate_priors(self):
        if not isinstance(self.priors, dict):
            raise TypeError('priors must be a dict with parameter names as keys.')
        for param, value in self.priors.items():
            if not isinstance(value, dict):
                raise TypeError(f'Prior entry for {param} must be a dict.')
            if set(value.keys()) != {'distribution', 'hyperparameters'}:
                raise ValueError(f'Prior entry for {param} must contain distribution and hyperparameters.')

    def _validate_inputs(self):
        # Validate normal-run spectral inputs and the per-instrument mode mapping.
        for name, value in [('wavelength', self.wavelength), ('depth', self.depth), ('depth_err', self.depth_err)]:
            if not isinstance(value, dict):
                raise TypeError(f'{name} must be a dict with instrument names as keys.')

        spec_keys = set(self.wavelength.keys())
        if set(self.depth.keys()) != spec_keys or set(self.depth_err.keys()) != spec_keys:
            raise ValueError('wavelength, depth, and depth_err must have identical instrument keys.')

        if not isinstance(self.mode, dict):
            raise TypeError('mode must be a dict with instrument names as keys for normal runs.')
        if set(self.mode.keys()) != spec_keys:
            raise ValueError('mode must have identical instrument keys as wavelength, depth, and depth_err.')

        if not isinstance(self.resolution, dict):
            raise TypeError('resolution must be a dict with instrument names as keys for normal runs.')
        if set(self.resolution.keys()) != spec_keys:
            raise ValueError('resolution must have identical instrument keys as wavelength, depth, and depth_err.')

        for ins in spec_keys:
            w = np.asarray(self.wavelength[ins], dtype=float)
            d = np.asarray(self.depth[ins], dtype=float)
            e = np.asarray(self.depth_err[ins], dtype=float)
            if not (w.ndim == d.ndim == e.ndim == 1):
                raise ValueError(f'Spectral arrays for instrument {ins} must be 1D.')
            if not (len(w) == len(d) == len(e)):
                raise ValueError(f'wavelength/depth/depth_err length mismatch for instrument {ins}.')
            if self.mode[ins] not in RETRIEVAL_MODES:
                raise ValueError(f"mode for instrument {ins} must be either 'transmission' or 'occultations'.")
            if self.resolution[ins] is not None and not isinstance(self.resolution[ins], (str, int, np.integer)):
                raise TypeError(f'resolution for instrument {ins} must be a string or integer.')

        self._validate_responses(spec_keys)
        self._validate_priors()
        self._validate_regressors()
        self._validate_likelihood(spec_keys)

    def _validate_likelihood(self, spec_keys):
        # Validate the likelihood of each instrument ('gaussian' or 'crosscorr'), its settings, and the priors that go with it.
        self.likelihood = crosscorr.normalize_likelihood(self.likelihood, spec_keys)
        self.crosscorr_settings = crosscorr.normalize_settings(self.crosscorr_settings, self.likelihood)
        crosscorr.check_priors(self.priors, self.likelihood, highres=self.highres)
        for ins in self.crosscorr_settings:
            if self.GP_regressors and ins in self.GP_regressors:
                raise ValueError(f"Gaussian processes (GP_regressors) are not available with the 'crosscorr' likelihood "
                                 f'(instrument {ins}).')
            ## Built here to check the data (enough points, valid uncertainties) before anything is saved.
            continuum = self.continuum_filter(ins)
            if self.LM_regressors and ins in self.LM_regressors:
                removed = continuum.degenerate_columns(self.LM_regressors[ins])
                if removed:
                    warnings.warn(f"The 'crosscorr' likelihood of instrument {ins} removes the linear regressor(s) "
                                  f"{', '.join(f'theta{k}_{ins}' for k in removed)} with the continuum: their priors are "
                                  "not constrained by the data, and can be left out.")

    def continuum_filter(self, ins):
        # Continuum filter and likelihood (crosscorr.ContinuumFilter) of an instrument with the 'crosscorr' likelihood.
        return crosscorr.ContinuumFilter(self.wavelength[ins], self.depth[ins], self.depth_err[ins], name=ins,
                                         **self.crosscorr_settings[ins])

    def _normalize_instrument_flags(self, value, instrument_keys, name):
        # Normalise a per-instrument boolean option given as None/bool, an instrument name, a list of names, or a dict.
        instrument_keys = set(instrument_keys)
        if value is None or value is False:
            return {ins: False for ins in instrument_keys}
        if value is True:
            return {ins: True for ins in instrument_keys}
        if isinstance(value, str):
            value = [value]
        if isinstance(value, (list, tuple, set)):
            value = {ins: True for ins in value}
        if not isinstance(value, dict):
            raise TypeError(f'{name} must be a bool, an instrument name, a list of instrument names, or a dict of booleans.')
        unknown = set(value.keys()) - instrument_keys
        if unknown:
            raise ValueError(f'{name} has unknown instrument keys: {", ".join(sorted(unknown))}.')
        for ins, flag in value.items():
            if not isinstance(flag, (bool, np.bool_)):
                raise TypeError(f'{name} value for instrument {ins} must be a bool.')
        return {ins: bool(value.get(ins, False)) for ins in instrument_keys}

    def _normalize_detector_type(self, value, instrument_keys):
        # Detector type per instrument: 'photon' (default) or 'energy'.
        instrument_keys = set(instrument_keys)
        if value is None:
            value = 'photon'
        if isinstance(value, str):
            value = {ins: value for ins in instrument_keys}
        if not isinstance(value, dict):
            raise TypeError("detector_type must be 'photon', 'energy', or a dict of these with instrument names as keys.")
        unknown = set(value.keys()) - instrument_keys
        if unknown:
            raise ValueError(f'detector_type has unknown instrument keys: {", ".join(sorted(unknown))}.')
        normalized = {}
        for ins in instrument_keys:
            det = str(value.get(ins, 'photon')).lower()
            if det not in ['photon', 'energy']:
                raise ValueError(f"detector_type for instrument {ins} must be 'photon' or 'energy', not {value[ins]}.")
            normalized[ins] = det
        return normalized

    def _validate_responses(self, spec_keys):
        # Validate the optional response functions, and the photometric / detector_type / stellar_weighting options.
        if self.wav_band is None and self.res_func is None:
            self.wav_band, self.res_func = {}, {}
        if not isinstance(self.wav_band, dict) or not isinstance(self.res_func, dict):
            raise TypeError('wav_band and res_func must be dict objects when provided.')
        if set(self.wav_band.keys()) != set(self.res_func.keys()):
            raise ValueError('wav_band and res_func must have identical instrument keys.')
        unknown = set(self.wav_band.keys()) - spec_keys
        if unknown:
            raise ValueError(f'wav_band/res_func have unknown instrument keys: {", ".join(sorted(unknown))}.')

        for ins in list(self.wav_band.keys()):
            wb = np.asarray(self.wav_band[ins], dtype=float)
            rf = np.asarray(self.res_func[ins], dtype=float)
            if not (wb.ndim == rf.ndim == 1):
                raise ValueError(f'Response arrays for instrument {ins} must be 1D.')
            if len(wb) != len(rf):
                raise ValueError(f'wav_band/res_func length mismatch for instrument {ins}.')
            if len(wb) < 2:
                raise ValueError(f'Response function of instrument {ins} must have at least two points.')
            if np.any(~np.isfinite(wb)) or np.any(~np.isfinite(rf)):
                raise ValueError(f'Response function of instrument {ins} contains non-finite values.')
            if np.any(rf < 0):
                raise ValueError(f'Response function of instrument {ins} must be non-negative.')
            # Sort to ascending wavelengths (as BeAR does); wavelengths must be unique.
            order = np.argsort(wb)
            wb, rf = wb[order], rf[order]
            if np.any(np.diff(wb) <= 0):
                raise ValueError(f'wav_band of instrument {ins} must not contain duplicate wavelengths.')
            if np.sum( 0.5 * ( rf[1:] + rf[:-1] ) * np.diff(wb) ) <= 0:
                raise ValueError(f'Response function of instrument {ins} must have a positive integral.')
            self.wav_band[ins], self.res_func[ins] = wb, rf

        self.photometric = self._normalize_instrument_flags(self.photometric, spec_keys, 'photometric')
        self.detector_type = self._normalize_detector_type(self.detector_type, spec_keys)

        # stellar_weighting only applies to transmission instruments (occultations are always stellar-weighted).
        if self.stellar_weighting is True:
            self.stellar_weighting = [ins for ins in spec_keys if self.mode[ins] == 'transmission']
        self.stellar_weighting = self._normalize_instrument_flags(self.stellar_weighting, spec_keys, 'stellar_weighting')
        for ins, flag in self.stellar_weighting.items():
            if flag and self.mode[ins] != 'transmission':
                raise ValueError(f'stellar_weighting only applies to transmission instruments; {ins} is in {self.mode[ins]} mode '
                                 '(occultation spectra are always integrated as band-integrated planet flux / stellar flux).')
        if any(self.stellar_weighting.values()) and self.star_effective_temperature is None:
            raise ValueError('stellar_weighting requires star_effective_temperature.')

        for ins in spec_keys:
            nwav = len(self.wavelength[ins])
            if self.photometric[ins]:
                if ins not in self.wav_band:
                    raise ValueError(f'Instrument {ins} is photometric: its response function (wav_band, res_func) must be provided.')
                if nwav != 1:
                    raise ValueError(f'Photometric instrument {ins} must have exactly one data point (one data point per filter); '
                                     f'got {nwav}. Give each filter its own instrument name.')
            else:
                if nwav < 2:
                    raise ValueError(f'Instrument {ins} has a single data point; if it is photometric, add it to photometric '
                                     'and provide its response function.')
                if ins in self.wav_band or self.stellar_weighting[ins]:
                    # Bin edges are computed from the midpoints, so the wavelengths must be monotonic.
                    lower, upper = bin_edges_from_centres(self.wavelength[ins])
                    if ins in self.wav_band:
                        # Every bin must overlap a non-zero part of the response function.
                        wb, rf = self.wav_band[ins], self.res_func[ins]
                        for a, b in zip(lower, upper):
                            inside = rf[(wb > a) & (wb < b)]
                            edge_vals = np.interp([a, b], wb, rf, left=0., right=0.)
                            if np.max(np.concatenate([inside, edge_vals])) <= 0:
                                raise ValueError(f'Data bin [{a:.6f}, {b:.6f}] micron of instrument {ins} lies where its '
                                                 'response function is zero.')

    def _instrument_flag(self, name, ins):
        # Per-instrument boolean option (photometric, stellar_weighting); False when not normalised (e.g., forward runs).
        value = getattr(self, name, None)
        return bool(value.get(ins, False)) if isinstance(value, dict) else False

    def band_integrated(self, ins):
        # True if the forward model of this instrument is integrated with our own band integration (instead of pRT rebinning).
        # BeAR models are always integrated over the data bins (as in BeAR), with a top-hat without response function.
        if self.code in BEAR_CODES and isinstance(self.mode, dict) and self.mode.get(ins, None) in RETRIEVAL_MODES:
            return True
        has_response = isinstance(self.wav_band, dict) and ( ins in self.wav_band )
        return has_response or self._instrument_flag('photometric', ins) or self._instrument_flag('stellar_weighting', ins)

    def get_stellar_spectrum(self):
        # PHOENIX stellar spectrum (wavelength [micron], F_lambda [erg/s/cm^2/cm]) at star_effective_temperature.
        # It is computed only once and cached (the PHOENIX table is read/downloaded only at the first call). With
        # code='bear', the spectrum comes from the stellar grid of bear_settings.
        if getattr(self, '_stellar_spectrum', None) is None and self.code in BEAR_CODES:
            spectra = self.bear_stellar_spectra()
            lo, hi = spectra.teff_range
            if not lo <= self.star_effective_temperature <= hi:
                raise ValueError(f'star_effective_temperature = {self.star_effective_temperature} K is outside the '
                                 f'stellar grid range [{lo:.0f}, {hi:.0f}] K.')
            wavelength, flux = spectra.flux(self.star_effective_temperature)
            ## W m^-2 micron^-1 -> erg s^-1 cm^-2 cm^-1
            self._stellar_spectrum = ( np.asarray(wavelength, dtype=float), np.asarray(flux, dtype=float) * 1e7 )
        if getattr(self, '_stellar_spectrum', None) is None:
            from petitRADTRANS.stellar_spectra.phoenix import phoenix_star_table
            star_data, _ = phoenix_star_table.compute_spectrum(self.star_effective_temperature)
            wav_cm, f_nu = star_data[:, 0], star_data[:, 1]
            f_lambda = f_nu * con.c.cgs.value / wav_cm**2
            order = np.argsort(wav_cm)
            self._stellar_spectrum = ( ( wav_cm[order] * u.cm ).to(u.micron).value, f_lambda[order] )
        return self._stellar_spectrum

    def _validate_regressors(self):
        # Validate the optional LM_regressors / GP_regressors / NLM inputs. Each may be provided
        # for only a subset of the instruments. Uses the wavelength keys (not self.instruments,
        # which is still empty when _validate_inputs runs on a new run).
        spec_keys = set(self.wavelength.keys())

        def _check_keys(name, mapping):
            if not isinstance(mapping, dict):
                raise TypeError(f'{name} must be a dict with instrument names as keys.')
            unknown = set(mapping.keys()) - spec_keys
            if unknown:
                raise ValueError(f'{name} has unknown instrument keys: {", ".join(sorted(unknown))}.')

        if self.LM_regressors:
            _check_keys('LM_regressors', self.LM_regressors)
            for ins, arr in self.LM_regressors.items():
                a = np.asarray(arr, dtype=float)
                if a.ndim != 2:
                    raise ValueError(f'LM_regressors for instrument {ins} must be 2D (len(wavelength), N).')
                if a.shape[0] != len(self.wavelength[ins]):
                    raise ValueError(f'LM_regressors for instrument {ins} must have {len(self.wavelength[ins])} rows (one per wavelength).')
                n = a.shape[1]
                if n < 1:
                    raise ValueError(f'LM_regressors for instrument {ins} must have at least one column.')
                # Require a theta prior per regressor column: theta0_<ins> ... theta{N-1}_<ins>.
                missing = [f'theta{k}_{ins}' for k in range(n) if f'theta{k}_{ins}' not in self.priors]
                if missing:
                    raise ValueError(f'Missing priors for LM_regressors of instrument {ins}: {", ".join(missing)}.')

        if self.GP_regressors:
            _check_keys('GP_regressors', self.GP_regressors)
            for ins, arr in self.GP_regressors.items():
                a = np.asarray(arr, dtype=float)
                if a.ndim != 1:
                    raise ValueError(f'GP_regressors for instrument {ins} must be 1D.')
                if len(a) != len(self.wavelength[ins]):
                    raise ValueError(f'GP_regressors for instrument {ins} must have the same length as its wavelength array.')

        if self.NLM:
            _check_keys('NLM', self.NLM)
            for ins, entry in self.NLM.items():
                if not isinstance(entry, dict) or set(entry.keys()) != {'regressors', 'function'}:
                    raise ValueError(f"NLM for instrument {ins} must be a dict with keys 'regressors' and 'function'.")
                a = np.asarray(entry['regressors'], dtype=float)
                if a.ndim != 1:
                    raise ValueError(f'NLM regressors for instrument {ins} must be 1D.')
                if len(a) != len(self.wavelength[ins]):
                    raise ValueError(f'NLM regressors for instrument {ins} must have the same length as its wavelength array.')
                if not callable(entry['function']):
                    raise TypeError(f'NLM function for instrument {ins} must be callable.')

    def _write_multicolumn_txt(self, filename, rows, header):
        # Write ASCII tables with a single commented header line.
        with open(filename, 'w') as f:
            f.write(header + '\n')
            for row in rows:
                f.write(row + '\n')

    def _read_multicolumn_txt(self, filename, expected_cols):
        # Read whitespace-delimited tables, skipping blank lines and comments.
        rows = []
        with open(filename, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                cols = line.split()
                if len(cols) != expected_cols:
                    raise ValueError(
                        f'File {filename} has malformed line with {len(cols)} columns; expected {expected_cols}.'
                    )
                rows.append(cols)
        return rows

    def _import_function_pickler(self):
        # NLM stores an arbitrary Python function per instrument; plain pickle only stores a
        # module+qualname reference, so we use cloudpickle/dill (which serialize by value) to
        # survive re-runs where the function was defined in a script. Imported lazily, like the
        # other optional dependencies (petitRADTRANS, ultranest).
        try:
            import cloudpickle as pickler
        except ImportError:
            try:
                import dill as pickler
            except ImportError:
                raise ImportError(
                    'Saving/restoring NLM requires cloudpickle or dill (pip install cloudpickle).'
                )
        return pickler

    def _read_regressor_rows(self, filename):
        # Read a wavelength/instrument/regressors table where the number of regressor columns
        # may differ between instruments (used by lm.txt). Returns a list of
        # (wavelength, instrument, [regressor floats]) tuples, skipping blank/comment lines.
        rows = []
        with open(filename, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                cols = line.split()
                if len(cols) < 3:
                    raise ValueError(
                        f'File {filename} has malformed line with {len(cols)} columns; expected at least 3.'
                    )
                rows.append((float(cols[0]), cols[1], [float(c) for c in cols[2:]]))
        return rows

    def save(self):
        # Save priors for every run; normal runs also save spectra and responses.
        if self.pout is None:
            raise ValueError('pout must be provided to save data.')
        if not os.path.exists(self.pout):
            os.makedirs(self.pout)

        priors_path = os.path.join(self.pout, self._priors_file)
        param_width = max(len('parameter'), max((len(p) for p in self.priors.keys()), default=0))
        dist_width = max(len('distribution'), max((len(v['distribution']) for v in self.priors.values()), default=0))

        with open(priors_path, 'w') as f:
            f.write(f'# {"parameter":<{param_width}} {"distribution":<{dist_width}} hyperparameters\n')
            for param, value in self.priors.items():
                distribution = value['distribution']
                hyperparameters = value['hyperparameters']
                f.write(f'{param:<{param_width}} {distribution:<{dist_width}} {repr(to_builtin(hyperparameters))}\n')

        # Save model settings (one "key value" line per setting) so that pin reruns do not need them again.
        setup_path = os.path.join(self.pout, self._setup_file)
        key_width = max(len(key) for key in self._setup_defaults.keys())
        with open(setup_path, 'w') as f:
            f.write(f'# {"setting":<{key_width}} value\n')
            for key in self._setup_defaults.keys():
                f.write(f'{key:<{key_width}} {repr(to_builtin(getattr(self, key)))}\n')

        if 'FORWARD' in self.mode.keys():
            return

        ## High-resolution data, with their masks and filters
        for ins in self.highres_instruments:
            self.highres[ins].save(self._highres_file(self.pout, ins))

        spectrum_path = os.path.join(self.pout, self._spectrum_file)
        response_path = os.path.join(self.pout, self._response_file)

        spectrum_rows = []
        for ins in self.wavelength:
            wav = np.asarray(self.wavelength[ins], dtype=float)
            dep = np.asarray(self.depth[ins], dtype=float)
            dep_err = np.asarray(self.depth_err[ins], dtype=float)
            mode = self.mode[ins]
            resolution = self.resolution[ins]
            # Keep the instrument label in the last column and the per-instrument mode in the fifth.
            for i in range(len(wav)):
                spectrum_rows.append(f'{wav[i]:.16e} {dep[i]:.16e} {dep_err[i]:.16e} {ins} {mode} {resolution}')

        self._write_multicolumn_txt(
            spectrum_path,
            spectrum_rows,
            '# wavelength_micron depth_ppm depth_err_ppm instrument mode resolution',
        )

        # Response functions are optional, so the response file is only written when they are provided.
        if len(self.wav_band) > 0:
            response_rows = []
            for ins in self.wav_band:
                wb = np.asarray(self.wav_band[ins], dtype=float)
                rf = np.asarray(self.res_func[ins], dtype=float)
                # Response files keep the instrument label in the last column.
                for i in range(len(wb)):
                    response_rows.append(f'{wb[i]:.16e} {rf[i]:.16e} {ins}')

            self._write_multicolumn_txt(
                response_path,
                response_rows,
                '# wav_band_micron response_function instrument',
            )
        elif os.path.exists(response_path):
            # Do not leave a stale response file from an earlier run in the same directory.
            os.remove(response_path)

        self._save_regressors()

    @staticmethod
    def _highres_file(folder, ins):
        return os.path.join(folder, f'highres_{ins}.npz')

    def _save_regressors(self):
        # Persist the optional LM_regressors / GP_regressors / NLM inputs (normal runs only;
        # save() returns before this for FORWARD runs). Each may cover only a subset of
        # instruments, so only the provided instruments are written.
        if self.LM_regressors:
            lm_rows = []
            for ins in self.LM_regressors:
                wav = np.asarray(self.wavelength[ins], dtype=float)
                reg = np.asarray(self.LM_regressors[ins], dtype=float)
                for i in range(len(wav)):
                    values = ' '.join(f'{v:.16e}' for v in reg[i])
                    lm_rows.append(f'{wav[i]:.16e} {ins} {values}')
            self._write_multicolumn_txt(
                os.path.join(self.pout, self._lm_file),
                lm_rows,
                '# wavelength_micron instrument theta_regressors(N_columns_vary_per_instrument)',
            )

        if self.GP_regressors:
            gp_rows = []
            for ins in self.GP_regressors:
                wav = np.asarray(self.wavelength[ins], dtype=float)
                reg = np.asarray(self.GP_regressors[ins], dtype=float)
                for i in range(len(wav)):
                    gp_rows.append(f'{wav[i]:.16e} {ins} {reg[i]:.16e}')
            self._write_multicolumn_txt(
                os.path.join(self.pout, self._gp_file),
                gp_rows,
                '# wavelength_micron instrument gp_regressor',
            )

        if self.NLM:
            nlm_rows = []
            functions = {}
            for ins in self.NLM:
                wav = np.asarray(self.wavelength[ins], dtype=float)
                reg = np.asarray(self.NLM[ins]['regressors'], dtype=float)
                for i in range(len(wav)):
                    nlm_rows.append(f'{wav[i]:.16e} {ins} {reg[i]:.16e}')
                functions[ins] = self.NLM[ins]['function']
            self._write_multicolumn_txt(
                os.path.join(self.pout, self._nlm_file),
                nlm_rows,
                '# wavelength_micron instrument nlm_regressor',
            )
            pickler = self._import_function_pickler()
            with open(os.path.join(self.pout, self._nlm_func_file), 'wb') as f:
                pickler.dump(functions, f)

    def read(self, passed_setup=None):
        # Restore saved priors and model settings for every run; spectrum and response files are optional in forward mode.
        if self.pin is None:
            raise ValueError('pin must be provided to read saved data.')
        if not os.path.isdir(self.pin):
            raise ValueError(f'pin directory does not exist: {self.pin}')

        priors_path = os.path.join(self.pin, self._priors_file)
        if not os.path.exists(priors_path):
            raise FileNotFoundError(f'Missing saved priors file: {priors_path}')

        priors = {}
        with open(priors_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split(None, 2)
                if len(parts) != 3:
                    raise ValueError(f'Invalid priors line: {line}')
                param, distribution, hyperparameters_text = parts
                try:
                    hyperparameters = ast.literal_eval(hyperparameters_text)
                except (ValueError, SyntaxError) as exc:
                    raise ValueError(f'Could not parse hyperparameters for {param}: {hyperparameters_text}') from exc
                priors[param] = {'distribution': distribution, 'hyperparameters': hyperparameters}
        self.priors = priors

        # Restore model settings; older runs without setup.txt keep the settings passed to load.
        setup_path = os.path.join(self.pin, self._setup_file)
        if os.path.exists(setup_path):
            if passed_setup is not None:
                passed = [key for key, value in passed_setup.items() if value is not None]
                if len(passed) > 0:
                    raise ValueError(f'When pin is provided, do not pass {", ".join(passed)}; they will be restored from {setup_path}.')
            ## Runs saved before share_spectra existed had one spectrum per instrument.
            self.share_spectra = False
            with open(setup_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    parts = line.split(None, 1)
                    if len(parts) != 2 or parts[0] not in self._setup_defaults:
                        raise ValueError(f'Invalid setup line: {line}')
                    key, value_text = parts
                    try:
                        setattr(self, key, ast.literal_eval(value_text))
                    except (ValueError, SyntaxError) as exc:
                        raise ValueError(f'Could not parse setting {key}: {value_text}') from exc

        ## High-resolution data of a fit (highres_resolution has their names)
        self.highres = { ins: highres.HighResData.load(self._highres_file(self.pin, ins)) for ins in self.highres_resolution }

        spectrum_path = os.path.join(self.pin, self._spectrum_file)
        response_path = os.path.join(self.pin, self._response_file)

        if not os.path.exists(spectrum_path):
            # Forward runs only need priors, so no spectra or response files are required.
            self.wavelength = {}
            self.depth = {}
            self.depth_err = {}
            self.wav_band = {}
            self.res_func = {}
            self.mode = 'forward'
            self.instruments = []
            return

        spec_rows = self._read_multicolumn_txt(spectrum_path, expected_cols=6)
        wavelength, depth, depth_err, mode, resolution = {}, {}, {}, {}, {}
        for row in spec_rows:
            w, d, e, ins, ins_mode, ins_resolution = row
            if ins not in wavelength:
                wavelength[ins], depth[ins], depth_err[ins] = [], [], []
                mode[ins] = ins_mode
                resolution[ins] = ins_resolution
            elif mode[ins] != ins_mode:
                raise ValueError(f'Inconsistent mode values found for instrument {ins}.')
            elif resolution[ins] != ins_resolution:
                raise ValueError(f'Inconsistent resolution values found for instrument {ins}.')
            wavelength[ins].append(float(w))
            depth[ins].append(float(d))
            depth_err[ins].append(float(e))

        self.wavelength = {k: np.asarray(v, dtype=float) for k, v in wavelength.items()}
        self.depth = {k: np.asarray(v, dtype=float) for k, v in depth.items()}
        self.depth_err = {k: np.asarray(v, dtype=float) for k, v in depth_err.items()}
        self.mode = mode
        self.resolution = {k: self._parse_resolution_value(v) for k, v in resolution.items()}
        self.instruments = sorted(self.wavelength.keys())

        # The response file is optional (response functions are optional).
        resp_rows = self._read_multicolumn_txt(response_path, expected_cols=3) if os.path.exists(response_path) else []
        wav_band, res_func = {}, {}
        for row in resp_rows:
            wb, rf, ins = row
            if ins not in wav_band:
                wav_band[ins], res_func[ins] = [], []
            wav_band[ins].append(float(wb))
            res_func[ins].append(float(rf))

        self.wav_band = {k: np.asarray(v, dtype=float) for k, v in wav_band.items()}
        self.res_func = {k: np.asarray(v, dtype=float) for k, v in res_func.items()}

        self._read_regressors()

        self._validate_inputs()

    def _read_regressors(self):
        # Restore the optional LM_regressors / GP_regressors / NLM inputs from pin. Each file is
        # optional (older runs, or runs without regressors); the attribute stays None when absent.
        lm_path = os.path.join(self.pin, self._lm_file)
        if os.path.exists(lm_path):
            lm_rows = self._read_regressor_rows(lm_path)
            lm = {}
            for wav, ins, values in lm_rows:
                if ins not in lm:
                    lm[ins] = []
                elif len(values) != len(lm[ins][0]):
                    raise ValueError(f'Inconsistent number of LM regressor columns for instrument {ins} in {lm_path}.')
                lm[ins].append(values)
            self.LM_regressors = {k: np.asarray(v, dtype=float) for k, v in lm.items()}

        gp_path = os.path.join(self.pin, self._gp_file)
        if os.path.exists(gp_path):
            gp_rows = self._read_multicolumn_txt(gp_path, expected_cols=3)
            gp = {}
            for wav, ins, value in gp_rows:
                gp.setdefault(ins, []).append(float(value))
            self.GP_regressors = {k: np.asarray(v, dtype=float) for k, v in gp.items()}

        nlm_path = os.path.join(self.pin, self._nlm_file)
        if os.path.exists(nlm_path):
            func_path = os.path.join(self.pin, self._nlm_func_file)
            if not os.path.exists(func_path):
                raise FileNotFoundError(f'Missing saved NLM functions file: {func_path}')
            pickler = self._import_function_pickler()
            with open(func_path, 'rb') as f:
                functions = pickler.load(f)
            nlm_rows = self._read_multicolumn_txt(nlm_path, expected_cols=3)
            regressors = {}
            for wav, ins, value in nlm_rows:
                regressors.setdefault(ins, []).append(float(value))
            nlm = {}
            for ins, reg in regressors.items():
                if ins not in functions:
                    raise ValueError(f'Missing saved NLM function for instrument {ins} in {func_path}.')
                nlm[ins] = {'regressors': np.asarray(reg, dtype=float), 'function': functions[ins]}
            self.NLM = nlm

    def _parse_resolution_value(self, value):
        # Try to restore integer resolutions, otherwise keep the original string label.
        if value is None or value == 'None':
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return value

    def datadict_preparation(self):
        ## This function prepare a data dictionary which will save the fitting type for each instrument.
        instruments = self.instruments + self.highres_instruments
        ## This function will also save the list of line and cloud species which will be used in the modelling.
        self.data_dict = {}

        for i in range( len(instruments)):
            self.data_dict[ instruments[i] ] = {}
            
            ### Listing different names of the fitting and set them False by default.
            ### We will set them True depending on the priors.
            #### Flags for transmission of emission fitting with petitRADTRANS (determined by data.code and data.mode)
            self.data_dict[ instruments[i] ]['petitTrans'] = False
            self.data_dict[ instruments[i] ]['petitEmiss'] = False

            ## Temperature profile (function to create temperature profile)
            self.data_dict[ instruments[i] ]['temperature_profile'] = None
            self.data_dict[ instruments[i] ]['temperature_profile_func'] = None

            ### Array to save the line species which will be used in the modelling.
            self.data_dict[ instruments[i] ]['line_species'] = []
            ### Line species whose abundances are given in log10 (i.e., line-log<species> priors).
            self.data_dict[ instruments[i] ]['log_line_species'] = []
            ### Line species with line-* priors (with equilibrium chemistry, these are the free species of hybrid chemistry).
            self.data_dict[ instruments[i] ]['free_line_species'] = []

            ### Array to save the filling species which will be used in the modelling.
            self.data_dict[ instruments[i] ]['filling_species'] = []
            self.data_dict[ instruments[i] ]['filling_species_weights'] = {}
            self.data_dict[ instruments[i] ]['filling_line_species'] = []      ## For filling species that will also contribute to the lines.

            ### Array to save the cloud species/model which will be used in the modelling.
            self.data_dict[ instruments[i] ]['cloud_species'] = []
            self.data_dict[ instruments[i] ]['logcloud'] = False
            self.data_dict[ instruments[i] ]['gray_cloud'] = False
            ### Finite gray deck (see clouds.py): tauc prior (cloud_tau), and the bottom from a cbp or cth prior
            ### (cloud_bottom: 'cbp', 'cth', or None for one scale height).
            self.data_dict[ instruments[i] ]['cloud_tau'] = False
            self.data_dict[ instruments[i] ]['cloud_bottom'] = None
            self.data_dict[ instruments[i] ]['haze'] = False

            ### Stellar contamination (transit light source effect) by unocculted spots and/or faculae
            ### (set by _init_stellar_contamination from the fspot/Tspot/ffac/Tfac/Tphot priors).
            self.data_dict[ instruments[i] ]['stellar_contamination'] = False
            self.data_dict[ instruments[i] ]['spots'] = False
            self.data_dict[ instruments[i] ]['faculae'] = False

            ### Array to save the rayleigh scattering species which will be used in the modelling.
            ### No longer needed: rayleigh scattering species will be provided directly in chatak.load, and we don't need to set priors for them.
            ### So, I am commenting out the rayleigh_species section.
            #self.data_dict[ instruments[i] ]['rayleigh_species'] = []

            ### Setting up a boolean flag if the instrument has linear, GP, or non-linear regressors.
            self.data_dict[ instruments[i] ]['has_LM'] = False
            self.data_dict[ instruments[i] ]['has_GP'] = False
            self.data_dict[ instruments[i] ]['has_NLM'] = False

            ### If there is GP, then we also initialise the GP object for this instrument.
            self.data_dict[ instruments[i] ]['noise_model'] = None#GaussianProcesses(self, instrument=instruments[i], matern_eps=self.matern_eps)

            ### Band integration over the instrument response function (see load.__init__)
            self.data_dict[ instruments[i] ]['band_integrate'] = self.band_integrated(instruments[i])
            self.data_dict[ instruments[i] ]['photometric'] = self._instrument_flag('photometric', instruments[i])
            self.data_dict[ instruments[i] ]['stellar_weighting'] = self._instrument_flag('stellar_weighting', instruments[i])
            self.data_dict[ instruments[i] ]['detector_type'] = self.detector_type.get(instruments[i], 'photon') if isinstance(self.detector_type, dict) else 'photon'

        ## Checking if any of the instruments have linear, GP, or non-linear regressors and updating the flags accordingly.
        for i in range( len(instruments) ):
            if self.LM_regressors is not None:
                if self.LM_regressors.get(instruments[i], None) is not None:
                    self.data_dict[ instruments[i] ]['has_LM'] = True

            if self.GP_regressors is not None:
                if self.GP_regressors.get(instruments[i], None) is not None:
                    self.data_dict[ instruments[i] ]['has_GP'] = True
                    self.data_dict[ instruments[i] ]['noise_model'] = GaussianProcesses(self, instrument=instruments[i], matern_eps=self.matern_eps)
                    if not self.data_dict[ instruments[i] ]['noise_model'].isInit:
                        # Blame the user, although perhaps we could simply solve this as for the global modelling?:
                        raise Exception(
                            'INPUT ERROR: GP regressors for instrument ' +
                            instruments[i] +
                            ' use celerite2, and are not in ascending or descending order. Please, give the input in those orders --- it will not work othersie.'
                        )
            
            if self.NLM is not None:
                if self.NLM.get(instruments[i], None) is not None:
                    self.data_dict[ instruments[i] ]['has_NLM'] = True

        # Let's see if the user wants to fit either for the planetary mass or the surface gravity.
        self.data_dict['mass_fit'] = False
        for pri in self.priors.keys():
            if pri.lower() == 'mp':
                self.data_dict['mass_fit'] = True
                if self.verbose:
                    print("Planet mass will be a free parameter in the fitting.")

        # Going through the instruments and checking the priors to set the fitting type, line and cloud species.
        for i in range( len(instruments) ):

            if self.code in BEAR_CODES:
                ## BeAR: constant resolving power of the model (opacity sampling), and BeAR species names (no suffix).
                value = self.resolution[instruments[i]]
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
                    raise ValueError(f"With code='{self.code}', resolution must be a positive integer (the constant resolving "
                                     f"power of the BeAR model), not {value!r} for instrument {instruments[i]}.")
                resolution = ''
                self.data_dict[ instruments[i] ]['opacity_mode'] = None

            elif type( self.resolution[instruments[i]] ) == int:
                
                resolution = '.R' + str( self.resolution[instruments[i]] )
                self.data_dict[ instruments[i] ]['opacity_mode'] = 'c-k'
            
            else:
                resolution = ''

                if self.resolution[instruments[i]] == 'c-k':
                    self.data_dict[ instruments[i] ]['opacity_mode'] = 'c-k'
                
                elif self.resolution[instruments[i]] == 'lbl':
                    self.data_dict[ instruments[i] ]['opacity_mode'] = 'lbl'

            ### For filling species
            for fs in self.filling_species.keys():
                if ( instruments[i] in fs.split('_') ) or ( len(fs.split('_')) == 1 ):
                    self.data_dict[ instruments[i] ]['filling_species'].append(fs + resolution)
                    self.data_dict[ instruments[i] ]['filling_species_weights'][fs + resolution] = self.filling_species[fs]

            ## Setting flags for transmission and emission fitting (petitTrans/petitEmiss: transmission/occultation
            ## spectra, for both codes)
            if self.code in SUPPORTED_CODES:
                if self.mode[instruments[i]] == 'transmission' or self.mode[instruments[i]] == 'forward-transmission':
                    self.data_dict[ instruments[i] ]['petitTrans'] = True
                    if self.verbose:
                        print(f"Setting petitRADTRANS transmission fitting for instrument {instruments[i]}.")
                elif self.mode[instruments[i]] in OCCULTATION_MODES:
                    ## Secondary eclipse (occultation) spectra are pRT emission spectra.
                    self.data_dict[ instruments[i] ]['petitEmiss'] = True
                    if self.verbose:
                        print(f"Setting petitRADTRANS emission (occultation) fitting for instrument {instruments[i]}.")
            
            for pri in self.priors.keys():
                
                if pri[0:7].lower() == 'isotemp':
                    if ( instruments[i] in pri.split('_') ) or ( len(pri.split('_')) == 1 ):
                        if self.code in SUPPORTED_CODES:
                            self.data_dict[ instruments[i] ]['temperature_profile'] = 'isothermal'
                            self.data_dict[ instruments[i] ]['temperature_profile_func'] = TP_isothermal
                            if self.verbose:
                                print(f"Setting petitRADTRANS isothermal temperature profile for instrument {instruments[i]}.")
                        else:
                            raise NotImplementedError(f"Isothermal temperature profile is currently only implemented for petitRADTRANS. Unsupported code: {self.code}")

                if pri[0:4].lower() == 'tatm' or pri[0:5].lower() == 'tsurf':
                    if ( instruments[i] in pri.split('_') ) or ( len(pri.split('_')) == 1 ):
                        if self.code in SUPPORTED_CODES:
                            self.data_dict[ instruments[i] ]['temperature_profile'] = 'isosurf'
                            self.data_dict[ instruments[i] ]['temperature_profile_func'] = TP_isothermal_surface
                            if self.verbose and pri[0:4].lower() == 'tatm':
                                print(f"Setting petitRADTRANS isothermal temperature profile with a surface for instrument {instruments[i]}.")
                        else:
                            raise NotImplementedError(f"Isothermal temperature profile with a surface is currently only implemented for petitRADTRANS. Unsupported code: {self.code}")

                if pri[0:4].lower() == 'tint':
                    if ( instruments[i] in pri.split('_') ) or ( len(pri.split('_')) == 1 ):
                        if self.code in SUPPORTED_CODES:
                            self.data_dict[ instruments[i] ]['temperature_profile'] = 'guillot'
                            self.data_dict[ instruments[i] ]['temperature_profile_func'] = TP_guillot
                            if self.verbose:
                                print(f"Setting petitRADTRANS Guillot temperature profile for instrument {instruments[i]}.")
                        else:
                            raise NotImplementedError(f"Guillot temperature profile is currently only implemented for petitRADTRANS. Unsupported code: {self.code}")

                if pri[0:7].lower() == 'log10p1':
                    if ( instruments[i] in pri.split('_') ) or ( len(pri.split('_')) == 1 ):
                        if self.code in SUPPORTED_CODES:
                            self.data_dict[ instruments[i] ]['temperature_profile'] = 'madhu'
                            self.data_dict[ instruments[i] ]['temperature_profile_func'] = TP_madhu_seager09
                            if self.verbose:
                                print(f"Setting petitRADTRANS Madhusudhan & Seager (2009) temperature profile for instrument {instruments[i]}.")
                        else:
                            raise NotImplementedError(f"Madhusudhan & Seager (2009) temperature profile is currently only implemented for petitRADTRANS. Unsupported code: {self.code}")

                if pri[0:5].lower() == 'alpha':
                    if ( instruments[i] in pri.split('_') ) or ( len(pri.split('_')) == 1 ):
                        if self.code in SUPPORTED_CODES:
                            self.data_dict[ instruments[i] ]['temperature_profile'] = 'powerlaw'
                            self.data_dict[ instruments[i] ]['temperature_profile_func'] = TP_power_law
                            if self.verbose:
                                print(f"Setting petitRADTRANS power-law temperature profile for instrument {instruments[i]}.")
                        else:
                            raise NotImplementedError(f"Power-law temperature profile is currently only implemented for petitRADTRANS. Unsupported code: {self.code}")

                if pri[0:5].lower() == 'tgrad':
                    if ( instruments[i] in pri.split('_') ) or ( len(pri.split('_')) == 1 ):
                        if self.code in SUPPORTED_CODES:
                            self.data_dict[ instruments[i] ]['temperature_profile'] = 'tgrad'
                            self.data_dict[ instruments[i] ]['temperature_profile_func'] = TP_gradient
                            if self.verbose:
                                print(f"Setting petitRADTRANS temperature gradient profile for instrument {instruments[i]}.")
                        else:
                            raise NotImplementedError(f"Temperature gradient profile is currently only implemented for petitRADTRANS. Unsupported code: {self.code}")

                if pri[0:3].lower() == 'tcs':
                    if ( instruments[i] in pri.split('_') ) or ( len(pri.split('_')) == 1 ):
                        if self.code in SUPPORTED_CODES:
                            self.data_dict[ instruments[i] ]['temperature_profile'] = 'tcs'
                            self.data_dict[ instruments[i] ]['temperature_profile_func'] = TP_cubic_spline
                            if self.verbose:
                                print(f"Setting petitRADTRANS cubic spline temperature profile for instrument {instruments[i]}.")
                        else:
                            raise NotImplementedError(f"Cubic spline temperature profile is currently only implemented for petitRADTRANS. Unsupported code: {self.code}")

                if pri[0:3].lower() == 'tls':
                    if ( instruments[i] in pri.split('_') ) or ( len(pri.split('_')) == 1 ):
                        if self.code in SUPPORTED_CODES:
                            self.data_dict[ instruments[i] ]['temperature_profile'] = 'tls'
                            self.data_dict[ instruments[i] ]['temperature_profile_func'] = TP_linear_interpolation
                            if self.verbose:
                                print(f"Setting petitRADTRANS linear interpolation temperature profile for instrument {instruments[i]}.")
                        else:
                            raise NotImplementedError(f"Linear interpolation temperature profile is currently only implemented for petitRADTRANS. Unsupported code: {self.code}")

                        
                if pri[0:5].lower() == 'line-':
                    ## This means that the prior is for a line species.
                    if ( instruments[i] in pri.split('_') ) or ( len(pri.split('_')) == 1 ):
                        if pri.split('-')[1][0:3] == 'log':
                            self.data_dict[ instruments[i] ]['line_species'].append( pri.split('-')[1][3:] + resolution )
                            self.data_dict[ instruments[i] ]['log_line_species'].append( pri.split('-')[1][3:] + resolution )
                            self.data_dict[ instruments[i] ]['free_line_species'].append( pri.split('-')[1][3:] + resolution )
                            if self.verbose:
                                print(f"Adding line species {pri.split('-')[1][3:]} to instrument {instruments[i]} with log-abundance.")
                        else:
                            self.data_dict[ instruments[i] ]['line_species'].append( pri.split('-')[1] + resolution )
                            self.data_dict[ instruments[i] ]['free_line_species'].append( pri.split('-')[1] + resolution )
                            if self.verbose:
                                print(f"Adding line species {pri.split('-')[1]} to instrument {instruments[i]}.")

                if pri[0:5].lower() == 'cloud':
                    ## This means that the prior is for a cloud species.
                    if ( instruments[i] in pri.split('_') ) or ( len(pri.split('_')) == 1 ):
                        if pri.split('-')[1][0:3] == 'log':
                            self.data_dict[ instruments[i] ]['cloud_species'].append( pri.split('-')[1][3:] )
                            self.data_dict[ instruments[i] ]['logcloud'] = True
                            if self.verbose:
                                print(f"Adding cloud species {pri.split('-')[1][3:]} to instrument {instruments[i]} with log-abundance.")
                        else:
                            self.data_dict[ instruments[i] ]['cloud_species'].append( pri.split('-')[1] )
                            if self.verbose:
                                print(f"Adding cloud species {pri.split('-')[1]} to instrument {instruments[i]}.")

                if pri[0:3].lower() == 'ctp':
                    ## This means that the prior is for a cloud top pressure.
                    if ( instruments[i] in pri.split('_') ) or ( len(pri.split('_')) == 1 ):
                        self.data_dict[ instruments[i] ]['gray_cloud'] = True
                        if self.verbose:
                            print(f"Adding a gray cloud deck for instrument {instruments[i]}.")

                if pri.split('_')[0].lower() in ('tauc', 'cbp', 'cth'):
                    ## Finite gray deck: total vertical optical depth (tauc) and bottom (cbp: pressure; cth: thickness in
                    ## scale heights), see clouds.py.
                    if ( instruments[i] in pri.split('_') ) or ( len(pri.split('_')) == 1 ):
                        name = pri.split('_')[0].lower()
                        if name == 'tauc':
                            self.data_dict[ instruments[i] ]['cloud_tau'] = True
                        elif self.data_dict[ instruments[i] ]['cloud_bottom'] not in (None, name):
                            raise ValueError(f'Give the cloud bottom of instrument {instruments[i]} either as a '
                                             'pressure (cbp) or as a thickness in scale heights (cth), not both.')
                        else:
                            self.data_dict[ instruments[i] ]['cloud_bottom'] = name

                if pri[0:7].lower() == 'hazefac':
                    ## This means that the prior is for a haze factor (scaled Rayleight scattering).
                    if ( instruments[i] in pri.split('_') ) or ( len(pri.split('_')) == 1 ):
                        self.data_dict[ instruments[i] ]['haze'] = True
                        if self.verbose:
                            print(f"Adding a haze factor for instrument {instruments[i]}.")

                # Why did I comment this? Well, turns out that we don't need to provide priors for Rayleigh scattering species.
                # So, I am commenting out the section that handles Rayleigh scattering species.
                #if pri[0:8].lower() == 'rayleigh':
                #    ## This means that the prior is for a rayleigh scattering species.
                #    if ( instruments[i] in pri.split('_') ) or ( len(pri.split('_')) == 1 ):
                #        self.data_dict[ instruments[i] ]['rayleigh_species'].append( pri.split('-')[1] )
                #        if self.verbose:
                #            print(f"Adding Rayleigh scattering species {pri.split('-')[1]} to instrument {instruments[i]}.")


            ## With equilibrium chemistry, add the line species whose abundances come from the chemistry
            ## (species that also have a line-* prior are free species, and are already included).
            if self.chemistry != 'free':
                for species in self.line_species:
                    if species + resolution not in self.data_dict[ instruments[i] ]['line_species']:
                        self.data_dict[ instruments[i] ]['line_species'].append( species + resolution )
                        if self.verbose:
                            print(f"Adding line species {species} to instrument {instruments[i]} (equilibrium chemistry).")

            ## Add species to the line_species if self.filling_line is not empty.
            ## This means that there are some filling species that should also be treated as line species.
            if len(self.filling_line) > 0:
                for species in self.filling_line:
                    if ( instruments[i] in species.split('_') ) or ( len(species.split('_')) == 1 ):
                        self.data_dict[ instruments[i] ]['line_species'].append(species + resolution)
                        self.data_dict[ instruments[i] ]['filling_line_species'].append(species + resolution)

        # A finite gray deck needs ctp (its top) and tauc (its optical depth); cbp or cth (its bottom) are optional.
        for ins in instruments:
            dd = self.data_dict[ins]
            if dd['cloud_tau'] and not dd['gray_cloud']:
                raise ValueError(f'A tauc prior (finite gray cloud deck) needs a ctp prior (cloud top pressure) for '
                                 f'instrument {ins}.')
            if dd['cloud_bottom'] is not None and not dd['cloud_tau']:
                raise ValueError(f"A {dd['cloud_bottom']} prior (bottom of a finite gray cloud deck) needs a tauc prior "
                                 f"(the cloud's optical depth) for instrument {ins}; without tauc, ctp is an opaque deck.")

        # The isothermal profile with a surface needs both Tatm and Tsurf priors.
        for ins in instruments:
            if self.data_dict[ins]['temperature_profile'] == 'isosurf':
                for name in ('Tatm', 'Tsurf'):
                    if not any( pri.split('_')[0] == name and ( ins in pri.split('_') or len(pri.split('_')) == 1 )
                                for pri in self.priors.keys() ):
                        raise ValueError(f'The isothermal temperature profile with a surface needs both Tatm and Tsurf '
                                         f'priors, but no {name} prior applies to instrument {ins}.')

        self._init_stellar_contamination()

        # Warn (without breaking execution) if setups differ across instruments.
        if len(self.instruments) > 1:
            fit_values = [self.data_dict[ins]['temperature_profile'] for ins in self.instruments]
            if len(set(fit_values)) > 1:
                print('Warning: temperature profile is different across instruments.')

            line_sets = [tuple(sorted(set(self.data_dict[ins]['line_species']))) for ins in self.instruments]
            if len(set(line_sets)) > 1:
                print('Warning: line species are different across instruments.')

            cloud_sets = [tuple(sorted(set(self.data_dict[ins]['cloud_species']))) for ins in self.instruments]
            if len(set(cloud_sets)) > 1:
                print('Warning: cloud species are different across instruments.')

            filling_sets = [tuple(sorted(set(self.data_dict[ins]['filling_species']))) for ins in self.instruments]
            if len(set(filling_sets)) > 1:
                print('Warning: Filling species are different across instruments.')

    def _init_stellar_contamination(self):
        ## Stellar contamination (transit light source effect) from the fspot/Tspot (spots), ffac/Tfac (faculae), and
        ## Tphot (photosphere) priors: set the flags of each instrument and validate the priors.
        tls_priors = [pri for pri in self.priors.keys() if pri.split('_')[0] in tlse.STELLAR_CONTAMINATION_PRIORS]
        if len(tls_priors) == 0:
            return

        uses_star_temperature = False       # True if an instrument has no Tphot prior (uses star_effective_temperature)
        for ins in self.instruments:
            ## Priors (by name) that apply to this instrument: global priors or priors with ins in their suffix.
            applies = { name: [pri for pri in tls_priors if pri.split('_')[0] == name and
                               ( ins in pri.split('_') or len(pri.split('_')) == 1 )]
                        for name in tlse.STELLAR_CONTAMINATION_PRIORS }
            if not any(applies.values()):
                continue
            if self.mode[ins] in OCCULTATION_MODES:
                ## Global priors only apply to the transmission instruments.
                specific = [pri for names in applies.values() for pri in names if len(pri.split('_')) > 1]
                if len(specific) > 0:
                    raise ValueError(f'Stellar contamination priors ({", ".join(specific)}) only apply to transmission '
                                     f'spectra, but instrument {ins} is in {self.mode[ins]} mode.')
                continue

            heterogeneities = {}
            for label, (fraction, temperature) in (('spots', tlse.SPOT_PRIORS), ('faculae', tlse.FACULAE_PRIORS)):
                heterogeneities[label] = bool(applies[fraction]) or bool(applies[temperature])
                if heterogeneities[label] and not ( applies[fraction] and applies[temperature] ):
                    missing = fraction if not applies[fraction] else temperature
                    raise ValueError(f'Stellar contamination by {label} needs both {fraction} and {temperature} priors, '
                                     f'but no {missing} prior applies to instrument {ins}.')
            if not any(heterogeneities.values()):
                raise ValueError(f'The Tphot prior of instrument {ins} is only used with spots (fspot and Tspot priors) '
                                 f'or faculae (ffac and Tfac priors).')
            if not applies['Tphot'] and self.star_effective_temperature is None:
                raise ValueError(f'Stellar contamination of instrument {ins} needs the photosphere temperature: provide '
                                 f'star_effective_temperature or a Tphot prior.')

            self.data_dict[ins]['stellar_contamination'] = True
            self.data_dict[ins]['spots'] = heterogeneities['spots']
            self.data_dict[ins]['faculae'] = heterogeneities['faculae']
            uses_star_temperature = uses_star_temperature or not applies['Tphot']
            if self.verbose:
                print(f"Adding stellar contamination by {' and '.join(k for k, v in heterogeneities.items() if v)} "
                      f"for instrument {ins}.")

        if not any(self.data_dict[ins]['stellar_contamination'] for ins in self.instruments):
            raise ValueError(f'Stellar contamination priors ({", ".join(tls_priors)}) are given, but there are no '
                             'transmission instruments.')

        ## Covering fractions must stay in [0, 1]; the temperatures must be in the range of the PHOENIX table (pRT clamps
        ## them otherwise), (T_min, T_max], or of the stellar grid with code='bear', [T_min, T_max]. Priors without bounds
        ## (e.g., normal) are checked for each model instead.
        if self.code in BEAR_CODES:
            t_min, t_max = self.bear_stellar_spectra().teff_range
            label = f"the stellar grid [{t_min:.0f}, {t_max:.0f}] K"
            outside = lambda lo, hi: lo < t_min or hi > t_max
        else:
            t_min, t_max = tlse.phoenix_temperature_range()
            label = f"pRT's PHOENIX table ({t_min:.0f}, {t_max:.0f}] K"
            outside = lambda lo, hi: lo <= t_min or hi > t_max
        for pri in tls_priors:
            name = pri.split('_')[0]
            lo, hi = self._prior_support(self.priors[pri])
            if name in tlse.FRACTION_PRIORS and ( lo < 0 or hi > 1 ):
                raise ValueError(f'The {pri} prior allows [{lo}, {hi}], but covering fractions must be between 0 and 1 '
                                 '(use a bounded prior, e.g., uniform or truncatednormal).')
            if name in tlse.TEMPERATURE_PRIORS and np.isfinite(lo) and np.isfinite(hi) and outside(lo, hi):
                raise ValueError(f'The {pri} prior allows [{lo}, {hi}] K, outside the temperature range of {label}.')
        if uses_star_temperature and outside(self.star_effective_temperature, self.star_effective_temperature):
            raise ValueError(f'star_effective_temperature = {self.star_effective_temperature} K is outside the '
                             f'temperature range of {label}.')

    def _chemistry_species_names(self, ins):
        ## Species needed by the pRT model of instrument ins with equilibrium chemistry, as {formula: [pRT names]}:
        ## line species (under their opacity names), Rayleigh species, CIA components, H2, and He.
        if self.code == 'bear':
            return self._bear_chemistry_species_names(ins)
        names = {}
        def add(base, key):
            names.setdefault(base, [])
            if key not in names[base]:
                names[base].append(key)

        opacity_names = {}
        for ls in self.data_dict[ins]['line_species']:
            base = chem.species_basename(ls)
            if base in opacity_names:
                raise ValueError(f'Line species {opacity_names[base]} and {ls} of instrument {ins} are the same species '
                                 f'({base}); use only one of them.')
            opacity_names[base] = ls
            add(base, ls)
        for rs in self.rayleigh_species:
            add(chem.species_basename(rs), rs)
        for cia in self.cia:
            for comp in chem.cia_components(cia):
                add(comp, comp)
                if comp == 'H-':
                    add('H', 'H')
                    add('e-', 'e-')
        add('H2', 'H2')
        add('He', 'He')

        free = { chem.species_basename(ls) for ls in self.data_dict[ins]['free_line_species'] }
        missing = [base for base in names if base not in free and not self.chemistry_backend.available(base)]
        if missing:
            raise ValueError(f"Species {missing} (needed for instrument {ins}) are not in the '{self.chemistry}' "
                             "equilibrium chemistry network; remove them, or give them free abundances with line-* priors.")
        return names

    def _bear_chemistry_species_names(self, ins):
        ## As _chemistry_species_names, for BeAR (species are BeAR symbols: {symbol: [symbol]}).
        needed = set(self.data_dict[ins]['line_species']) | set(self.rayleigh_species) | {'H2', 'He'}
        for name in self.cia:
            entry = bu.BEAR_CIA.get(name) or bu.BEAR_CONTINUUM.get(name)
            if entry is None:
                raise ValueError(f"BeAR has no collision-induced absorption {name!r}; available: "
                                 f"{sorted(bu.BEAR_CIA) + sorted(bu.BEAR_CONTINUUM)}.")
            needed |= set(entry[2])
        free = set(self.data_dict[ins]['free_line_species'])
        missing = sorted(sp for sp in needed if sp not in free and not self.chemistry_backend.available(sp))
        if missing:
            raise ValueError(f"Species {missing} (needed for instrument {ins}) are not in the '{self.chemistry}' "
                             "equilibrium chemistry network; remove them, or give them free abundances with line-* priors.")
        return { sp: [sp] for sp in sorted(needed) }

    ## data_dict entries that define an instrument's model up to its spectrum on the model wavelength grid: instruments
    ## that share a spectrum (share_spectra) agree on all of them, on the resolution, and on their own priors.
    _SPECTRUM_SETTINGS = ('petitTrans', 'petitEmiss', 'temperature_profile', 'line_species', 'log_line_species',
                          'free_line_species', 'filling_species', 'filling_species_weights', 'filling_line_species',
                          'cloud_species', 'logcloud', 'gray_cloud', 'cloud_tau', 'cloud_bottom', 'haze',
                          'rayleigh_species', 'opacity_mode')

    def _atmosphere_priors(self, ins):
        ## Names of the instrument-specific priors (with an instrument suffix) of instrument ins, without those that only
        ## act on its own spectrum after the radiative transfer: offset, sigma_w, linear models (theta), GP, line scale
        ## ('crosscorr' likelihood), stellar contamination, and the Doppler shifts and broadening of high-resolution data.
        ## Any other instrument-specific prior (including non-linear model parameters, which cannot be told apart) prevents
        ## sharing the spectrum with instruments that do not have the same prior.
        names = []
        for pri in self.priors:
            vec = pri.split('_')
            if len(vec) == 1 or ins not in vec:
                continue
            first = vec[0]
            if first in ('offset', 'sigma', 'GP', crosscorr.LINE_SCALE) or first.lower().startswith('theta') or \
                    first in tlse.STELLAR_CONTAMINATION_PRIORS or \
                    ( ins in self.highres_instruments and first in highres_model.PARAMETERS ):
                continue
            names.append(pri)
        return tuple(sorted(names))

    def _spectrum_groups(self):
        ## Instruments sharing one forward-model spectrum: spectrum_group[ins] is the instrument whose model computes it
        ## (the first of the group), and spectrum_members[leader] lists the instruments of the group (see share_spectra).
        self.spectrum_group, self.spectrum_members = {}, {}
        resolution = self.resolution if isinstance(self.resolution, dict) else {}
        keyed = {}
        for ins in self.instruments + self.highres_instruments:
            if self.data_dict[ins]['temperature_profile'] is None:
                continue
            if not self.share_spectra and self.code != 'bear-native':
                key = ins
            else:
                ## (code='bear-native': high-resolution data can have their own resolution, see bear_native.py)
                first = self.instruments[0] if self.code == 'bear-native' and self.instruments and ins in self.highres_instruments else ins
                key = (tuple(repr(self.data_dict[ins].get(name, None)) for name in self._SPECTRUM_SETTINGS),
                       repr(resolution.get(first, self.resolution)), self._atmosphere_priors(ins))
            keyed.setdefault(key, []).append(ins)

        for members in keyed.values():
            if self.code in BEAR_CODES:
                ## One BeAR spectrum: a call costs nearly the same whatever its wavelength range at low resolution, and
                ## the extension leaves the gaps between the ranges out of the grid.
                groups = [members]
            else:
                ## pRT: a spectrum costs in proportion to its wavelength range, so only overlapping ranges are joined.
                groups = []
                for ins in sorted(members, key=lambda name: self.model_range(name)[0]):
                    if groups and self.model_range(ins)[0] <= max(self.model_range(m)[1] for m in groups[-1]):
                        groups[-1].append(ins)
                    else:
                        groups.append([ins])
            for group in groups:
                self.spectrum_members[group[0]] = list(group)
                for ins in group:
                    self.spectrum_group[ins] = group[0]

        if self.verbose:
            for leader, group in self.spectrum_members.items():
                if len(group) > 1:
                    print(f'Instruments sharing one model spectrum: {", ".join(group)}')

    def init_models(self):
        self.models = {}
        self.chemistry_backend = None
        self.chemistry_adapters = {}
        self.native = None
        self._spectrum_groups()
        pressures = np.logspace(self.pressure_range[0], self.pressure_range[1], self.pressure_points)
        if self.code == 'bear-native':
            ## BeAR's retrieval object computes the atmosphere, the spectra, and their binning (see bear_native.py).
            self.native = bear_native.NativeRetrieval(self, pressures)
            return
        if self.chemistry != 'free':
            work_dir = os.path.join(self.pout, 'fastchem') if self.pout is not None else None
            self.chemistry_backend = chem.make_backend(self.chemistry, self.chemistry_settings, work_dir=work_dir,
                                                       verbose=self.verbose,
                                                       molar_mass=bu.species_molar_mass if self.code in BEAR_CODES else None)
            if self.element_ratios:
                self.chemistry_backend.check_element_ratios(self.element_ratios)

        ## One model per group of instruments sharing a spectrum (see _spectrum_groups), used by all its instruments.
        for ins, group in self.spectrum_members.items():
            if self.code == 'petit':
                model_functions = {'temperatures': self.data_dict[ins]['temperature_profile_func']}
                chemistry_parameters = {}
                if self.chemistry != 'free':
                    ## Equilibrium chemistry: chatak computes the mass fractions and the mean molar mass from the
                    ## temperature profile (see chemistry.py).
                    self.chemistry_adapters[ins] = chem.InstrumentChemistry(self.chemistry_backend,
                                                                            self._chemistry_species_names(ins))
                    model_functions['mass_fractions'] = chem.prt_mass_fractions
                    model_functions['mean_molar_masses'] = chem.prt_mean_molar_masses
                    chemistry_parameters = {'chatak_chemistry': self.chemistry_adapters[ins],
                                            'chatak_chemistry_parameters': {}}

                with warnings.catch_warnings():
                    ## pRT's default chemistry parameters are unused when chatak computes the chemistry.
                    warnings.filterwarnings('ignore', message="model parameter '(co_ratio|carbon_pressure_quench)' is not used")
                    self.models[ins] = SpectralModel(
                                                    pressures=pressures,
                                                    line_species=self.data_dict[ins]['line_species'],
                                                    rayleigh_species=self.rayleigh_species,
                                                    gas_continuum_contributors=self.cia,
                                                    wavelength_boundaries=[min(self.model_range(m)[0] for m in group),
                                                                           max(self.model_range(m)[1] for m in group)],
                                                    line_opacity_mode=self.data_dict[ins]['opacity_mode'],
                                                    line_by_line_opacity_sampling=self.lbl_line_sampling,
                                                    ## Temperature profile function (and chemistry functions)
                                                    model_functions_map=model_functions,
                                                    ## Stellar effective temperature
                                                    star_effective_temperature=self.star_effective_temperature,
                                                    **chemistry_parameters
                                                    )
            elif self.code == 'bear':
                self.models[ins] = self._bear_model(ins, pressures, group)
            else:
                raise NotImplementedError(f"Unsupported code: {self.code}")
            for member in group:
                self.models[member] = self.models[ins]
                if ins in self.chemistry_adapters:
                    self.chemistry_adapters[member] = self.chemistry_adapters[ins]

        ## Element ratios only change the spectrum directly through the modelled species that contain their element.
        if self.element_ratios:
            modelled = set()
            for adapter in self.chemistry_adapters.values():
                for species in adapter.species_names:
                    modelled |= chem.species_elements(species)
            for name in self.element_ratios:
                element = chem.ratio_elements(name)[0]
                if element not in modelled:
                    warnings.warn(f'No modelled species (line, Rayleigh, or CIA) contains {element}: the {name} prior only '
                                  f'changes the spectrum indirectly (through the other species and the mean molar mass).')

        ## With all species known, load the chemistry table or compute/load the FastChem grid.
        if self.chemistry_backend is not None:
            self.chemistry_backend.prepare(pressures=pressures, ranges=self._chemistry_ranges)

    def _bear_model(self, ins, pressures, group=None):
        ## BeAR model of instrument ins and the instruments of its group (see bear_model.BeARSpectralModel), which share
        ## its spectrum.
        group = [ins] if group is None else group
        adapter = None
        free_species = []
        if self.chemistry != 'free':
            ## Equilibrium chemistry: chatak computes the VMRs and the mean molar mass of the full network.
            self.chemistry_adapters[ins] = chem.InstrumentChemistry(self.chemistry_backend,
                                                                    self._chemistry_species_names(ins))
            adapter = self.chemistry_adapters[ins]
            free_species = list(self.data_dict[ins]['free_line_species'])
        elif self.composition is not None:
            free_species = list(self.composition['species']) + list(self.composition['background'])
        else:
            free_species = list(self.data_dict[ins]['line_species']) + list(self.data_dict[ins]['filling_species'])
        if self.data_dict[ins]['haze'] and self.data_dict[ins]['petitEmiss']:
            warnings.warn(f'BeAR\'s occultation spectra have no scattering: the haze factor has no effect on instrument {ins}.')
        return bear_model.BeARSpectralModel(
            mode='transmission' if self.data_dict[ins]['petitTrans'] else 'occultation',
            pressures=pressures,
            wavelength_boundaries=[list(self.model_range(m)) for m in group],
            resolution=self.resolution[ins],
            settings=self.bear_settings,
            line_species=self.data_dict[ins]['line_species'],
            cia=self.cia,
            rayleigh_species=self.rayleigh_species,
            temperature_profile=self.data_dict[ins]['temperature_profile'],
            chemistry=adapter,
            free_species=sorted(set(free_species)),
            haze=self.data_dict[ins]['haze'],
            star_effective_temperature=self.star_effective_temperature,
            verbose=self.verbose)

    def generate_forward_models(self, save=True, **kwargs):
        # This function will generate forward models using model class.
        ## ------ Loading the model class.
        mod = model(self, **kwargs)

        ## Creating the parameter dictionary from the priors.
        post = {}
        for i in self.priors.keys():
            post[i] = self.priors[i]['hyperparameters']

        ## ------- Calculating the forward model for the given parameters.
        mod.generate_forward_models(parameter_values=post, rebin=False)
        if not mod.modelOK:
            ## E.g., an invalid composition, which stops before any spectrum is computed.
            raise ValueError(f'Invalid forward model: {mod.invalid_reason or "the model could not be computed"}.')

        ## ------- Extracting the forward model
        forward_wavelength = mod.model_spec['FORWARD']['wavelength']
        forward_spectrum = mod.model_spec['FORWARD']['spectrum']

        ## ------- Saving the forward model if save is True.
        if save:
            forward_path = os.path.join(self.pout, 'forward_model.txt')
            with open(forward_path, 'w') as f:
                f.write('# wavelength_micron spectrum [ppm]\n')
                for w, s in zip(forward_wavelength, forward_spectrum):
                    f.write(f'{w:.16e} {s:.16e}\n')

            ## With equilibrium chemistry, also save the abundance profiles.
            profiles = mod.chemistry_profiles.get('FORWARD', None)
            if profiles is not None:
                elements = None
                if hasattr(self.chemistry_backend, 'element_abundances') and profiles.get('parameters') is not None:
                    params = profiles['parameters']
                    elements = self.chemistry_backend.element_abundances(params['logZ'], params['CtoO'], params['ratios'])
                chem.write_chemistry_profiles(os.path.join(self.pout, 'forward_abundances.txt'), profiles,
                                              elements=elements)

            ## With stellar contamination, also save the contamination factor epsilon (D_obs / D).
            contamination = mod.model_spec['FORWARD'].get('stellar_contamination', None)
            if contamination is not None:
                with open(os.path.join(self.pout, 'forward_stellar_contamination.txt'), 'w') as f:
                    f.write('# wavelength_micron epsilon (observed transit depth / transit depth of the planet)\n')
                    for w, e in zip(contamination['wavelength'], contamination['epsilon']):
                        f.write(f'{w:.16e} {e:.16e}\n')

        return forward_wavelength, forward_spectrum

    def generate_highres_models(self, save=True):
        """Forward runs with high-resolution data (highres): {ins: dict} of the high-resolution models for the parameter values
        in the priors; see highres_model.HighResModel.generate for the contents. save: also write the broadened planet
        spectra to forward_highres_<ins>.txt."""
        if not self.highres:
            raise ValueError('generate_highres_models needs high-resolution data: chatak.load(..., highres={name: HighResData}).')
        if self.highres_instruments:
            raise ValueError('load.generate_highres_models is for forward runs; for fits, use model.generate_highres_models (fit.model, '
                             'or chatak.model(data)), with the parameter values.')
        post = { name: prior['hyperparameters'] for name, prior in self.priors.items() }
        out = model(self).generate_highres_models(post)
        if save:
            for ins, result in out.items():
                np.savetxt(os.path.join(self.pout, f'forward_highres_{ins}.txt'),
                           np.column_stack([result['wavelength'], result['spectrum']]), fmt='%.10e',
                           header='wavelength_micron spectrum [ppm], broadened, in the rest frame of the planet')
        return out

    def fit(self, **kwargs):
        return fit(self, **kwargs)


class fit(object):
    def __init__(self, data, sampler='dynesty', n_live_points=500, nthreads=None, dynesty_save_states=False, dynesty_resume=False,\
                 convolve=False, resolving_power=None, **kwargs):
        # The following line will inherit the data and priors from the load instance and set up the fitting framework.
        self.data = data

        # Define output results object:
        self.results = None
        self.sampler = sampler
        self.nthreads = nthreads
        ## Worker processes are forked by default. With BeAR on the GPU, they are started with spawn instead (a forked
        ## process cannot use CUDA safely), and all of them share the GPU, which needs MPS or the shared compute mode.
        self.pool_start_method = None
        if data.code in BEAR_CODES and data.bear_settings.get('use_gpu', False) and nthreads is not None and nthreads > 1:
            problem = bu.gpu_sharing_problem()
            if problem is not None:
                raise ValueError(f'With BeAR on the GPU (use_gpu) and nthreads = {nthreads}, all sampler processes '
                                 f'share the GPU, but {problem}. Use nthreads = 1 (or None) otherwise.')
            self.pool_start_method = 'spawn'

        ## Set this to true if the user wants to convolve the model with the instrumental response function.
        self.convolve = convolve
        ### This decides the resolving power of the instrument; only used if convolve is True.
        ### This needs to be a dict, with each key corresponding to an instrument and the value being the resolving power for that instrument.
        ### The value can also be an array with one resolving power per data point of the instrument (all codes).
        ### The profile is a Gaussian with FWHM = lambda / R (between data points, the FWHM is interpolated linearly); with
        ### code='petit' and 'bear', chatak convolves (on any model grid) and extends the model wavelength range by 5 sigma
        ### beyond the outer bin edges (the models are then set up again); bear-native lets BeAR convolve.
        ### Unless, the model is the forward model: in which case, if the user still requires convolution, an integer resolving power can be supplied directly.
        self.resolving_power = resolving_power

        self.n_live_points = n_live_points
        
        # Inhert the output folder:
        self.pout = data.pout

        # Define sampler prefix for output files based on the chosen sampler.
        if self.sampler == 'dynesty':
            self.sampler_prefix = '_dynesty_NS_'
        elif self.sampler == 'dynamic_dynesty':
            self.sampler_prefix = '_dynesty_DNS_'
        else:
            self.sampler_prefix = self.sampler + '_'

        self.dynesty_save_states = dynesty_save_states
        self.dynesty_resume = dynesty_resume

        # Generate the posteriors dictionary which will save the current values of the parameters during the fitting. For fixed parameters, we will set the posterior value to the fixed value.
        self.posteriors = {}
        self.model_parameters = list(self.data.priors.keys())
        self.paramnames = []
        nfree = 0

        # With composition (clr/dirichlet) priors, one of the listed species is computed from the others (if any), so it is not sampled.
        self.composition = self.data.composition
        implicit_prior = self.composition['implicit_prior'] if self.composition is not None else None

        for pname in self.model_parameters:
            if self.data.priors[pname]['distribution'].lower() == 'fixed':
                self.posteriors[pname] = self.data.priors[pname]['hyperparameters']
            elif pname == implicit_prior:
                self.posteriors[pname] = None
            else:
                self.posteriors[pname] = 0.
                self.paramnames.append(pname)
                nfree += 1

        # For CLR priors, the prior is truncated to the part of the box that gives valid compositions; lnZ carries a factor equal to the acceptance fraction.
        if self.composition is not None:
            self.composition_acceptance = composition.acceptance_fraction(self.composition)
            print(f"Composition prior ({self.composition['scheme']}, {self.composition['n']} components on the simplex): "
                  f"acceptance fraction = {self.composition_acceptance:.4f}")

        self.transformed_priors = np.zeros(nfree)

        # For each of the variables in the prior that is not fixed, define an internal dictionary that will save the
        # corresponding transformation function to the prior corresponding to that variable. Idea is that with this one
        # simply does self.transform_prior[variable_name](value) and you get the transformed value to the 0,1 prior.
        # This avoids having to keep track of the prior distribution on each of the iterations. This is only useful for
        # nested samplers:
        self.transform_prior = {}
        self.transform_hyperparameters = {}
        self.set_prior_transform()

        self.model = model(self.data, convolve=self.convolve, resolving_power=self.resolving_power)

        # First, check if a run has already been performed with the user-defined sampler. If it hasn't, run it.
        # If it has (detected through its output filename), skip running again and jump straight to loading the
        # data:
        out = {}
        runSampler = False
        if self.pout is None:
            self.pout = os.getcwd() + '/'
        if (not os.path.exists(self.pout + self.sampler_prefix +
                               'posteriors.pkl')):
            runSampler = True

        # If runSampler is True, then run the sampler of choice:
        if runSampler:
            if 'dynesty' in self.sampler:
                if self.sampler == 'dynamic_dynesty':
                    DynestySampler = dynesty.DynamicNestedSampler
                elif self.sampler == 'dynesty':
                    DynestySampler = dynesty.NestedSampler

                # To run dynesty, we do it a little bit different depending if we are doing multithreading or not:
                if self.nthreads is None:
                    # As with the other samplers, first extract list of possible args (try-except for back-compatibility with prior dynesty versions):
                    try:
                        args = list(inspect.signature(DynestySampler).parameters)      # (NestedSampler has no __init__ of its own in dynesty 3)
                    except:
                        args = vars(DynestySampler).keys()

                    d_args = {}
                    d_args['bound'] = 'multi'
                    d_args['sample'] = 'rslice'
                    d_args['nlive'] = self.n_live_points
                    # Match them with kwargs (kwargs take preference):
                    for arg in args:
                        if arg in kwargs:
                            d_args[arg] = kwargs[arg]

                    # Define the sampler:
                    ### NOTE: In case we are resuming a dynesty run, we need to restore from checkpoint file:
                    if not self.dynesty_resume:
                        sampler = DynestySampler(self.loglike,
                                                self.prior_transform_r,
                                                nfree, **d_args)
                    else:
                        sampler = DynestySampler.restore(self.pout + self.sampler_prefix + '_checkpoint.pkl')

                    # Now do the same for the actual sampler:
                    try:
                        args = sampler.run_nested.__func__.__code__.co_varnames
                    except:
                        args = vars(sampler).keys()

                    ds_args = {}
                    # Load ones from kwargs:
                    for arg in args:
                        if arg in kwargs:
                            ds_args[arg] = kwargs[arg]

                    ### NOTE: If the user wants to save and resume dynesty runs, they need to provide one additional keyword to chatak.fit: checkpoint_every 
                    ### (sampler state will be saved every checkpoint_every seconds); we will automatically save the checkpoint file in the output directory location
                    ### See, #127 for more details.
                    if self.dynesty_save_states:
                        ds_args['checkpoint_file'] = self.pout + self.sampler_prefix + '_checkpoint.pkl'
                        ds_args['resume'] = self.dynesty_resume

                    # Now run:
                    sampler.run_nested(**ds_args)

                    # And extract results
                    results = sampler.results

                else:

                    # Before running the whole multithread magic, match kwargs with functional arguments (try-except 
                    # for back-compatibility with prior dynesty versions):
                    try: 
                        args = list(inspect.signature(DynestySampler).parameters)      # (NestedSampler has no __init__ of its own in dynesty 3)
                    except:
                        args = vars(DynestySampler).keys()

                    d_args = {}
                    d_args['bound'] = 'multi'
                    d_args['sample'] = 'rslice'
                    d_args['nlive'] = self.n_live_points
                    # Match them with kwargs:
                    for arg in args:
                        if arg in kwargs:
                            d_args[arg] = kwargs[arg]

                    # Extract the arguments of run_nested. This is done without a sampler object if possible: a static sampler
                    # computes the likelihoods of all live points when it is created, here in the main process (with BeAR on
                    # the GPU, the main process would then keep its own copy of the opacities in the GPU's memory).
                    try:
                        args = DynestySampler.run_nested.__code__.co_varnames
                    except AttributeError:
                        mock_sampler = DynestySampler(self.loglike,
                                                      self.prior_transform_r,
                                                      nfree, **d_args)
                        args = mock_sampler.run_nested.__func__.__code__.co_varnames

                    ds_args = {}
                    # Load ones from kwargs:
                    for arg in args:
                        if arg in kwargs:
                            ds_args[arg] = kwargs[arg]
                    
                    ### NOTE: If the user wants to save and resume dynesty runs, they need to provide one additional keyword to juliet.fit: checkpoint_every 
                    ### (sampler state will be saved every checkpoint_every seconds); we will automatically save the checkpoint file in the output directory location
                    ### See, #127 for more details.
                    if self.dynesty_save_states:
                        ds_args['checkpoint_file'] = self.pout + self.sampler_prefix + '_checkpoint.pkl'
                        ds_args['resume'] = self.dynesty_resume


                    ### The likelihood (and the model it carries) is sent to each worker once, not with every task (see LikelihoodPool).
                    with LikelihoodPool(self.nthreads, self.loglike, self.prior_transform_r,
                                        start_method=self.pool_start_method) as pool:

                        ### NOTE: In case we are resuming a dynesty run, we need to restore from checkpoint file:
                        if not self.dynesty_resume:
                            sampler = DynestySampler(pool.loglike,
                                                    pool.prior_transform,
                                                    nfree,
                                                    pool = pool,
                                                    queue_size=self.nthreads,
                                                    **d_args)
                        else:
                            sampler = DynestySampler.restore(self.pout + self.sampler_prefix + '_checkpoint.pkl', pool=pool)
                            _use_cached_functions(sampler)

                        sampler.run_nested(**ds_args)

                    results = sampler.results 

                # Extract dynesty outputs:
                out['dynesty_output'] = results

                # Get equal-weighted posterior (and the log-likelihood of each sample):
                posterior_samples, posterior_loglike = dynesty_equal_weighted(results)

                # Get lnZ:
                out['lnZ'] = results.logz[-1]
                out['lnZerr'] = results.logzerr[-1]

            elif 'ultranest' in self.sampler:

                # Match kwargs to possible ReactiveNestedSampler keywords. First, extract possible arguments of ReactiveNestedSampler:
                args = ReactiveNestedSampler.__init__.__code__.co_varnames
                rns_args = {}
                # First, define some standard ones:
                rns_args['transform'] = self.prior_transform_r
                rns_args['log_dir'] = self.pout
                rns_args['resume'] = True
                # Now extract arguments from kwargs; they take presedence over the standard ones above:
                for arg in args:
                    if arg in kwargs:
                        rns_args[arg] = kwargs[arg]
                # ...and load the sampler:
                sampler = ReactiveNestedSampler(self.paramnames, self.loglike,
                                                **rns_args)

                if 'slicesampler' in self.sampler:
                    import ultranest.stepsampler

                    # Match kwarfs to possible args in RegionSliceSampler:
                    args = ultranest.stepsampler.SliceSampler.__init__.__code__.co_varnames
                    rss_args = {}
                    # First, define standard ones:
                    rss_args['nsteps'] = 400
                    rss_args['adaptive_nsteps'] = 'move-distance'
                    # Extract kwargs, add them in:
                    for arg in args:
                        if arg in kwargs:
                            rss_args[arg] = kwargs[arg]

                    # Apply stepsampler:
                    sampler.stepsampler = ultranest.stepsampler.RegionSliceSampler(
                        **rss_args)

                # Now do the same for ReactiveNestedSampler.run --- load any kwargs the user has given as input:
                args = ReactiveNestedSampler.run.__code__.co_varnames
                rns_run_args = {}
                # Define some standard ones:
                rns_run_args['frac_remain'] = 0.1
                rns_run_args['min_num_live_points'] = self.n_live_points
                rns_run_args['max_num_improvement_loops'] = 1
                # Load the ones from the kwargs:
                for arg in args:
                    if arg in kwargs:
                        rns_run_args[arg] = kwargs[arg]
                # Run the sampler:
                results = sampler.run(**rns_run_args)
                sampler.print_results()
                sampler.plot()

                # Save ultranest outputs:
                out['ultranest_output'] = results
                # Get equal-weighted posterior (and the log-likelihood of each sample):
                posterior_samples, posterior_loglike = ultranest_equal_weighted(results)
                # Get lnZ:
                out['lnZ'] = results['logz']
                out['lnZerr'] = results['logzerr']

            elif 'multinest' in self.sampler:
                # As done for ultranest above, scan possible arguments for pymultinest.run:
                args = pymultinest.run.__code__.co_varnames
                mn_args = {}
                # Define some standard ones:
                mn_args['n_live_points'] = self.n_live_points
                mn_args['max_modes'] = 100
                mn_args['outputfiles_basename'] = self.out_folder + 'jomnest_'
                mn_args['resume'] = False
                mn_args['verbose'] = self.data.verbose
                # Now extract arguments from kwargs:
                for arg in args:
                    if arg in kwargs:
                        mn_args[arg] = kwargs[arg]
                # Define the sampler:
                pymultinest.run(self.loglike, self.prior_transform,
                                self.data.nparams, **mn_args)

                # Now, with the sampler defined, repeat the same as above for the pymultinest.Analyzer object:
                args = pymultinest.Analyzer.__init__.__code__.co_varnames
                mna_args = {}
                # Define standard ones:
                mna_args['outputfiles_basename'] = self.out_folder + 'jomnest_'
                mna_args['n_params'] = self.data.nparams
                # Load the ones from kwargs:
                for arg in args:
                    if arg in kwargs:
                        mna_args[arg] = kwargs[arg]
                # Run and get output:
                output = pymultinest.Analyzer(**mna_args)
                # Get out parameters (and the log-likelihood of each sample, the last column of this (samples,n_params+1) matrix):
                posterior_samples, posterior_loglike = multinest_equal_weighted(output.get_equal_weighted_posterior())
                # Get INS lnZ:
                out['lnZ'] = output.get_stats()['global evidence']
                out['lnZerr'] = output.get_stats()['global evidence error']
            

            # Save posterior samples as outputted by Multinest/Dynesty:
            out['posterior_samples'] = {}
            out['posterior_samples']['unnamed'] = posterior_samples

            # Save log-likelihood of each of the samples (as stored by the sampler during the run):
            out['posterior_samples']['loglike'] = posterior_loglike

            for pcounter, pname in enumerate(self.paramnames):
                self.posteriors[pname] = np.median(posterior_samples[:, pcounter])
                out['posterior_samples'][pname] = posterior_samples[:, pcounter]

            if self.composition is not None:
                out['composition_acceptance'] = self.composition_acceptance
                # Derived quantities (abundances, mean molar mass, mass fractions, metal fraction, Z) for each posterior sample:
                out['derived_samples'] = self.composition_derived_samples(out['posterior_samples'])
                # Rename sampled composition parameters to what they are: xi-<species> (clr) or u-<species> (dirichlet)
                out['posterior_samples'] = { self.composition['output_names'].get(pname, pname): value \
                                             for pname, value in out['posterior_samples'].items() }

            pickle.dump(out, open(self.pout + self.sampler_prefix + 'posteriors.pkl', 'wb'))

        else:
            # If the sampler was already ran, then user really wants to extract outputs from previous fit:
            print('Detected ' + self.sampler + ' sampler output files --- extracting from ' + self.pout + self.sampler_prefix + 'posteriors.pkl')
            out = pickle.load( open( self.pout + self.sampler_prefix + 'posteriors.pkl', 'rb'))
            if self.composition is not None and 'derived_samples' not in out.keys():
                out['derived_samples'] = self.composition_derived_samples(self.model.internal_parameter_names(out['posterior_samples']))

        # Either fit done or extracted. If doesn't exist, create the posteriors.dat file:
        if self.pout is not None:
            if not os.path.exists(self.pout + 'posteriors.dat'):
                outpp = open(self.pout + 'posteriors.dat', 'w')
                writepp(outpp, out, self.data.priors)

        # Save all results (posteriors) to the self.results object:
        self.posteriors = out
        self.model.set_posterior_samples(out['posterior_samples'])

    def loglike(self, cube, ndim=None, nparams=None):
        # Evaluate the joint log-likelihood. For this, first extract all inputs:
        for pcounter, pname in enumerate(self.paramnames):
            self.posteriors[pname] = cube[pcounter]
        # Initialize log-likelihood:
        log_likelihood = 0.0

        # Evaluate the model first:
        if self.data.wavelength is not None and self.model.native_likelihood:
            ## code='bear-native' with bear_settings['likelihood'] = 'bear': BeAR computes the likelihood.
            native = self.model.native_loglike(self.posteriors)
            if native is None:
                return -1e101
            log_likelihood += native
        elif self.data.wavelength is not None:
            self.model.generate(self.posteriors, True)
            if self.model.modelOK:
                log_likelihood += self.model.get_loglikelihood(self.posteriors)
            if not self.model.modelOK:
                return -1e101
        
        # This is an extra check if the log-likelihood is non-nan
        # (I found that fitting kelp inhomogeneous light curve often produces Nan likelihoods, 
        # so this if statement will prevent that)
        if np.isnan(log_likelihood):
            log_likelihood = -1e101

        # Return total log-likelihood:
        return log_likelihood

    def set_prior_transform(self):
        for pname in self.paramnames:
            dist_name = self.data.priors[pname]['distribution'].lower()
            self.transform_hyperparameters[pname] = self.data.priors[pname]['hyperparameters']
            if dist_name != 'fixed':
                if dist_name == 'clr':
                    # CLR coordinates are uniform within the exact bounds for the number of components.
                    self.transform_prior[pname] = transform_uniform
                    self.transform_hyperparameters[pname] = self.composition['xi_bounds']
                if dist_name == 'dirichlet':
                    # Dirichlet priors sample the unit cube directly; the stick-breaking is done in the model.
                    self.transform_prior[pname] = transform_uniform
                    self.transform_hyperparameters[pname] = [0., 1.]
                if dist_name == 'logituniform':
                    self.transform_prior[pname] = transform_logituniform
                if dist_name == 'uniform':
                    self.transform_prior[pname] = transform_uniform
                if dist_name == 'normal':
                    self.transform_prior[pname] = transform_normal
                if dist_name == 'truncatednormal':
                    self.transform_prior[pname] = transform_truncated_normal
                if self.data.priors[pname]['distribution'] == 'jeffreys' or self.data.priors[pname]['distribution'] == 'loguniform':
                    self.transform_prior[pname] = transform_loguniform
                if dist_name == 'beta':
                    self.transform_prior[pname] = transform_beta
                if dist_name == 'exponential':
                    self.transform_prior[pname] = transform_exponential
                if dist_name == 'modjeffreys':
                    self.transform_prior[pname] = transform_modifiedjeffreys

    # Prior transform for nested samplers (this one spits the transformed priors from the unit cube):
    def prior_transform_r(self, cube):
        transformed_priors = np.copy(self.transformed_priors)
        for pcounter, pname in enumerate(self.paramnames):
            transformed_priors[pcounter] = self.transform_prior[pname](cube[pcounter], \
                                           self.transform_hyperparameters[pname])
        return transformed_priors

    def composition_derived_samples(self, posterior_samples):
        # Compute derived composition quantities for all posterior samples (keyed by prior names).
        parameter_values = {}
        for pname in self.model_parameters:
            if self.data.priors[pname]['distribution'].lower() == 'fixed':
                parameter_values[pname] = self.data.priors[pname]['hyperparameters']
        parameter_values.update(posterior_samples)
        theta = composition.theta_from_parameters(parameter_values, self.composition)
        X, _ = composition.params_to_vmr(theta, self.composition)
        return composition.derived_quantities(X, self.composition['X_min'], background=self.composition['background'],
                                              molar_mass=bu.species_molar_mass if self.data.code in BEAR_CODES else None)

class model(object):
    def __init__(self, data, convolve=False, resolving_power=None):
        # The following line will inherit the data and priors from the load instance and set up the forward modeling framework.
        self.data = data
        
        ## Redefining several variables for easier access.
        self.instruments = self.data.instruments
        self.data_dict = self.data.data_dict
        self.priors = self.data.priors

        ## Convolution settings (FWHM of each instrument's Gaussian profile, see _set_convolution); with code='petit'
        ## and 'bear' this can extend the model wavelength ranges (and set up the models again) before they are used.
        self.convolve = convolve
        self.resolving_power = resolving_power
        self._fwhm = {}
        self._convolutions = {}
        self.native = getattr(self.data, 'native', None)
        if self.convolve:
            self._check_resolving_power()
            if self.native is None:
                self._set_convolution()
        self.models = self.data.models

        self.modelOK = True
        self.invalid_reason = None      # why the last model was invalid (modelOK False), see _set_invalid

        ## Composition (clr/dirichlet) priors, if any; the VMRs of the current model are saved in composition_vmr.
        self.composition = self.data.composition
        self.composition_vmr = None

        ## code='bear-native': BeAR's retrieval object computes the binned spectra (bear_settings['likelihood'] = 'chatak')
        ## or the likelihood itself ('bear'); see bear_native.py.
        self.native_likelihood = self.native is not None and self.native.likelihood == 'bear'
        if self.convolve:
            if self.native is not None:
                ## BeAR convolves the spectra (its instrument profiles): a copy of the BeAR set-up with them
                self.native = self.native.with_convolution(self.resolving_power)

        ## Band-integration kernels (one per band-integrated instrument), built at the first model evaluation on the
        ## native model wavelength grid and then reused.
        self._band_kernels = {}

        ## Spectra of the groups of instruments sharing one (see load.share_spectra), on the model wavelength grid, of the
        ## current model evaluation; and the part of that grid of each instrument (see native_indices).
        self._native = {}
        self._native_slices = {}
        self._native_parameters = None          # parameter values of the last model (code='bear-native')

        ## Instrumental dependence of various parameters
        self.line_inames = {}
        self.cloud_inames = {}
        #self.rayleigh_inames = {}        ### Commenting this out, because we are providing Rayleigh species differently.
        self.tp_inames = {}
        self.ctp_inames = {}
        self.tauc_inames, self.cbp_inames, self.cth_inames = {}, {}, {}     # finite gray deck (clouds.py)
        self.haze_inames = {}
        self.lm_inames = {}
        self.chem_inames = { name: {} for name in list(chem.EQUILIBRIUM_PRIORS) + list(getattr(self.data, 'element_ratios', [])) }
        self.tls_inames = { name: {} for name in tlse.STELLAR_CONTAMINATION_PRIORS }

        ## Stellar contamination (transit light source effect) factors, computed from PHOENIX spectra.
        self.stellar_contamination = None
        if self.native is None and any(self.data_dict[ins].get('stellar_contamination', False) for ins in self.instruments):
            self.stellar_contamination = tlse.StellarContamination(
                stellar_spectra=self.data.bear_stellar_spectra() if self.data.code == 'bear' else None)
        ## Prior-name prefixes (lower case) and the dictionary saving their instrument suffixes.
        iname_prefixes = [('line-', self.line_inames), ('cloud', self.cloud_inames), ('isotemp', self.tp_inames),
                          ('tint', self.tp_inames), ('log10p1', self.tp_inames), ('alpha', self.tp_inames),
                          ('tgrad', self.tp_inames), ('tcs', self.tp_inames), ('tls', self.tp_inames),
                          ('tatm', self.tp_inames), ('tsurf', self.tp_inames),
                          ('hazefac', self.haze_inames), ('ctp', self.ctp_inames), ('tauc', self.tauc_inames),
                          ('cbp', self.cbp_inames), ('cth', self.cth_inames)]

        ## 'crosscorr' likelihood (see crosscorr.py): the continuum filter of each of these instruments, the coefficients of
        ## the continuum of the last model at the data wavelengths, and the names of the line scale priors (if any).
        self.continuum_filters = { ins: self.data.continuum_filter(ins) for ins in (self.data.crosscorr_settings or {}) }
        self.continuum_coefficients = {}
        self.linescale_names = {}

        ## Abundance profiles of the last model of each instrument (equilibrium chemistry only).
        self.chemistry_profiles = {}

        # Define a variable that will save the posterior samples:
        self.posteriors = None

        self.model_spec = {}

        for ins in self.instruments + self.data.highres_instruments:
            ## Loading the 
            if ins in self.data.highres_instruments:
                pass                        # no spectrum on data wavelengths: only the names of its priors are needed
            elif self.data.mode[ins][0:7] != 'forward':
                self.model_spec[ins] = {}
                self.model_spec[ins]['wavelength'] = np.zeros_like( self.data.depth[ins] )
                self.model_spec[ins]['spectrum'] = np.zeros_like( self.data.depth[ins] )
                self.model_spec[ins]['variances'] = np.zeros_like( self.data.depth_err[ins] )

                self.model_spec[ins]['deterministic'] = np.zeros_like( self.data.depth[ins] )
                self.model_spec[ins]['LM'] = np.zeros_like( self.data.depth[ins] )
                self.model_spec[ins]['NLM'] = np.zeros_like( self.data.depth[ins] )
                self.model_spec[ins]['GP'] = np.zeros_like( self.data.depth[ins] )
            else:
                self.model_spec[ins] = {}
                self.model_spec[ins]['wavelength'] = np.zeros( 1000 )  # Placeholder wavelength array for forward runs; actual wavelengths will depend on the forward model setup.
                self.model_spec[ins]['spectrum'] = np.zeros( 1000 )  # Placeholder spectrum array for forward runs; actual values will be computed by the forward model.
                self.model_spec[ins]['variances'] = np.zeros( 1000 )  # Placeholder variances array for forward runs; actual values will be computed by the forward model.

                self.model_spec[ins]['deterministic'] = np.zeros( 1000 )
                self.model_spec[ins]['LM'] = np.zeros( 1000 )
                self.model_spec[ins]['NLM'] = np.zeros( 1000 )
                self.model_spec[ins]['GP'] = np.zeros( 1000 )

            for pri in self.priors.keys():
                ## Instrument suffixes of the prior names ('' for global priors), see _instrument_suffix.
                for prefix, inames in iname_prefixes:
                    if pri[0:len(prefix)].lower() == prefix:
                        suffix = self._instrument_suffix(pri, ins)
                        if suffix is not None:
                            inames[ins] = suffix

                ## Equilibrium chemistry parameters (logZ, CtoO, logPquench, element ratios), with exact (case-sensitive)
                ## names.
                if pri.split('_')[0] in self.chem_inames:
                    suffix = self._instrument_suffix(pri, ins)
                    if suffix is not None:
                        self.chem_inames[pri.split('_')[0]][ins] = suffix

                ## Stellar contamination parameters (fspot, Tspot, ffac, Tfac, Tphot), with exact names; only for the
                ## transmission instruments (global priors do not apply to occultation instruments).
                if pri.split('_')[0] in self.tls_inames and self.data_dict[ins].get('stellar_contamination', False):
                    suffix = self._instrument_suffix(pri, ins)
                    if suffix is not None:
                        self.tls_inames[pri.split('_')[0]][ins] = suffix

                ## Line scale of the instruments with the 'crosscorr' likelihood.
                if pri.split('_')[0] == crosscorr.LINE_SCALE and ins in self.continuum_filters and \
                        self._instrument_suffix(pri, ins) is not None:
                    self.linescale_names[ins] = pri

                if pri[0:5].lower() == 'theta':
                    vec = pri.split('_')
                    theta_number = vec[0][5:]
                    if len(vec) > 2:
                        ## This means that the prior is instrument-dependent (joint for multiple instruments).
                        if ins in vec:
                            self.lm_inames[theta_number + ins] = '_' + '_'.join(vec[1:])
                    elif len(vec) == 2:
                        ## This means that the prior is instrument-dependent (specific to a single instrument).
                        if ins in vec:
                            self.lm_inames[theta_number + ins] = '_' + vec[1]
                    else:
                        raise Exception('Prior for theta species is not properly defined: must be, e.g., theta0_inst or theta0_inst1_inst2. Currently is '+pri)
        
            ## With equilibrium chemistry, every modelled instrument needs logZ and CtoO priors.
            if self.data.chemistry != 'free' and self.data_dict[ins]['temperature_profile'] is not None:
                for name in ('logZ', 'CtoO'):
                    if ins not in self.chem_inames[name]:
                        raise ValueError(f'No {name} prior applies to instrument {ins} (equilibrium chemistry).')

        # Set the model-type to M(t):
        self.evaluate = self.evaluate_model
        self.generate = self.generate_forward_models

    @staticmethod
    def _instrument_suffix(pri, ins):
        ## Instrument suffix of prior pri for instrument ins: '' for a global prior (e.g., isotemp), '_ins' or
        ## '_ins1_ins2' for a prior of (or shared by) the listed instruments, and None if the prior does not apply to ins.
        vec = pri.split('_')
        if len(vec) == 1:
            return ''
        return '_' + '_'.join(vec[1:]) if ins in vec else None

    def _check_resolving_power(self):
        ## resolving_power (convolve=True): a number for forward runs; otherwise {ins: number or array with one value
        ## per data point} (all codes).
        if self.resolving_power is None:
            raise ValueError('convolve=True needs resolving_power.')
        if 'FORWARD' in self.data.mode.keys():
            if np.ndim(self.resolving_power) != 0:
                raise ValueError('resolving_power of a forward run must be a number.')
            return
        if not isinstance(self.resolving_power, dict):
            raise TypeError('resolving_power must be a dict with instrument names as keys.')
        for ins in self.instruments:
            if self.data_dict[ins]['photometric']:
                continue
            if ins not in self.resolving_power:
                raise ValueError(f'resolving_power has no value for instrument {ins}.')
            value = np.asarray(self.resolving_power[ins], dtype=float)
            if value.ndim != 0 and value.shape != np.shape(self.data.wavelength[ins]):
                raise ValueError(f'resolving_power of instrument {ins} must have one value per data point '
                                 f'({np.size(self.data.wavelength[ins])}), not shape {value.shape}.')
            if not np.all(np.isfinite(value) & ( value > 0 )):
                raise ValueError(f'resolving_power of instrument {ins} must be positive and finite.')

    def _set_convolution(self):
        ## code='petit' and 'bear': the FWHM (micron) of each instrument's Gaussian profile as a function of wavelength
        ## (utils.instrument_fwhm: lambda / R, or interpolated between the data points for a resolving power per data
        ## point), and the model wavelength ranges extended to 5 sigma beyond the outer bin edges (the convolution of
        ## the outermost bins needs the model there; see load.extend_model_ranges).
        ranges = {}
        for ins in self.instruments:
            dd = self.data_dict[ins]
            if dd['photometric'] or dd['temperature_profile'] is None:
                continue
            if 'FORWARD' in self.data.mode.keys():
                self._fwhm[ins] = instrument_fwhm(self.resolving_power)
                lo, hi = dd['wav_min'], dd['wav_max']
            else:
                centres = np.asarray(self.data.wavelength[ins], dtype=float)
                self._fwhm[ins] = instrument_fwhm(self.resolving_power[ins], centres)
                lower, upper = bin_edges_from_centres(centres)
                lo, hi = min(np.min(lower), np.min(upper)), max(np.max(lower), np.max(upper))
            margin = CONVOLUTION_TRUNCATE * FWHM_TO_SIGMA
            ranges[ins] = ( lo - margin * float(self._fwhm[ins](lo)), hi + margin * float(self._fwhm[ins](hi)) )
        self.data.extend_model_ranges(ranges)

    def _convolution(self, ins, wavelength, i0, i1, segment):
        ## Convolution of instrument ins on the model grid wavelength (ascending): the window j0:j1 of the grid it
        ## needs (the points within 5 sigma of the instrument's points i0:i1, inside the contiguous part of the grid,
        ## segment, that contains them), and the convolution as sparse matrices (output points i0:i1 x window), kept
        ## if small; cached while the grid is the same. The products with the band-integration kernels are cached by
        ## _convolved_kernel.
        cached = self._convolutions.get(ins, None)
        if cached is not None and cached['i0'] == i0 and cached['i1'] == i1 and \
                cached['grid'].size == wavelength.size and np.array_equal(cached['grid'], wavelength):
            return cached
        fwhm = self._fwhm[ins]
        margin = CONVOLUTION_TRUNCATE * FWHM_TO_SIGMA
        seg_lo, seg_hi = segment
        j0 = min(int(np.searchsorted(wavelength, max(wavelength[i0] - margin * float(fwhm(wavelength[i0])), seg_lo),
                                     side='left')), i0)
        j1 = max(int(np.searchsorted(wavelength, min(wavelength[i1 - 1] + margin * float(fwhm(wavelength[i1 - 1])), seg_hi),
                                     side='right')), i1)
        window = wavelength[j0:j1]
        rows = slice(i0 - j0, i1 - j0)
        ## the full matrix is kept if it has at most ~2e7 entries (~240 MB); otherwise applied block by block
        sigma = fwhm(window[rows]) * FWHM_TO_SIGMA
        entries = np.sum(np.searchsorted(window, window[rows] + margin * sigma, side='right')
                         - np.searchsorted(window, window[rows] - margin * sigma, side='left'))
        matrix = gaussian_convolution_matrix(window, fwhm, rows) if entries <= 2e7 else None
        cached = {'grid': np.copy(wavelength), 'i0': i0, 'i1': i1, 'j0': j0, 'j1': j1, 'window': window, 'rows': rows,
                  'fwhm': fwhm, 'matrix': matrix, 'kernels': {}}
        self._convolutions[ins] = cached
        return cached

    def _apply_convolution(self, conv, spectrum):
        ## The convolved spectrum at the instrument's points from the spectrum on the window (see _convolution).
        if conv['matrix'] is not None:
            return conv['matrix'] @ spectrum
        return np.concatenate([block @ spectrum for _, _, block in
                               gaussian_convolution_blocks(conv['window'], conv['fwhm'], conv['rows'])])

    def _convolved_kernel(self, conv, kernel, kind):
        ## Band-integration kernel (kind 'normalised' or 'kernel', see get_band_kernel; on the instrument's points)
        ## times the convolution: one sparse matrix (bins x window) that convolves and band-integrates, built once.
        if kind not in conv['kernels']:
            from scipy import sparse
            K = sparse.csc_matrix(kernel[kind])
            if conv['matrix'] is not None:
                product = K @ conv['matrix']
            else:
                product = sparse.csr_matrix((K.shape[0], conv['window'].size))
                for r0, r1, block in gaussian_convolution_blocks(conv['window'], conv['fwhm'], conv['rows']):
                    product = product + K[:, r0:r1] @ block
            conv['kernels'][kind] = sparse.csr_matrix(product)
        return conv['kernels'][kind]

    def get_band_kernel(self, ins, model_wavelength):
        ## Band-integration kernel for instrument ins on the native model wavelength grid (micron); cached, and rebuilt
        ## only if the model wavelength grid changes.
        cached = self._band_kernels.get(ins, None)
        if cached is not None and len(cached['grid']) == len(model_wavelength) and np.array_equal(cached['grid'], model_wavelength):
            return cached

        if self.data_dict[ins]['photometric']:
            ## Photometric band: integrate over the full (non-zero) extent of the response function.
            lo, hi = response_extent(self.data.wav_band[ins], self.data.res_func[ins])
            lower, upper = np.array([lo]), np.array([hi])
        else:
            ## Spectroscopic bins: edges are the midpoints between neighbouring wavelengths (BeAR).
            lower, upper = bin_edges_from_centres(self.data.wavelength[ins])

        extra_weights = None
        if self.data_dict[ins]['stellar_weighting']:
            ## Transit depth weighted by the (cached) stellar spectrum.
            star_wav, star_flux = self.data.get_stellar_spectrum()
            extra_weights = np.interp(model_wavelength, star_wav, star_flux)

        kernel = band_integration_kernel(model_wavelength, lower, upper,
                                         wav_band=self.data.wav_band.get(ins, None), res_func=self.data.res_func.get(ins, None),
                                         detector_type=self.data_dict[ins]['detector_type'], extra_weights=extra_weights, name=ins)
        ## Row-normalised kernel (for transit depths), and the raw kernel (for emission: planet flux / stellar flux).
        norm = np.asarray(kernel.sum(axis=1)).ravel()
        from scipy import sparse
        cached = {'grid': np.copy(model_wavelength), 'kernel': kernel, 'normalised': sparse.diags(1. / norm) @ kernel}
        self._band_kernels[ins] = cached
        return cached

    def internal_parameter_names(self, parameter_values):
        ## Sampled composition parameters are saved as xi-<species>/u-<species> in the outputs; the model uses the prior names.
        if self.composition is None:
            return parameter_values
        output2prior = { v: k for k, v in self.composition['output_names'].items() }
        return { output2prior.get(pname, pname): value for pname, value in parameter_values.items() }

    def set_posterior_samples(self, posterior_samples):
        self.posteriors = self.internal_parameter_names(posterior_samples)
        self.median_posterior_samples = {}
        
        for parameter in self.posteriors.keys():
            if parameter != 'unnamed':
                self.median_posterior_samples[parameter] = np.median(self.posteriors[parameter])

        for parameter in self.priors:
            if self.priors[parameter]['distribution'] == 'fixed':
                self.median_posterior_samples[parameter] = self.priors[parameter]['hyperparameters']
        
        try:
            self.generate(self.median_posterior_samples, True)
            if not self.modelOK:
                print('Warning: the posterior median gives an invalid model (e.g., an invalid composition).')
        except:
            print(
                'Warning: model evaluated at the posterior median did not compute properly.'
            )

    def check_sampling(self, parameter_values, **kwargs):
        """Opacity-sampling convergence of the binned model (code='bear', 'bear-native'): compares it with a model at a
        higher resolving power at the parameter values, and estimates the parameter biases the difference causes. See
        sampling.check_sampling (resolutions, reference_resolution, exclude, steps, bias, warn_sigma, output)."""
        return sampling.check_sampling(self, parameter_values, **kwargs)

    def get_GP_plus_deterministic_model(self, parameter_values, instrument=None, Xpred=None):
        if self.data_dict[instrument]['has_GP']:
            self.data_dict[instrument]['noise_model'].update_GP(parameter_values)
            if Xpred is None:
                self.model_spec[instrument]['GP'] = self.data_dict[instrument]['noise_model'].GP.predict(y=self.residuals, t=self.data_dict[instrument]['noise_model'].X, return_cov=False)
            else:
                self.model_spec[instrument]['GP'] = self.data_dict[instrument]['noise_model'].GP.predict(y=self.residuals, t=Xpred, return_cov=False)
            return self.model_spec[instrument]['deterministic'], self.model_spec[instrument]['GP'], self.model_spec[instrument]['deterministic'] + self.model_spec[instrument]['GP']
        else:
            return self.model_spec[instrument]['deterministic']


    def evaluate_model(self, instrument = None, parameter_values = None, all_samples = False, nsamples = 1000, return_samples = False, 
                       resolution = None, return_err = False, return_components = False, alpha = 0.68):
        # This function will generate the model spectrum for the given instrument and parameter values, and return the model spectrum. 
        # If all_samples is True, then it will use all samples to generate the model spectrum (parameter_values should be a dictionary with parameter names as keys and their corresponding samples as values). 
        # If return_samples is True, then it will also return models created for each samples
        # If resolution is not None, then it will rebin the model spectrum to the given resolution. 
        # If return_err is True, then it will also return the error on the model spectrum (which can be calculated using a simple Monte Carlo approach by generating multiple spectra with parameters). 
        # If alpha is provided, then it will return the credible interval corresponding to that alpha value.
        
        if instrument in self.data.highres_instruments:
            raise ValueError(f'{instrument} are high-resolution data: use generate_highres_models.')
        ## ------------------ 
        ##.  First if statement: if parameter_values are given then we will generate the model spectrum for those parameter values.
        ##.        else statement: if parameter_values are not given, the model spectrum is generated for the posteriors
        if parameter_values is not None:
            ## If return components is True, we will store the individual components of the model spectrum in the components dictionary.
            if return_components:
                components = {}
            ## Generate the model spectrum for the given parameter values.
            #### ---- parameter_values can be np.arrays (i.e., samples) or single values. 
            parameter_values = self.internal_parameter_names(parameter_values)
            parameters = list(self.priors.keys())
            input_parameters = list(parameter_values.keys())
            if type(parameter_values[input_parameters[0]]) is np.ndarray:
                ## This means that the parameter values are samples. We will generate the model spectrum for each sample.
                ### The user can either use all_samples (i.e., all_samples=True), or we can provide nsamples
                nsampled = len(parameter_values[input_parameters[0]])
                if all_samples:
                    nsamples = nsampled
                    idx_samples = np.arange(nsamples)
                else:
                    idx_samples = np.random.choice(np.arange(nsampled),
                                                   np.min([nsamples, nsampled]),
                                                   replace=False)
                    idx_samples = idx_samples[np.argsort(idx_samples)]

                # Create dictionary that saves the current parameter_values to evaluate:
                current_parameter_values = dict.fromkeys(parameters)
                ### Adding the parameters which were fixed in the analysis.
                for parameter in parameters:
                    if self.priors[parameter]['distribution'] == 'fixed':
                        current_parameter_values[parameter] = self.priors[parameter]['hyperparameters']

                if resolution is None:
                    ## If resolution is None, i.e., we will use the resolution of the data to generate models
                    output_model_samples = np.zeros([
                            nsamples,
                            len( self.data.depth[instrument] )
                        ])

                    ## For linear and non-linear models
                    if return_components:
                        lm_samples = np.zeros([ nsamples, len( self.data.depth[instrument] ) ])
                        nlm_samples = np.zeros([ nsamples, len( self.data.depth[instrument] ) ])
                        gp_samples = np.zeros([ nsamples, len( self.data.depth[instrument] ) ])

                else:
                    ## If resolution is provided, then we generate models at those resolutions
                    ### Currently, this means that the default resolution at which the model is created.
                    ### We don't know the length of wavelength array in that case, 
                    ### so, let's run generate_forward_models function to generate models at one set of values 
                    ### and then get the length of array from that.
                    for parameter in input_parameters:
                        # Populate the current parameter_values
                        current_parameter_values[parameter] = parameter_values[parameter][idx_samples[0]]
                    self.generate_forward_models(current_parameter_values, rebin=False)
                    output_model_samples = np.zeros([
                            nsamples,
                            len( self.model_spec[instrument]['spectrum'] )
                        ])

                    if return_components:
                        lm_samples = np.zeros([ nsamples, len( self.model_spec[instrument]['spectrum'] ) ])
                        nlm_samples = np.zeros([ nsamples, len( self.model_spec[instrument]['spectrum'] ) ])
                        gp_samples = np.zeros([ nsamples, len( self.model_spec[instrument]['spectrum'] ) ])
                    
                    ## Okay if the model resolution is not the same as the data resolution, then we also need to provide wavelengths
                    output_model_wavelengths = np.zeros( len( self.model_spec[instrument]['spectrum'] ) )
                
                ## Continuum of the 'crosscorr' likelihood
                continuum_samples = np.zeros( output_model_samples.shape ) if instrument in self.continuum_filters else None

                # Now iterate through all samples:
                for i in tqdm(range(len(idx_samples))):
                    # Get parameters for the i-th sample:
                    for parameter in input_parameters:
                        # Populate the current parameter_values
                        current_parameter_values[parameter] = parameter_values[parameter][idx_samples[i]]

                    ## If resolution is specified, i.e., we need models, including GP, at higher resolution.
                    ## TO calculate the GP models at the higher resolution, we still need to calculate the residuals at the data resolution
                    ## Which we can then use to predict the GP model at the higher resolution.
                    if resolution is not None:
                        self.generate_forward_models(current_parameter_values, rebin=True)
                        self.residuals = self.data.depth[instrument] - self.model_spec[instrument]['deterministic']
                    
                    if resolution is None:
                        self.generate_forward_models(current_parameter_values, rebin=True)
                        self.residuals = self.data.depth[instrument] - self.model_spec[instrument]['deterministic']
                        ## No GP: the GP component is zero.
                        gp_model = np.zeros_like(self.model_spec[instrument]['deterministic'])
                        if self.data_dict[instrument]['has_GP']:
                            _, gp_model, _ = self.get_GP_plus_deterministic_model(current_parameter_values, instrument)
                            if return_components:
                                gp_samples[i,:] = gp_model
                    else:
                        self.generate_forward_models(current_parameter_values, rebin=False)
                        self._add_continuum(instrument)
                        output_model_wavelengths = self.model_spec[instrument]['wavelength']
                        ## No GP: the GP component is zero.
                        gp_model = np.zeros_like(self.model_spec[instrument]['deterministic'])
                        ## Now if there is a GP model, we can calculate it at the higher resolution using the residuals
                        if self.data_dict[instrument]['has_GP']:
                            # In this case, we still need to calculate the GP regressor at the higher resolution, we will do this by interpolating the wavelength
                            Xpred = np.interp(output_model_wavelengths, self.data.wavelength[instrument], self.data.GP_regressors[instrument])
                            _, gp_model, _ = self.get_GP_plus_deterministic_model(current_parameter_values, instrument, Xpred=Xpred)
                            if return_components:
                                gp_samples[i,:] = gp_model
                    
                    output_model_samples[i,:] = self.model_spec[instrument]['deterministic'] + gp_model
                    if return_components:
                        lm_samples[i,:] = self.model_spec[instrument]['LM']
                        nlm_samples[i,:] = self.model_spec[instrument]['NLM']
                        if instrument in self.continuum_filters:
                            continuum_samples[i,:] = self.model_spec[instrument]['continuum']
                
                # If return_error is on, return upper and lower sigma (alpha x 100% CI) of the model(s):
                if return_err:
                    m_output_model, u_output_model, l_output_model = np.zeros(output_model_samples.shape[1]),\
                                                                     np.zeros(output_model_samples.shape[1]),\
                                                                     np.zeros(output_model_samples.shape[1])
                    
                    ## Generating quantiles
                    for i in range(output_model_samples.shape[1]):
                        m_output_model[i], u_output_model[i], l_output_model[i] = get_quantiles(output_model_samples[:, i], alpha=alpha)
                else:
                    output_model = np.nanmedian(output_model_samples, axis=0)

                if return_components:
                    components['LM'] = np.nanmedian(lm_samples, axis=0)
                    components['NLM'] = np.nanmedian(nlm_samples, axis=0)
                    components['GP'] = np.nanmedian(gp_samples, axis=0)
                    if instrument in self.continuum_filters:
                        components['continuum'] = np.nanmedian(continuum_samples, axis=0)
                    
            else:
                ## This means that the parameter values are single values. We will generate the model spectrum for those values.
                ## The GP is conditioned on the residuals at the data resolution (as for the samples above).
                if resolution is None or self.data_dict[instrument]['has_GP'] or instrument in self.continuum_filters:
                    self.generate_forward_models(parameter_values, rebin=True)
                    self.residuals = self.data.depth[instrument] - self.model_spec[instrument]['deterministic']
                if resolution is None:
                    gp_model = np.zeros_like(self.model_spec[instrument]['deterministic'])
                    if self.data_dict[instrument]['has_GP']:
                        _, gp_model, _ = self.get_GP_plus_deterministic_model(parameter_values, instrument=instrument)
                else:
                    self.generate_forward_models(parameter_values, rebin=False)
                    self._add_continuum(instrument)
                    output_model_wavelengths = self.model_spec[instrument]['wavelength']
                    gp_model = np.zeros_like(self.model_spec[instrument]['deterministic'])
                    if self.data_dict[instrument]['has_GP']:
                        Xpred = np.interp(output_model_wavelengths, self.data.wavelength[instrument], self.data.GP_regressors[instrument])
                        _, gp_model, _ = self.get_GP_plus_deterministic_model(parameter_values, instrument, Xpred=Xpred)

                output_model = self.model_spec[instrument]['deterministic'] + gp_model
                if return_components:
                    components['LM'] = self.model_spec[instrument]['LM']
                    components['NLM'] = self.model_spec[instrument]['NLM']
                    components['GP'] = gp_model
                    if instrument in self.continuum_filters:
                        components['continuum'] = self.model_spec[instrument]['continuum']

        else:
            ## We will use the posteriors to generate the model spectrum.
            x = self.evaluate_model(instrument=instrument, parameter_values=self.posteriors, all_samples=all_samples, nsamples=nsamples, return_samples=return_samples, resolution=resolution, return_err=return_err, return_components=return_components, alpha=alpha)
            if return_samples:
                if return_err:
                    if resolution is None:
                        if return_components:
                            output_model_samples, m_output_model, u_output_model, l_output_model, components = x
                        else:
                            output_model_samples, m_output_model, u_output_model, l_output_model = x
                    else:
                        if return_components:
                            output_model_samples, m_output_model, u_output_model, l_output_model, output_model_wavelengths, components = x
                        else:
                            output_model_samples, m_output_model, u_output_model, l_output_model, output_model_wavelengths = x
                else:
                    if resolution is None:
                        if return_components:
                            output_model_samples, output_model, components = x
                        else:
                            output_model_samples, output_model = x
                    else:
                        if return_components:
                            output_model_samples, output_model, output_model_wavelengths, components = x
                        else:
                            output_model_samples, output_model, output_model_wavelengths = x
            else:
                if return_err:
                    if resolution is None:
                        if return_components:
                            m_output_model, u_output_model, l_output_model, components = x
                        else:
                            m_output_model, u_output_model, l_output_model = x
                    else:
                        if return_components:
                            m_output_model, u_output_model, l_output_model, output_model_wavelengths, components = x
                        else:
                            m_output_model, u_output_model, l_output_model, output_model_wavelengths = x
                else:
                    if resolution is None:
                        if return_components:
                            output_model, components = x
                        else:
                            output_model = x
                    else:
                        if return_components:
                            output_model, output_model_wavelengths, components = x
                        else:
                            output_model, output_model_wavelengths = x
        
        if return_samples:
            if return_err:
                if resolution is None:
                    if return_components:
                        return output_model_samples, m_output_model, u_output_model, l_output_model, components
                    else:
                        return output_model_samples, m_output_model, u_output_model, l_output_model
                else:
                    if return_components:
                        return output_model_samples, m_output_model, u_output_model, l_output_model, output_model_wavelengths, components
                    else:
                        return output_model_samples, m_output_model, u_output_model, l_output_model, output_model_wavelengths
            else:
                if resolution is None:
                    if return_components:
                        return output_model_samples, output_model, components
                    else:
                        return output_model_samples, output_model
                else:
                    if return_components:
                        return output_model_samples, output_model, output_model_wavelengths, components
                    else:
                        return output_model_samples, output_model, output_model_wavelengths
        else:
            if return_err:
                if resolution is None:
                    if return_components:
                        return m_output_model, u_output_model, l_output_model, components
                    else:
                        return m_output_model, u_output_model, l_output_model
                else:
                    if return_components:
                        return m_output_model, u_output_model, l_output_model, output_model_wavelengths, components
                    else:
                        return m_output_model, u_output_model, l_output_model, output_model_wavelengths
            else:
                if resolution is None:
                    if return_components:
                        return output_model, components
                    else:
                        return output_model
                else:
                    if return_components:
                        return output_model, output_model_wavelengths, components
                    else:
                        return output_model, output_model_wavelengths

    def generate_forward_models(self, parameter_values, rebin):
        ## Okay now we want to generate the forward model for each instrument using the parameter values.
        ## The parameter values will be a dictionary with parameter names as keys and their corresponding values as values.
        ## We will loop through the instruments and generate the model spectrum for each instrument using the SpectralModel class from petitRADTRANS (or the appropriate class for the chosen forward model code).

        self.modelOK = True
        self.invalid_reason = None
        ## Spectra on the model wavelength grid of the groups of instruments sharing one (see _native_spectrum).
        self._native = {}

        ## With composition priors, compute the VMRs once (they are the same for all instruments);
        ## invalid compositions (CLR points outside the floor) are rejected without calling the forward model.
        if not self._set_composition(parameter_values):
            return

        ## code='bear-native': the spectra of all instruments from BeAR's retrieval object.
        if self.native is not None:
            self._bear_native_spectra(parameter_values, rebin)

        for ins in self.instruments:

            ## We do the calculation ONLY is there is temperature profile available for this instrument. Otherwise the spectrum is simply zeros
            if self.data_dict[ins]['temperature_profile'] is not None:

                if self.native is None:
                    self._instrument_spectrum(ins, parameter_values, rebin)

            else:
                ## Okay so temperature profile is None, i.e., no planetary model, but we are still fitting a line or a non-linear func, or a GP func
                ## We may need to access wavelength array in that case, so re-creating it!
                if rebin:
                    self.model_spec[ins]['wavelength'] = np.copy( self.data.wavelength[ins] )
                    self.model_spec[ins]['spectrum'] = np.zeros( len(self.data.wavelength[ins]) )
                else:
                    ## Original high resolution, however, the atmospheric model hasn't run in this case, so we need to define a high-res wavelength grid by ourselves
                    self.model_spec[ins]['wavelength'] = np.linspace( np.min(self.data.wavelength[ins]), np.max(self.data.wavelength[ins]), 1000 )
                    self.model_spec[ins]['spectrum'] = np.zeros( 1000 )

            ## Line scale ('crosscorr' likelihood with a linescale prior): multiplies the atmospheric spectrum.
            if ins in self.linescale_names:
                self.model_spec[ins]['spectrum'] = parameter_values[self.linescale_names[ins]] * self.model_spec[ins]['spectrum']

            # We will ensure that offset and sigma_w parameters exist for this instrument, setting them to 0 if they are not provided.
            if 'offset_' + ins not in parameter_values.keys():
                parameter_values['offset_' + ins ] = 0.0
            if 'sigma_w_' + ins not in parameter_values.keys():
                parameter_values['sigma_w_' + ins ] = 0.0
            
            self.model_spec[ins]['deterministic'] = self.model_spec[ins]['spectrum'] + parameter_values['offset_' + ins ]

            ## Checking if the instrument has a linear model (LM); and if it has, adding it to the deterministic model
            if self.data_dict[ins]['has_LM']:
                ## model_spec['LM'] is the sum over all linear regressors
                self.model_spec[ins]['LM'] = np.zeros( len(self.model_spec[ins]['wavelength']) )
                for j in range( self.data.LM_regressors[ins].shape[1] ):
                    regressor = self.data.LM_regressors[ins][:, j]
                    if not rebin:
                        ## No re-binning; i.e., the spectrum is at the original resolution, i.e., the linear regressors need to match this resolution
                        ## We will interpolate the linear regressor to match the original resolution of the spectrum
                        regressor = np.interp(self.model_spec[ins]['wavelength'], self.data.wavelength[ins], regressor)
                    self.model_spec[ins]['LM'] = self.model_spec[ins]['LM'] + parameter_values['theta' + str(j) + self.lm_inames[str(j) + ins]] * regressor
                self.model_spec[ins]['deterministic'] = self.model_spec[ins]['deterministic'] + self.model_spec[ins]['LM']

            ## Checking if the instrument has a non-linear model (NLM); and if it has, adding it to the deterministic model
            if self.data_dict[ins]['has_NLM']:
                ### Same as above for rebinning
                if rebin:
                    self.model_spec[ins]['NLM'] = self.data.NLM[ins]['function'](self.data.NLM[ins]['regressors'], parameter_values)
                else:
                    self.model_spec[ins]['NLM'] = self.data.NLM[ins]['function'](np.interp(self.model_spec[ins]['wavelength'], self.data.wavelength[ins], self.data.NLM[ins]['regressors']), parameter_values)
                self.model_spec[ins]['deterministic'] += self.model_spec[ins]['NLM']

            ## 'crosscorr' likelihood: the best-fitting continuum of data - model is part of the model, so that the residuals
            ## are those of the filtered spectra. It is fitted at the data wavelengths; without rebinning, the model has no
            ## continuum (evaluate_model adds that of the binned model, see _add_continuum).
            if ins in self.continuum_filters:
                if rebin:
                    continuum = self.continuum_filters[ins]
                    self.continuum_coefficients[ins] = continuum.coefficients(self.data.depth[ins] - self.model_spec[ins]['deterministic'])
                    self.model_spec[ins]['continuum'] = continuum.continuum(self.continuum_coefficients[ins])
                    self.model_spec[ins]['deterministic'] = self.model_spec[ins]['deterministic'] + self.model_spec[ins]['continuum']
                else:
                    self.model_spec[ins]['continuum'] = np.zeros( len(self.model_spec[ins]['wavelength']) )

            if 'FORWARD' not in self.data.mode.keys():
                self.model_spec[ins]['variances'] = self.data.depth_err[ins] ** 2 + parameter_values['sigma_w_' + ins ] ** 2


    def generate_highres_models(self, parameter_values=None):
        """High-resolution models of all high-resolution data sets, {ins: dict} (see highres_model.HighResModel.generate), for the
        parameter values (default: the posterior medians after a fit). Stellar contamination is not included."""
        if not self.data.highres_models:
            raise ValueError('There are no high-resolution data (highres).')
        if parameter_values is None:
            if self.posteriors is None:
                raise ValueError('generate_highres_models needs the parameter values.')
            parameter_values = self.median_posterior_samples
        parameter_values = self._highres_values(parameter_values)
        return { ins: self.data.highres_models[ins].generate(*spectrum[:2], star_flux=spectrum[2], **self.data.highres_parameters(ins, parameter_values))
                 for ins, spectrum in self.highres_spectra(parameter_values).items() }

    def _highres_values(self, parameter_values):
        ## Internal names, and the fixed parameters
        fixed = { name: prior['hyperparameters'] for name, prior in self.priors.items() if prior['distribution'].lower() == 'fixed' }
        return {**fixed, **self.internal_parameter_names(parameter_values)}

    def highres_spectra(self, parameter_values, species=None):
        """Spectra of the planet for the high-resolution data sets, before any convolution or shift: {ins: (wavelength [micron], depth [ppm],
        stellar flux (occultations) or None)}. species: keep only the lines of these species, e.g. ['H2O'] (the others get a mixing
        ratio of 1e-12; only with free chemistry, i.e. line-<species> or line-log<species> priors)."""
        parameter_values = self._highres_values(parameter_values)
        if species is not None:
            if self.data.chemistry != 'free' or self.composition is not None:
                raise NotImplementedError('Spectra of single species need free chemistry with line-<species> or line-log<species> priors.')
            species, found = [species] if isinstance(species, str) else list(species), set()
            for name in parameter_values:
                if name.startswith('line-'):
                    base, log = name[5:].split('_')[0], name.startswith('line-log')
                    base = base[3:] if log else base
                    if base in species:
                        found.add(base)
                    else:
                        parameter_values[name] = -12. if log else 1e-12
            if set(species) - found:
                raise ValueError(f'There are no line- priors of {", ".join(sorted(set(species) - found))}.')
        self.modelOK, self.invalid_reason, self._native = True, None, {}
        self._set_composition(parameter_values)
        out = {}
        for ins in self.data.highres_models:
            out[ins] = self._highres_spectrum(ins, parameter_values)
            if out[ins] is None:
                raise ValueError(f'Invalid forward model: {self.invalid_reason or "the model could not be computed"}.')
        return out

    def _highres_spectrum(self, ins, parameter_values):
        ## Spectrum of the high-resolution data set ins, before any convolution: (wavelength [micron], depth [ppm], stellar
        ## flux (occultations) or None), or None for an invalid model. In fits, it is the data set's part of the spectrum of
        ## its group (see load._spectrum_groups); forward runs have one spectrum.
        group = ins if ins in self.data.highres_instruments else 'FORWARD'
        if self.native is not None:
            ## code='bear-native' (_native has the whole spectrum of BeAR's object for high-resolution data)
            if self.modelOK and 'highres' not in self._native:
                _, spectrum, reason = self.native.highres_object.model(parameter_values, high_resolution=True)
                if spectrum is None:
                    self._set_invalid(reason)
                self._native['highres'] = spectrum
            if not self.modelOK:
                return None
            return self.native.highres_object.highres_part(group, parameter_values, self._native['highres'])
        leader = self.data.spectrum_group[group]
        if self.modelOK and leader not in self._native:
            self._native[leader] = self._native_spectrum(leader, parameter_values)
        if not self.modelOK:
            return None
        native, dd = self._native[leader], self.data_dict[group]
        part = slice(np.searchsorted(native['wavelength'], dd['wav_min'], side='left'),
                     np.searchsorted(native['wavelength'], dd['wav_max'], side='right'))
        value, star_flux = native['value'][part], native.get('star_flux', None)
        if self.data.code == 'petit':
            value = value * 1e6 if star_flux is not None else ( value / native['rst_cm'] )**2 * 1e6
        return native['wavelength'][part], value, None if star_flux is None else star_flux[part]

    def highres_loglikelihood(self, parameter_values):
        """Log-likelihood of each high-resolution data set, {ins: value} (see highres_model), or None for an invalid model. Call
        generate_forward_models with the same parameter values first."""
        out = {}
        for ins in self.data.highres_instruments:
            spectrum = self._highres_spectrum(ins, parameter_values)
            if spectrum is None:
                return None
            out[ins] = self.data.highres_models[ins].loglike(*spectrum[:2], star_flux=spectrum[2],
                                                             **self.data.highres_parameters(ins, parameter_values))
        return out

    def _add_continuum(self, ins):
        ## 'crosscorr' likelihood: add the continuum of the last binned model to the current model of instrument ins, which
        ## was computed at the model wavelengths (rebin=False) for the same parameters.
        if ins in self.continuum_filters:
            self.model_spec[ins]['continuum'] = self.continuum_filters[ins].continuum(self.continuum_coefficients[ins],
                                                                                      self.model_spec[ins]['wavelength'])
            self.model_spec[ins]['deterministic'] = self.model_spec[ins]['deterministic'] + self.model_spec[ins]['continuum']

    def _bear_native_spectra(self, parameter_values, rebin):
        ## code='bear-native': spectra (model_spec[ins]['wavelength'], ['spectrum']) of all instruments from BeAR's
        ## retrieval object; with rebin, BeAR's binned spectra (at the data wavelengths), otherwise the instrument's part
        ## of BeAR's model grid (see native_indices).
        self._native_parameters = dict(parameter_values)
        highres_too = self.data.highres_instruments and self.native.highres_object is self.native
        if not self.native.instruments and not highres_too:
            return                          # only high-resolution data, with BeAR's likelihood
        spectra, high, reason = self.native.model(parameter_values, high_resolution=not rebin or bool(highres_too))
        if highres_too and high is not None:
            self._native['highres'] = high  # (for _highres_spectrum)
        if spectra is None:
            self._set_invalid(reason)
            for ins in self.native.instruments:
                self._invalid_model_spectrum(ins)
            return
        for ins in self.native.instruments:
            if rebin:
                wavelength, spectrum = np.copy(self.data.wavelength[ins]), spectra[ins]
            else:
                grid = self.native.grid_wavelengths
                part = bear_native.grid_slice(grid, self.data_dict[ins]['wav_min'], self.data_dict[ins]['wav_max'])
                self._native_slices[ins] = part
                wavelength, spectrum = grid[part], high[part]
            self.model_spec[ins]['wavelength'] = wavelength
            self.model_spec[ins]['spectrum'] = spectrum

    def _bear_native_atmosphere(self, parameter_values):
        ## code='bear-native': BeAR's atmosphere (the same for all instruments) at its levels (see get_atmosphere), or
        ## None. The mean molar mass is that of the returned species: exact with free chemistry, while FastChem's full
        ## network has more species than BeAR's.
        species = set(self.data_dict[self.native.leader]['line_species']) | set(self.data.rayleigh_species) | {'H2', 'He'}
        if self.data.chemistry != 'free':
            species |= set(bu.BEAR_SPECIES)
        species = sorted(species)
        atmosphere = self.native.atmosphere(parameter_values, species)
        if atmosphere is not None:
            atmosphere['mmw'] = sum(atmosphere['vmr'][sp] * bu.species_molar_mass(sp) for sp in species)
        return atmosphere

    def native_loglike(self, parameter_values):
        ## code='bear-native' with bear_settings['likelihood'] = 'bear': BeAR's log-likelihood, or None (invalid model).
        return self.native.loglike(parameter_values)

    def _native_spectrum(self, leader, parameter_values):
        ## Spectrum on the model wavelength grid of the group of instruments whose model is that of instrument leader
        ## (see load._spectrum_groups), computed once per model evaluation. Returns a dict with 'wavelength' (micron,
        ## ascending), 'value' (pRT: transit radius [cm] or Fp/Fs; BeAR: transit or occultation depth [ppm]),
        ## 'segments' (contiguous parts of the grid), 'rst_cm', and 'star_flux' (occultations), or None for an invalid
        ## model (modelOK is then False).
        rst_cm = self._set_model_parameters(leader, parameter_values)
        if not self.modelOK:
            return None
        dd = self.data_dict[leader]
        emission = not dd['petitTrans']
        if self.data.code == 'petit':
            ## pRT without convolution and rebinning (done per instrument in _instrument_spectrum, with pRT's functions
            ## and in pRT's order); occultations are scaled to Fp/Fs by pRT.
            if emission:
                forward = self._prt_spectrum(leader, mode='emission', rebin=False, convolve=False, scale=True)
            else:
                forward = self._prt_spectrum(leader, mode='transmission', rebin=False, convolve=False)
            if forward is None:
                return None
            wavelength = np.ravel(forward[0][0]) * 1e4                    # cm -> micron
            native = {'wavelength': wavelength, 'value': np.ravel(forward[1][0]), 'rst_cm': rst_cm,
                      'segments': [(wavelength[0], wavelength[-1])]}
            if emission:
                native['star_flux'] = np.ravel(self.models[leader].model_parameters['star_observed_spectrum'])
        elif self.data.code == 'bear':
            forward = self._prt_spectrum(leader, convolve=False)
            if forward is None:
                return None
            native = {'wavelength': forward[0], 'value': forward[1], 'rst_cm': rst_cm,
                      'segments': self.models[leader].wavelength_segments}
            if emission:
                native['star_flux'] = self.models[leader].star_flux
        else:
            raise NotImplementedError(f"Unsupported code: {self.data.code}")
        if 'convolve_resolving_power' in self.models[leader].model_parameters:
            del self.models[leader].model_parameters['convolve_resolving_power']
        return native

    def native_indices(self, ins):
        """Indices (slice) of instrument ins in the model wavelength grid of its group's spectrum (the points between
        its wav_min and wav_max), set by the last model evaluation."""
        return self._native_slices[ins]

    def _instrument_spectrum(self, ins, parameter_values, rebin):
        ## Spectrum of instrument ins (model_spec[ins]['wavelength'], ['spectrum']) from the spectrum of its group: the
        ## instrument's part of it, convolved to its resolving power (if convolve), multiplied by the stellar
        ## contamination factor (transmission), and, with rebin, binned to the data (pRT's rebinning, or the band
        ## integration over the data bins; BeAR models are always band-integrated).
        dd = self.data_dict[ins]
        leader = self.data.spectrum_group[ins]
        transmission = dd['petitTrans']
        petit = self.data.code == 'petit'

        tls_parameters = None
        if self.modelOK and transmission and dd['stellar_contamination']:
            tls_parameters = self._stellar_contamination_parameters(ins, parameter_values)
        if self.modelOK and leader not in self._native:
            self._native[leader] = self._native_spectrum(leader, parameter_values)
        native = self._native.get(leader, None) if self.modelOK else None
        if native is None:
            self._invalid_model_spectrum(ins)
            return
        if self.data.chemistry != 'free' and leader in self.chemistry_profiles:
            self.chemistry_profiles[ins] = self.chemistry_profiles[leader]

        ## The instrument's part of the grid (and, for the convolution, a margin of 5 resolution elements within the
        ## contiguous part of the grid that contains it).
        wavelength, value = native['wavelength'], native['value']
        lo, hi = dd['wav_min'], dd['wav_max']
        i0, i1 = np.searchsorted(wavelength, lo, side='left'), np.searchsorted(wavelength, hi, side='right')
        if not petit:
            ## BeAR's grid of a range includes the grid points closest to its edges (also just outside of it).
            if i0 > 0 and abs(wavelength[i0 - 1] - lo) < abs(wavelength[min(i0, wavelength.size - 1)] - lo):
                i0 -= 1
            if i1 < wavelength.size and abs(wavelength[i1] - hi) < abs(wavelength[i1 - 1] - hi):
                i1 += 1
        if i1 - i0 < 2:
            raise ValueError(f'The model wavelength grid has fewer than two points in the range of instrument {ins} '
                             f'({lo}-{hi} micron).')
        self._native_slices[ins] = slice(i0, i1)
        star_flux = None if transmission else native['star_flux']
        in_ppm = not petit          # BeAR gives the depth in ppm; pRT the transit radius or the scaled planet flux
        if not ( self.convolve and ins in self._fwhm ):
            value = value[i0:i1]
            if star_flux is not None:
                star_flux = star_flux[i0:i1]
        else:
            ## Convolution with the instrument's Gaussian profile (FWHM = lambda / R, or interpolated between the data
            ## points, see _set_convolution), of the transit depth (pRT's radius is converted first: the depth, not
            ## the radius, is linear in the observed flux) or, for occultations, of the planet's and the star's fluxes
            ## (as the instrument and BeAR do; not their ratio: the planet flux is proportional to depth x stellar
            ## flux).
            if petit:
                value = ( value / native['rst_cm'] )**2 * 1e6 if transmission else value * 1e6
                in_ppm = True
            centre = 0.5 * ( lo + hi )
            segment = next(( a, b ) for a, b in native['segments'] if a <= centre <= b) \
                if any(a <= centre <= b for a, b in native['segments']) else ( wavelength[0], wavelength[-1] )
            conv = self._convolution(ins, wavelength, i0, i1, segment)
            j0, j1 = conv['j0'], conv['j1']
            if rebin and ( not petit or dd['band_integrate'] ) and tls_parameters is None:
                ## Convolution and band integration as one sparse matrix (built once).
                kernel = self.get_band_kernel(ins, wavelength[i0:i1])
                if transmission:
                    spectrum = self._convolved_kernel(conv, kernel, 'normalised') @ value[j0:j1]
                else:
                    K = self._convolved_kernel(conv, kernel, 'kernel')
                    spectrum = ( K @ ( value[j0:j1] * star_flux[j0:j1] ) ) / ( K @ star_flux[j0:j1] )
                self.model_spec[ins]['wavelength'] = np.copy(self.data.wavelength[ins])
                self.model_spec[ins]['spectrum'] = spectrum
                return
            if star_flux is None:
                value = self._apply_convolution(conv, value[j0:j1])
            else:
                planet = self._apply_convolution(conv, value[j0:j1] * star_flux[j0:j1])
                star_flux = self._apply_convolution(conv, star_flux[j0:j1])
                value = planet / star_flux
        wavelength = wavelength[i0:i1]

        ## pRT rebins the spectroscopic data that are not band-integrated (response function, photometry, or stellar
        ## weighting); these are band-integrated below, as all BeAR spectra.
        band_integrate = rebin and ( not petit or dd['band_integrate'] )
        if petit and rebin and not dd['band_integrate']:
            _, value = SpectralModel.rebin_spectrum(input_wavelengths=wavelength * 1e-4, input_spectrum=value,
                                                    rebinned_wavelengths=np.asarray(self.data.wavelength[ins], dtype=float) * 1e-4)
            value = np.ravel(value)
            wavelength = np.copy(self.data.wavelength[ins])

        if transmission:
            ## pRT gives the transit radius; BeAR the transit depth (ppm)
            spectrum = value if in_ppm else ( value / native['rst_cm'] )**2 * 1e6
            if tls_parameters is not None:
                ## Transit light source effect, before the band integration.
                epsilon = self.stellar_contamination.factor(wavelength, **tls_parameters)
                self.model_spec[ins]['stellar_contamination'] = {'wavelength': np.copy(wavelength), 'epsilon': epsilon}
                spectrum = spectrum * epsilon
            if band_integrate:
                kernel = self.get_band_kernel(ins, wavelength)
                spectrum = kernel['normalised'] @ spectrum
                wavelength = np.copy(self.data.wavelength[ins])
        else:
            spectrum = value if in_ppm else value * 1e6
            if band_integrate:
                ## Band-integrated planet flux / band-integrated stellar flux (as in BeAR).
                kernel = self.get_band_kernel(ins, wavelength)
                spectrum = ( kernel['kernel'] @ ( spectrum * star_flux ) ) / ( kernel['kernel'] @ star_flux )
                wavelength = np.copy(self.data.wavelength[ins])

        self.model_spec[ins]['wavelength'] = wavelength
        self.model_spec[ins]['spectrum'] = spectrum

    def _set_invalid(self, reason):
        ## Mark the current model as invalid (the likelihood rejects it); the reason is reported by forward runs.
        self.modelOK = False
        if getattr(self, 'invalid_reason', None) is None:
            self.invalid_reason = reason

    def _invalid_model_spectrum(self, ins):
        ## Placeholder spectrum of an invalid model at the data wavelengths (fits reject it through modelOK). Forward runs
        ## have no data wavelengths and need the spectrum itself, so they raise an error with the reason instead.
        if self.data.wavelength is None:
            raise ValueError(f'Invalid model for instrument {ins}: '
                             f'{getattr(self, "invalid_reason", None) or "the model could not be computed"}.')
        self.model_spec[ins]['wavelength'], self.model_spec[ins]['spectrum'] = np.copy(self.data.wavelength[ins]), np.ones(len(self.data.wavelength[ins]))

    def _set_composition(self, parameter_values):
        ## With composition priors, compute the VMRs (the same for all instruments). Returns False (and sets modelOK to
        ## False) for an invalid composition; always True without composition priors.
        if self.composition is None:
            return True
        theta = composition.theta_from_parameters(parameter_values, self.composition)
        X, valid = composition.params_to_vmr(theta, self.composition)
        if not valid:
            self._set_invalid('the composition parameters give abundances outside the allowed range (below the '
                              'abundance floor of the composition priors)')
            return False
        self.composition_vmr = { sp: float(x) for sp, x in X.items() }
        return True

    def _stellar_contamination_parameters(self, ins, parameter_values):
        ## Stellar contamination parameters of instrument ins (arguments of StellarContamination.factor). Returns None
        ## (and sets modelOK to False) if they are invalid (e.g., temperatures outside the PHOENIX table).
        def value(name):
            suffix = self.tls_inames[name].get(ins, None)
            return None if suffix is None else float(parameter_values[name + suffix])

        T_phot = value('Tphot')
        parameters = {'T_phot': float(self.data.star_effective_temperature) if T_phot is None else T_phot}
        if self.data_dict[ins]['spots']:
            parameters['f_spot'], parameters['T_spot'] = value('fspot'), value('Tspot')
        if self.data_dict[ins]['faculae']:
            parameters['f_fac'], parameters['T_fac'] = value('ffac'), value('Tfac')

        reason = self.stellar_contamination.check(**parameters)
        if reason is not None:
            self._set_invalid(f'invalid stellar contamination parameters for instrument {ins} ({reason})')
            return None
        return parameters

    def get_atmosphere(self, parameter_values, instrument=None):
        ## Atmospheric structure of the model for the given parameter values, computed without radiative transfer (only the
        ## temperature profile and the chemistry): {'pressures' [bar], 'temperatures' [K], 'vmr': {species: VMR},
        ## 'mmw': mean molar mass [amu]}, all arrays over the pressure layers (ascending pressures). Works for free,
        ## composition, and equilibrium chemistry. Returns a dict over the modelled instruments (or the profiles of
        ## instrument); the entry is None for an invalid model (e.g., invalid abundances or chemistry).
        parameter_values = self.internal_parameter_names(dict(parameter_values))
        instruments = self.instruments + self.data.highres_instruments if instrument is None else [instrument]
        instruments = [ins for ins in instruments if self.data_dict[ins]['temperature_profile'] is not None]
        self.modelOK = True
        self.invalid_reason = None
        out = { ins: None for ins in instruments }
        if self.native is not None:
            atmosphere = self._bear_native_atmosphere(parameter_values) if instruments else None
            out = { ins: atmosphere for ins in instruments }
            self.modelOK = all(value is not None for value in out.values())
            return out if instrument is None else out.get(instrument, None)
        if self._set_composition(parameter_values):
            for ins in instruments:
                self.modelOK = True
                self._set_model_parameters(ins, parameter_values)
                if not self.modelOK:
                    continue
                try:
                    with warnings.catch_warnings():
                        warnings.filterwarnings('ignore', message='the sum of mass mixing ratios')
                        self.models[ins].update_spectral_calculation_parameters(**self.models[ins].model_parameters)
                except chem.ChemistryError:
                    continue
                out[ins] = self.current_atmosphere(ins)
        self.modelOK = all(value is not None for value in out.values())
        return out if instrument is None else out.get(instrument, None)

    def current_atmosphere(self, ins):
        ## Atmospheric structure (see get_atmosphere) of the last model computed for instrument ins.
        if self.native is not None:
            return self._bear_native_atmosphere(self._native_parameters)
        m = self.models[ins]
        if self.data.code == 'bear':
            return m.atmosphere()
        pressures = np.asarray(m.pressures, dtype=float) * 1e-6       # cgs -> bar
        ones = np.ones(pressures.size)
        mmw = ones * np.ravel(m.mean_molar_masses)
        if not hasattr(self, '_molar_masses'):
            self._molar_masses = {}
        vmr = {}
        for name, w in m.mass_fractions.items():
            base = chem.species_basename(name)
            if base in vmr:
                continue
            if base not in self._molar_masses:
                self._molar_masses[base] = chem.molar_mass(base)
            vmr[base] = ones * np.ravel(w) * mmw / self._molar_masses[base]
        return {'pressures': pressures, 'temperatures': ones * np.ravel(m.temperatures), 'vmr': vmr, 'mmw': mmw}

    def gray_cloud_deck(self, ins, parameter_values):
        ## Finite gray deck of instrument ins: (top [bar], bottom [bar], total vertical optical depth), or None for an
        ## opaque deck (no tauc prior) or no deck. Marks the model invalid (and returns None) for invalid parameters.
        dd = self.data_dict[ins]
        if not ( dd['gray_cloud'] and dd['cloud_tau'] ):
            return None
        ctp = float(parameter_values['ctp' + self.ctp_inames[ins]])
        tauc = float(parameter_values['tauc' + self.tauc_inames[ins]])
        cbp = float(parameter_values['cbp' + self.cbp_inames[ins]]) if dd['cloud_bottom'] == 'cbp' else None
        cth = float(parameter_values['cth' + self.cth_inames[ins]]) if dd['cloud_bottom'] == 'cth' else None
        reason = clouds.check_cloud(ctp, tauc, cbp=cbp, cth=cth)
        if reason is not None:
            self._set_invalid(reason)
            return None
        return ctp, clouds.cloud_bottom_pressure(ctp, cbp=cbp, cth=cth), tauc

    def _set_model_parameters(self, ins, parameter_values):
        ## Set the pRT model parameters of instrument ins (abundances, planet, clouds, temperature profile) from the
        ## parameter values; sets modelOK to False for invalid free abundances. Returns the stellar radius in cm.
        if self.data.chemistry == 'free':
            self.set_abundances(ins=ins, parameter_values=parameter_values)
        else:
            self.set_equilibrium_chemistry(ins=ins, parameter_values=parameter_values)

        ## Setting up other planetary parameters
        ### Calculating and extracting the stellar radius in cm
        rst = parameter_values['rst']
        rst_cm = ( rst * u.R_sun ).to(u.cm).value

        rp = ( parameter_values['rprs'] * rst * u.R_sun ).to(u.cm).value
        self.models[ins].model_parameters['planet_radius'] = rp

        ### Either mass or surface gravity must be provided.
        if self.data_dict['mass_fit']:
            mp = parameter_values['mp'] * u.M_earth
            #self.models[ins].model_parameters['planet_mass'] = mp.to(u.g).value
            # Converting the mass to surface gravity using the radius:
            g = ( con.G * mp / ( rp * u.cm )**2 ).to(u.cm / u.s**2).value
            self.models[ins].model_parameters['reference_gravity'] = g
        else:
            self.models[ins].model_parameters['reference_gravity'] = parameter_values['surfgrav']

        ## Reference pressure
        self.models[ins].model_parameters['reference_pressure'] = parameter_values['refP']

        ## (The convolution to the instrument's resolving power is done per instrument, see _instrument_spectrum.)

        ## Gray cloud deck: opaque below ctp, or finite (tauc; see clouds.py)
        if self.data_dict[ins]['gray_cloud']:
            deck = self.gray_cloud_deck(ins, parameter_values)
            if not self.data_dict[ins]['cloud_tau']:
                self.models[ins].model_parameters['opaque_cloud_top_pressure'] = parameter_values['ctp' + self.ctp_inames[ins]]
            elif deck is None:
                pass                                    # invalid deck parameters: the model is marked invalid
            elif self.data.code == 'bear':
                self.models[ins].model_parameters['opaque_cloud_top_pressure'] = None
                self.models[ins].model_parameters['gray_cloud'] = deck
            else:
                self.models[ins].model_parameters['opaque_cloud_top_pressure'] = None
                self.models[ins].model_parameters['additional_absorption_opacities_function'] = \
                    clouds.GrayCloudOpacity(*deck, gravity=self.models[ins].model_parameters['reference_gravity'])

        ## Setting the parameters for haze factor
        if self.data_dict[ins]['haze']:
            self.models[ins].model_parameters['haze_factor'] = parameter_values['hazefac' + self.haze_inames[ins]]

        ## Let's check the sum of the abundances of all species (it should ideally be 1)
        ## In case there are filling species, we do not calculate the absolute abundances of the filling species, but rather, their ratio.
        ## So in that case, we need to check that the sum of the non-filling species' abundances is less than or equal to 1
        ## With composition priors, the abundances sum to 1 by construction, so no check is needed.
        ## Free chemistry only: equilibrium chemistry gives abundances summing to 1 by construction.
        ## (BeAR: the line species' VMRs, without the filling species.)
        abundance_key = 'imposed_vmr' if self.data.code == 'bear' else 'imposed_mass_fractions'
        if self.data.chemistry != 'free':
            pass
        elif self.composition is None and len(self.data_dict[ins]['filling_species']) == 0:
            ## That means there no filling species, so the sum of all species' abundances should ideally be 1
            total_abundance = np.sum([ self.models[ins].model_parameters[abundance_key][key] for key in self.models[ins].model_parameters[abundance_key].keys() ])
            if not np.isclose(total_abundance, 1.0):
                print(f"Total abundance of all species should ideally be 1, but got {total_abundance}")
                self._set_invalid(f'without filling species, the abundances of all species must sum to 1, but they sum '
                                  f'to {total_abundance}')
        elif self.composition is None:
            ## There are filling species, so the sum of the non-filling species' abundances should be less than or equal to 1
            if self.data.code == 'bear':
                total_abundance = self._bear_line_vmr_total
            else:
                total_abundance = np.sum([ self.models[ins].model_parameters[abundance_key][key] for key in self.models[ins].model_parameters[abundance_key].keys() ])
            if total_abundance > 1.0:
                print(f"Total abundance of non-filling species should be less than or equal to 1, but got {total_abundance}")
                self._set_invalid(f'the abundances of the non-filling species must sum to <= 1, but they sum to '
                                  f'{total_abundance}')

        ## ------ Setting the temperature profile parameters
        if self.data_dict[ins]['temperature_profile'] == 'isothermal':
            self.models[ins].model_parameters['T_iso'] = parameter_values['isotemp' + self.tp_inames[ins] ]

        elif self.data_dict[ins]['temperature_profile'] == 'isosurf':
            self.models[ins].model_parameters['T_atm'] = parameter_values['Tatm' + self.tp_inames[ins] ]
            self.models[ins].model_parameters['T_surf'] = parameter_values['Tsurf' + self.tp_inames[ins] ]

        elif self.data_dict[ins]['temperature_profile'] == 'guillot':
            self.models[ins].model_parameters['T_int'] = parameter_values['Tint' + self.tp_inames[ins] ]
            self.models[ins].model_parameters['T_eq'] = parameter_values['Teq' + self.tp_inames[ins] ]
            self.models[ins].model_parameters['kappa_IR'] = parameter_values['kappaIR' + self.tp_inames[ins] ]
            self.models[ins].model_parameters['g'] = parameter_values['gamma' + self.tp_inames[ins] ]

            if self.data_dict['mass_fit']:
                self.models[ins].model_parameters['surf_grav'] = g
            else:
                self.models[ins].model_parameters['surf_grav'] = parameter_values['surfgrav']

        elif self.data_dict[ins]['temperature_profile'] == 'madhu':
            self.models[ins].model_parameters['a1'] = parameter_values['a1' + self.tp_inames[ins] ]
            self.models[ins].model_parameters['a2'] = parameter_values['a2' + self.tp_inames[ins] ]
            self.models[ins].model_parameters['log10P1'] = parameter_values['log10P1' + self.tp_inames[ins] ]
            self.models[ins].model_parameters['log10P2'] = parameter_values['log10P2' + self.tp_inames[ins] ]
            self.models[ins].model_parameters['log10P3'] = parameter_values['log10P3' + self.tp_inames[ins] ]
            self.models[ins].model_parameters['Tref'] = parameter_values['Tref' + self.tp_inames[ins] ]

            try:
                self.models[ins].model_parameters['b1'] = parameter_values['b1' + self.tp_inames[ins] ]
            except:
                self.models[ins].model_parameters['b1'] = 0.5

            try:
                self.models[ins].model_parameters['b2'] = parameter_values['b2' + self.tp_inames[ins] ]
            except:
                self.models[ins].model_parameters['b2'] = 0.5

            ## Pressure (log10 bar) at which T = Tref: optional log10Pset prior, 10 bar by default.
            self.models[ins].model_parameters['log10Pset'] = parameter_values.get('log10Pset' + self.tp_inames[ins],
                                                                                  MADHU_SEAGER_LOG10PSET)

        elif self.data_dict[ins]['temperature_profile'] == 'powerlaw':
            self.models[ins].model_parameters['T0'] = parameter_values['T0' + self.tp_inames[ins] ]
            self.models[ins].model_parameters['alpha'] = parameter_values['alpha' + self.tp_inames[ins] ]

        elif self.data_dict[ins]['temperature_profile'] == 'tgrad':
            self.models[ins].model_parameters['Tbottom'] = parameter_values['Tbottom' + self.tp_inames[ins] ]
            self.models[ins].model_parameters['Ptop'] = parameter_values['Ptop' + self.tp_inames[ins] ]
            ## Let's create an array to save all gradiets (doesn't matter how many)
            tgradients = []
            for param in parameter_values:
                if param.startswith('Tgrad'):
                    tgradients.append(parameter_values[param])
            self.models[ins].model_parameters['gradients'] = np.array(tgradients)

        elif self.data_dict[ins]['temperature_profile'] == 'tcs':
            tcs_values = []
            for param in parameter_values:
                if param.startswith('Tcs'):
                    tcs_values.append(parameter_values[param])
            self.models[ins].model_parameters['T_points'] = np.array(tcs_values)

        elif self.data_dict[ins]['temperature_profile'] == 'tls':
            tls_values = []
            for param in parameter_values:
                if param.startswith('Tls'):
                    tls_values.append(parameter_values[param])
            self.models[ins].model_parameters['T_points'] = np.array(tls_values)

        if self.data.code == 'bear':
            ## BeAR needs the stellar radius for both transmission and occultation spectra.
            self.models[ins].model_parameters['star_radius'] = rst_cm

        elif self.data_dict[ins]['petitEmiss']:
            ## We need some more parameters to calculate the emission spectrum
            self.models[ins].model_parameters['star_radius'] = rst_cm
            self.models[ins].model_parameters['system_distance'] = ( 1 * u.pc ).to(u.cm).value
            self.models[ins].model_parameters['is_around_star'] = True
            self.models[ins].model_parameters['is_observed'] = True
            self.models[ins].model_parameters['orbit_semi_major_axis'] = ( 0.01 * u.au ).to(u.cm).value

        return rst_cm

    def _prt_spectrum(self, ins, **kwargs):
        ## pRT (or BeAR) spectrum of instrument ins; returns None (and sets modelOK to False) if the chemistry cannot be computed.
        try:
            with warnings.catch_warnings():
                if self.composition is not None:
                    ## All species are imposed with mass fractions summing to 1; pRT warns about sums < 1 at the 1e-16 level.
                    warnings.filterwarnings('ignore', message='the sum of mass mixing ratios')
                result = self.models[ins].calculate_spectrum(**kwargs)
        except chem.ChemistryError as error:
            if self.data.verbose:
                print(f'Invalid chemistry for instrument {ins}: {error}')
            self._set_invalid(f'invalid chemistry ({error})')
            return None
        except bear_model.BeARModelError as error:
            if self.data.verbose:
                print(f'Invalid BeAR model for instrument {ins}: {error}')
            self._set_invalid(f'invalid model ({error})')
            return None
        if self.data.chemistry != 'free':
            self.chemistry_profiles[ins] = self.data.chemistry_adapters[ins].last
        return result

    def set_equilibrium_chemistry(self, ins, parameter_values):
        ## Parameters of the equilibrium chemistry (computed inside pRT, see chemistry.py); line-* priors give the
        ## free species of hybrid chemistry (VMRs if petit_vmr, otherwise mass fractions).
        free = {}
        for ls in self.data_dict[ins]['free_line_species']:
            free[ chem.species_basename(ls) ] = self.line_abundance(ins, ls, parameter_values)
        quench = self.chem_inames['logPquench'].get(ins, None)
        self.models[ins].model_parameters['chatak_chemistry_parameters'] = {
            'logZ': parameter_values['logZ' + self.chem_inames['logZ'][ins]],
            'CtoO': parameter_values['CtoO' + self.chem_inames['CtoO'][ins]],
            'logPquench': parameter_values['logPquench' + quench] if quench is not None else None,
            ## Element ratios that apply to this instrument (the others keep their logZ-scaled solar values).
            'ratios': { name: parameter_values[name + self.chem_inames[name][ins]]
                        for name in self.data.element_ratios if ins in self.chem_inames[name] } or None,
            'free': free if len(free) > 0 else None,
            'free_is_vmr': bool(self.data.petit_vmr),
        }

    def get_chemistry_profiles(self, parameter_values, instrument=None):
        ## Abundance profiles (pressures [bar], temperatures [K], VMRs, mean molar mass) of the model for the given
        ## parameter values (equilibrium chemistry only).
        if self.data.chemistry == 'free':
            raise ValueError('Chemistry profiles are only available with equilibrium chemistry.')
        self.generate_forward_models(self.internal_parameter_names(dict(parameter_values)), rebin=False)
        if instrument is None:
            return dict(self.chemistry_profiles)
        return self.chemistry_profiles.get(instrument, None)

    def line_abundance(self, ins, ls, parameter_values):
        ## Abundance of line species ls (with the resolution suffix, if any) from the parameter values.
        if type( self.data.resolution[ins] ) == int:
            ls1 = ls.split('.')[0]
        else:
            ls1 = ls
        if ls in self.data_dict[ins]['log_line_species']:
            return 10 ** parameter_values[ 'line-log' + ls1 + self.line_inames[ins] ]
        else:
            return parameter_values[ 'line-' + ls1 + self.line_inames[ins] ]

    def set_composition_abundances(self, ins):
        ## With composition priors, all species (listed + background) have VMRs; clip them at X_min and impose mass fractions for all of them.
        if self.data.code == 'bear':
            ## BeAR: VMRs clipped at X_min (and normalised again).
            X_clip = { sp: max(float(x), self.composition['X_min']) for sp, x in self.composition_vmr.items() }
            total = sum(X_clip.values())
            self.models[ins].model_parameters['imposed_vmr'] = { sp: x / total for sp, x in X_clip.items() }
            return
        _, _, mass_fractions = composition.vmr_to_mass_fractions(self.composition_vmr, self.composition['X_min'])

        ## Names of species with line opacities (e.g., CO2.R250 for CO2)
        opacity_names = {}
        for ls in self.data_dict[ins]['line_species']:
            if type( self.data.resolution[ins] ) == int:
                opacity_names[ ls.split('.')[0] ] = ls
            else:
                opacity_names[ls] = ls

        self.models[ins].model_parameters['imposed_mass_fractions'] = {}
        for species in mass_fractions.keys():
            self.models[ins].model_parameters['imposed_mass_fractions'][ opacity_names.get(species, species) ] = float(mass_fractions[species])
        self.models[ins].model_parameters['filling_species'] = {}

    def set_abundances(self, ins, parameter_values):
        if self.composition is not None:
            self.set_composition_abundances(ins)
            return
        if self.data.code == 'bear':
            self.set_bear_abundances(ins, parameter_values)
            return

        ## List of line species for this instrument.
        self.models[ins].model_parameters['imposed_mass_fractions'] = {}

        ### Saving the total abundaces of the line species (needed for petit_vmr calculations)
        total_abundance_lines = 0.0
        for ls in self.data_dict[ins]['line_species']:
            if ls in self.data_dict[ins]['filling_line_species']:
                ## Skip filling species which have contributions to lines when setting abundances for line species.
                ## These are the species that will fill the remaining abundance, _and_ it will also contribute to the lines.
                ## However, they are filling species, so they will not have priors. So, we need to skip them in this loop.
                continue

            abundance = self.line_abundance(ins, ls, parameter_values)
            
            if not self.data.petit_vmr:
                ## If petit_vmr is False, then we assume that the user has provided mass fractions directly.
                self.models[ins].model_parameters['imposed_mass_fractions'][ls] = abundance
            total_abundance_lines += abundance
        
        ## List of filling species
        self.models[ins].model_parameters['filling_species'] = {}

        ### Total ratios of filling species to line species (used in case if petit_vmr is True)
        total_abundance_ratio_filling = 0.0
        for fs in self.data_dict[ins]['filling_species']:
            if not self.data.petit_vmr:
                ## If petit_vmr is False, then we assume that the user has provided mass fractions directly.
                self.models[ins].model_parameters['filling_species'][fs] = self.data_dict[ins]['filling_species_weights'][fs]
            total_abundance_ratio_filling += self.data_dict[ins]['filling_species_weights'][fs]

        ## We need to impose mass fractions for all line species (i.e., even the ones which are filling species)
        ## Math is below
        for lfs in self.data_dict[ins]['filling_line_species']:
            self.models[ins].model_parameters['imposed_mass_fractions'][lfs] = self.data_dict[ins]['filling_species_weights'][lfs] * ( 1 - total_abundance_lines ) / total_abundance_ratio_filling

        ## Okay, now if petit_vmr is True, then the user has provided the abundances in the volume mixing ratio.
        ## So, we need to convert them back to the mass fractions for petitRADTRANS.
        ## First, we need to generate a dict containing abundances of all species (line and filling).
        ## We have the abundances of the line species, but not of the filling species (because we only ask for the ratios of the filling species)
        ## So, let's first calculate the total abundances of the filling species.
        ## Some math on how I do this: l1 + l2 + ... + ln + f1 + f2 + ... + fm = 1 (where l are line species and f are filling species); we know l1, l2, ..., ln; we also know f1:f2:...:fm; so, we can calculate f1, f2, ..., fm using the ratios and the total abundance of the line species.
        ## let's say, f1:f2:...:fm = r1:r2:...:rm; then, f1 = r1 * ( 1 - total_abundance_lines ) / ( r1 + r2 + ... + rm ); f2 = r2 * ( 1 - total_abundance_lines ) / ( r1 + r2 + ... + rm ); ...; fm = rm * ( 1 - total_abundance_lines ) / ( r1 + r2 + ... + rm )
        ## r1 + r2 + ... + rm is total_abundance_ratio_filling
        if self.data.petit_vmr:
            ## Creating a dict to save the abundances of all species.
            all_species_abundances = {}
            ## First, add the line species:
            for ls in self.data_dict[ins]['line_species']:
                if ls in self.data_dict[ins]['filling_line_species']:
                    continue

                abundance = self.line_abundance(ins, ls, parameter_values)

                all_species_abundances[ls] = abundance * np.ones(5)

            ## Then, add the filling species:
            for fs in self.data_dict[ins]['filling_species']:
                abundance_ratio = self.data_dict[ins]['filling_species_weights'][fs]
                abundance = abundance_ratio * ( 1 - total_abundance_lines ) / total_abundance_ratio_filling
                all_species_abundances[fs] = abundance * np.ones(5)

            ## Now, calculating the mean molar mass of the atmosphere using the VMR
            mean_molar_mass = compute_mean_molar_masses_from_volume_mixing_ratios(all_species_abundances)

            ## Converting the VMRs to mass fractions using the mean molar mass:
            mass_fractions = volume_mixing_ratios2mass_fractions(all_species_abundances, mean_molar_mass)

            ## Now that we have mass fractions, we can populate the imposed_mass_fractions dict for petitRADTRANS:
            for species in all_species_abundances.keys():
                if species not in self.data_dict[ins]['filling_species']:
                    self.models[ins].model_parameters['imposed_mass_fractions'][species] = mass_fractions[species][0]
                else:
                    self.models[ins].model_parameters['filling_species'][species] = mass_fractions[species][0]

            ## This is not enough; we also need to impose mass fractions for the filling line species.
            for lfs in self.data_dict[ins]['filling_line_species']:
                self.models[ins].model_parameters['imposed_mass_fractions'][lfs] = mass_fractions[lfs][0]

    def set_bear_abundances(self, ins, parameter_values):
        ## Free chemistry with BeAR: VMRs of the line species (line-* priors) and of the filling species, which fill the
        ## rest (1 - sum of the line species' VMRs) with the ratios of their weights (filling_species).
        vmr = {}
        total_lines = 0.
        for ls in self.data_dict[ins]['line_species']:
            if ls in self.data_dict[ins]['filling_line_species']:
                continue
            vmr[ls] = float(self.line_abundance(ins, ls, parameter_values))
            total_lines += vmr[ls]
        weights = self.data_dict[ins]['filling_species_weights']
        total_weights = sum(weights[fs] for fs in self.data_dict[ins]['filling_species'])
        for fs in self.data_dict[ins]['filling_species']:
            vmr[fs] = weights[fs] * ( 1. - total_lines ) / total_weights
        self._bear_line_vmr_total = total_lines
        self.models[ins].model_parameters['imposed_vmr'] = vmr

    def gaussian_log_likelihood(self, residuals, variances):
        taus = 1. / variances
        return -0.5 * (len(residuals) * log2pi + np.sum(-np.log(taus.astype(float)) + taus * (residuals**2)))
    

    def get_loglikelihood(self, parameter_values):
        # This function will calculate the log-likelihood.
        log_like = 0.0
        for ins in self.instruments:
            if ins in self.continuum_filters:
                ## Cross-correlation likelihood (crosscorr.py); 'deterministic' includes the continuum, which has no effect.
                log_like += self.continuum_filters[ins].loglike(self.model_spec[ins]['deterministic'])
                continue

            resids = self.data.depth[ins] - self.model_spec[ins]['deterministic']

            if not self.data_dict[ins]['has_GP']:
                log_like += self.gaussian_log_likelihood(resids, self.model_spec[ins]['variances'])
            else:
                try:
                    ## Write code to update the GP parameters
                    self.data_dict[ins]['noise_model'].update_GP(parameter_values)
                    log_like += self.data_dict[ins]['noise_model'].GP.log_likelihood(resids)
                except Exception as e:
                    log_like = -np.inf
                    raise Exception(
                        'ERROR: Failed to compute GP log-likelihood for instrument ' +
                        ins + '.\n' + str(e)
                    )

        ## High-resolution data. Their spectra are computed here, since only the likelihood needs them.
        if self.data.highres_instruments:
            highres_log_like = self.highres_loglikelihood(parameter_values)
            if highres_log_like is None:
                return -1e101                   # invalid model (modelOK is False)
            log_like += sum(highres_log_like.values())

        return log_like

class GaussianProcesses(object):
    def __init__(self, data, instrument, matern_eps=0.01):
        self.isInit = False

        # Name of input instrument if given:
        self.instrument = instrument

        self.X = data.GP_regressors[instrument]     # Input GP regressor
        self.yerr = data.depth_err[instrument]      # Error on the transit depth

        # Define all possible kernels available by the object:
        self.all_kernel_variables = {}

        self.all_kernel_variables['CeleriteExpKernel'] = ['sigma', 'timescale']
        self.all_kernel_variables['CeleriteMaternKernel'] = ['sigma', 'rho']
        self.all_kernel_variables['CeleriteMaternExpKernel'] = ['sigma', 'timescale', 'rho']
        self.all_kernel_variables['CeleriteSHOKernel'] = ['S0', 'Q', 'rho']
        self.all_kernel_variables['CeleriteDoubleSHOKernel'] = ['sigma', 'Q0', 'period', 'f', 'dQ']

        # Find kernel name (and save it to self.kernel_name):
        self.kernel_name = self.get_kernel_name(data.priors)
        
        # Initialize variable for the GP object:
        self.GP = None
        
        # Initialize variable that sets the "instrument" name for each variable (self.variables below). If, for example,
        # GP_Prot_TESS_K2_RV and GP_Gamma_TESS, and self.variables = [Prot,Gamma], then self.instrument_variables = ['TESS_K2_RV','TESS'].
        self.input_instrument = []

        # Initialize each kernel on the GP object. First, set the variables to the ones defined above. Then initialize the
        # actual kernel:
        self.variables = self.all_kernel_variables[self.kernel_name]
        if self.kernel_name == 'CeleriteExpKernel':
            # Generate exponential kernel:
            self.kernel = terms.RealTerm(a=10., c=10.)
            
        elif self.kernel_name == 'CeleriteMaternKernel':
            # Generate matern kernel:
            self.kernel = terms.Matern32Term(sigma=10., rho=10., eps=matern_eps)
            
        elif self.kernel_name == 'CeleriteMaternExpKernel':
            # Generate matern and exponential kernels:
            matern_kernel = terms.Matern32Term(sigma=1., rho=10., eps=matern_eps)
            exp_kernel = terms.RealTerm(a=10., c=10.)
            
            self.kernel = exp_kernel * matern_kernel
            
        elif self.kernel_name == 'CeleriteSHOKernel':
            # Generate kernel:
            self.kernel = terms.SHOTerm(S0=10., Q=10., rho=10.)
            
        elif self.kernel_name == 'CeleriteDoubleSHOKernel':
            # Generate kernel
            self.kernel = terms.RotationTerm(sigma=10., period=10., Q0=10., dQ=10., f=10.)

        # Check that the regressor is ordered. If not, don't do the self.init_GP():
        idx_sorted = np.argsort(self.X)
        lX = len(self.X)
        diff1 = np.count_nonzero(self.X - self.X[idx_sorted])
        diff2 = np.count_nonzero(self.X - self.X[idx_sorted[::-1]])
        if diff1 == 0 or diff2 == 0:
            self.GP = celerite2.GaussianProcess(self.kernel, mean=0.0)
            self.isInit = True

        #self.parameter_vector = np.zeros( len(self.variables) + phantomvariable )
        self.set_input_instrument(data.priors)

    def get_kernel_name(self, priors):
        # First, check all the GP variables in the priors file that are of the form GP_variable_instrument1_instrument2_...:
        variables_that_match = []
        
        for pname in priors.keys():
            vec = pname.split('_')
            if (vec[0] == 'GP') and (self.instrument in vec):
                variables_that_match = variables_that_match + [ vec[1] ]
        
        # Now we have all the variables that match the current instrument in variables_that_match. Check which of the
        # implemented GP models gives a perfect match to all the variables; that will give us the name of the kernel:
        n_variables_that_match = len(variables_that_match)
        if n_variables_that_match == 0:
            raise Exception(
                'Input error: it seems instrument ' + self.instrument +
                ' has no defined priors in the prior file for a Gaussian Process. Check the prior file and try again.'
            )

        for kernel_name in self.all_kernel_variables.keys():
            counter = 0
            for variable_name in self.all_kernel_variables[kernel_name]:
                if variable_name in variables_that_match:
                    counter += 1
            if (n_variables_that_match == counter) and (len(self.all_kernel_variables[kernel_name]) == n_variables_that_match):
                return kernel_name

    def set_input_instrument(self, input_variables):
        # This function sets the "input instrument" (self.input_instrument) name for each variable (self.variables).
        # If, for example, GP_Prot_TESS_K2_rv and GP_Gamma_TESS, and self.variables = ['Prot','Gamma'],
        # then self.input_instrument = ['TESS_K2_rv','TESS'].
        for i in range( len(self.variables) ):
            GPvariable = self.variables[i]
            for pnames in input_variables.keys():
                vec = pnames.split('_')
                if (vec[0] == 'GP') and (GPvariable in vec[1]) and (self.instrument in vec):
                    self.input_instrument.append( '_'.join(vec[2:]) )

    def update_GP(self, parameter_values):
        # Jitter term: sigma_w is in ppm, the same units as the depths and their errors (as for instruments without GP)
        jitter = parameter_values['sigma_w_' + self.instrument]

        ## And now updating th GP parameters with the given values
        if self.kernel_name == 'CeleriteExpKernel':
            self.kernel.a = parameter_values['GP_sigma_' + self.input_instrument[0]]
            self.kernel.c = parameter_values['GP_timescale_' + self.input_instrument[1]]

        elif self.kernel_name == 'CeleriteMaternKernel':
            self.kernel.sigma = parameter_values['GP_sigma_' + self.input_instrument[0]]
            self.kernel.rho = parameter_values['GP_rho_' + self.input_instrument[1]]

        elif self.kernel_name == 'CeleriteMaternExpKernel':
            self.kernel.term1.a = parameter_values['GP_sigma_' + self.input_instrument[0]]
            self.kernel.term1.c = parameter_values['GP_timescale_' + self.input_instrument[1]]

            self.kernel.term2.rho = parameter_values['GP_rho_' + self.input_instrument[2]]

        elif self.kernel_name == 'CeleriteSHOKernel':
            self.kernel.S0 = parameter_values['GP_S0_' + self.input_instrument[0]]
            self.kernel.Q = parameter_values['GP_Q_' + self.input_instrument[1]]
            self.kernel.rho = parameter_values['GP_rho_' + self.input_instrument[2]]

        elif self.kernel_name == 'CeleriteDoubleSHOKernel':
            self.kernel.sigma = parameter_values['GP_sigma_' + self.input_instrument[0]]
            self.kernel.Q0 = parameter_values['GP_Q0_' + self.input_instrument[1]]
            self.kernel.period = parameter_values['GP_period_' + self.input_instrument[2]]
            self.kernel.f = parameter_values['GP_f_' + self.input_instrument[3]]
            self.kernel.dQ = parameter_values['GP_dQ_' + self.input_instrument[4]]

        # Update the GP with the given parameter values
        if self.yerr is not None:
            self.GP.compute(self.X, diag=self.yerr**2 + jitter**2, quiet=True)
        else:
            self.GP.compute(self.X, quiet=True)