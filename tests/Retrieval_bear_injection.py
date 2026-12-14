"""Injection-recovery tests of retrievals with code='bear' (meant to run on a cluster; see
cluster/submit_bear_retrievals.lsf and cluster/submit_bear_retrievals_gpu.lsf).

A synthetic transmission (or occultation) spectrum is generated on the wavelengths, uncertainties, and NIRCam response
functions of the M1 data set (noise added), and retrieved with BeAR. The posteriors are compared with the injected values
(recovery_summary.txt, corner.png).

Cases (--case):
    free      free chemistry (H2O, CO2, CH4, CO), isothermal, gray cloud deck
    eq        FastChem equilibrium chemistry at 100x solar (logZ = 2): tests the mean molecular weight (carrier species)
    eq-high   FastChem at 1000x solar (logZ = 3)
    free-occ  occultation (secondary eclipse) spectrum: free chemistry as in 'free', no clouds, Guillot profile
              (Teq = 1400 K, kappaIR, gamma fitted; Tint = 200 K fixed), star at Teff = --star-teff (stellar grid
              BEAR_STELLAR_GRID); rprs and refP are fixed (rprs is degenerate with the temperatures)
    eq-occ    as free-occ with FastChem at 100x solar (logZ = 2, C/O = 0.45) in grid mode (the grid of logZ, C/O, T,
              and P is computed once from the priors and cached in the output folders; the injected values are grid
              nodes). code='bear' only: code='bear-native' runs FastChem itself, in direct mode.
The synthetic data are computed with BeAR (self-consistent test), or with petitRADTRANS (--truth-code petit; a
cross-check of the two codes, needs petitRADTRANS and its opacities; differences of line lists bias the result).
--gpu runs BeAR on the GPU. With --nthreads > 1, the sampler processes share the GPU, which needs MPS or the shared
compute mode (LSF: -gpu "num=1:mode=exclusive_process:mps=yes"); otherwise use --nthreads 1.

--code bear-native retrieves with BeAR's own retrieval models (see chatak/bear_native.py), with
--likelihood chatak (BeAR's binned spectra, chatak's likelihood) or bear (BeAR's likelihood). These runs (and their
synthetic data) differ from the code='bear' runs: refP is fixed at its injected value and rprs is fitted instead, H2 and
He are in BeAR's solar ratio, and no response functions are used (code='bear-native' does not support them yet). Use
--truth-code bear-native for a self-consistent test: synthetic data from code='bear' at the same resolution sample the
opacities at other wavelengths (BeAR's retrieval grid includes the bin edges), which differs by much more than the
noise at R = 2000.

Resolution: the synthetic data are computed at --truth-resolution (default R = 200,000) and retrieved at --resolution
(default R = 100,000, chatak's default for BeAR), so that the opacity sampling of the retrieval's model is tested as for
real data (the M1 bins are at R ~ 250; at R = 20,000 the sampling error biased these retrievals by 4-13 sigma). Both
appear in the output folder's name (e.g. BeARInjection_free_truth-bear_R200000-100000_gpu); with
--truth-code petit, the synthetic data are from petitRADTRANS's correlated-k opacities ('ck' in the name). Use
--truth-resolution equal to --resolution for a test without the sampling difference (as in the earlier runs at
R = 2000: --resolution 2000 --truth-resolution 2000).

Examples:
    python Retrieval_bear_injection.py --case free
    python Retrieval_bear_injection.py --case eq --gpu
    python Retrieval_bear_injection.py --case free --truth-code petit
    python Retrieval_bear_injection.py --case free --code bear-native --truth-code bear-native --gpu
    python Retrieval_bear_injection.py --case free --code bear-native --likelihood bear --truth-code bear-native --gpu
    python Retrieval_bear_injection.py --case free --resolution 2000 --truth-resolution 2000

Environment: BEAR_PATH (BeAR folder), BEAR_OPACITY_PATH (or BEAR_MOLECULE_PATH, BEAR_ATOM_PATH, BEAR_CIA_PATH),
FASTCHEM_INPUT_PATH (eq cases), BEAR_STELLAR_GRID (occultation cases).
"""
import argparse
import gc
import os
import sys
import time
from glob import glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))

## Injected values: a warm sub-Saturn around a K dwarf.
TRUTHS = {
    'free': {'line-logH2O': -3.0, 'line-logCO2': -4.5, 'line-logCH4': -5.0, 'line-logCO': -3.5, 'isotemp': 900.,
             'refP': 1e-2, 'ctp': 1e-3},
    'eq': {'logZ': 2.0, 'CtoO': 0.45, 'isotemp': 900., 'refP': 1e-2},
    'eq-high': {'logZ': 3.0, 'CtoO': 0.45, 'isotemp': 900., 'refP': 1e-2},
    'free-occ': {'line-logH2O': -3.0, 'line-logCO2': -4.5, 'line-logCH4': -5.0, 'line-logCO': -3.5, 'Teq': 1400.,
                 'kappaIR': 1e-2, 'gamma': 0.4, 'refP': 1e-2},
    'eq-occ': {'logZ': 2.0, 'CtoO': 0.45, 'Teq': 1400., 'kappaIR': 1e-2, 'gamma': 0.4, 'refP': 1e-2},
}
OCCULTATION_CASES = ('free-occ', 'eq-occ')
TINT = 200.                  # internal temperature of the occultation cases (fixed)
## FastChem grid of eq-occ (the same for the synthetic data and the retrieval; the logZ and CtoO axes are those of the
## priors in steps of 0.2 dex and 0.05, so that the injected values are nodes): [min, max, n]
EQ_OCC_GRID = {'grid_logZ': [-1., 3., 21], 'grid_CtoO': [0.1, 1.5, 29]}
STAR_TEFF = 4500.            # K dwarf (a node of the PHOENIX grid of setup_bear.sh, 2300-7000 K in steps of 100 K)
RPRS, RST, MP = 0.10, 0.75, 60.0
INSTRUMENTS = ['F322W2', 'F444W', 'F150W2-F322', 'F150W2-F444']
ERROR_SCALE = 0.5            # the M1 uncertainties (~15-50 ppm per bin) are scaled by this factor


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--case', choices=sorted(TRUTHS), default='free')
    parser.add_argument('--truth-code', choices=['bear', 'bear-native', 'petit'], default='bear')
    parser.add_argument('--code', choices=['bear', 'bear-native'], default='bear', help='code of the retrieval')
    parser.add_argument('--likelihood', choices=['chatak', 'bear'], default='chatak',
                        help="bear_settings['likelihood'] of code='bear-native'")
    parser.add_argument('--gpu', action='store_true', help='BeAR on the GPU (with nthreads > 1, the processes share the GPU: needs MPS)')
    parser.add_argument('--backend', choices=['auto', 'extension', 'python'], default='auto',
                        help="bear_settings['backend']: chatak's BeAR extension or BeAR's Python module (auto: the "
                             "extension if it is built)")
    parser.add_argument('--resolution', type=int, default=100000,
                        help='BeAR resolving power of the retrieval (data bins: R ~ 250)')
    parser.add_argument('--truth-resolution', type=int, default=200000,
                        help='BeAR resolving power of the synthetic data (not used with --truth-code petit)')
    parser.add_argument('--sampler', default='dynamic_dynesty')
    parser.add_argument('--nlive', type=int, default=500)
    parser.add_argument('--nthreads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', os.environ.get('LSB_DJOB_NUMPROC', 1))),
                        help='sampler processes (default: the cores of the SLURM/LSF job)')
    parser.add_argument('--star-teff', type=float, default=STAR_TEFF,
                        help='stellar effective temperature [K] of the occultation cases (must be in the stellar grid)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', default=None, help='output folder (default: Analysis/BeARInjection_<configuration>)')
    parser.add_argument('--restart', action='store_true',
                        help='start the sampling from scratch even if a checkpoint exists (the checkpoint is overwritten)')
    args = parser.parse_args()
    if args.code != 'bear-native' and ( args.truth_code == 'bear-native' or args.likelihood != 'chatak' ):
        parser.error("--truth-code bear-native and --likelihood need --code bear-native.")
    if args.case == 'eq-occ' and 'bear-native' in ( args.code, args.truth_code ):
        parser.error("--case eq-occ uses FastChem's grid mode, which code='bear-native' does not have (BeAR runs "
                     "FastChem itself, in direct mode).")
    return args


def configuration_tag(args):
    truth_resolution = 'ck' if args.truth_code == 'petit' else args.truth_resolution
    tag = f'{args.case}_truth-{args.truth_code}_R{truth_resolution}-{args.resolution}'
    if args.code == 'bear-native':
        tag += '_native' + ( '-bearlike' if args.likelihood == 'bear' else '' )
    return tag + ( '_gpu' if args.gpu else '' )


def native_setup(args):
    ## True for the bear-native configurations (fixed refP, fitted rprs, BeAR's H2/He ratio, no response functions).
    return args.code == 'bear-native'


def occultation(case):
    return case in OCCULTATION_CASES


def checkpoint_file(args, out):
    prefix = {'dynamic_dynesty': '_dynesty_DNS_', 'dynesty': '_dynesty_NS_'}.get(args.sampler, args.sampler + '_')
    return os.path.join(out, 'retrieval', prefix + '_checkpoint.pkl')


def load_observations(response=True):
    ## Wavelengths and (scaled) uncertainties of the M1 data, and the NIRCam response functions (None without response).
    wav, err, wav_band, res_func = {}, {}, {}, {}
    for ins in INSTRUMENTS:
        fname = glob(os.path.join(HERE, 'Data', 'M1', f'*{ins.lower()}_R250.txt'))[0]
        wav[ins], err[ins] = np.loadtxt(fname, usecols=(0, 3), unpack=True)
        err[ins] = err[ins] * ERROR_SCALE
        filt = ins.split('-')[0]
        wb, rf = np.loadtxt(os.path.join(HERE, 'Data', 'M1', f'JWST_NIRCam.{filt}.dat'), usecols=(0, 1), unpack=True)
        wav_band[ins], res_func[ins] = wb * 1e-4, rf      # Angstrom -> micron
    if not response:
        return wav, err, None, None
    return wav, err, wav_band, res_func


def truth_values(case, native=False):
    ## Injected values of the parameters (with code='bear-native', rprs is fitted).
    truths = dict(TRUTHS[case])
    if native and not occultation(case):
        truths['rprs'] = RPRS
    return truths


def build_priors(case, fixed, native=False):
    ## native: refP fixed at its injected value and rprs fitted (code='bear-native' needs a fixed reference pressure).
    ## Occultation cases: refP and rprs fixed for all codes.
    from chatak import utils
    truths = truth_values(case, native)
    names, dists, hypers = [], [], []
    def add(name, dist, hyper):
        names.append(name)
        dists.append('fixed' if fixed and name in truths else dist)
        hypers.append(truths[name] if fixed and name in truths else hyper)

    if case.startswith('free'):
        for species in ('H2O', 'CO2', 'CH4', 'CO'):
            add('line-log' + species, 'uniform', [-10., -0.5])
        if not occultation(case):
            add('ctp', 'loguniform', [1e-6, 1e2])
    else:
        add('logZ', 'uniform', [-1., 3.])
        add('CtoO', 'uniform', [0.1, 1.5])
    if not occultation(case):
        add('isotemp', 'uniform', [400., 1600.])
    if occultation(case):
        ## Guillot profile; rprs and refP fixed (an occultation depth does not depend on refP)
        add('Teq', 'uniform', [800., 2000.])
        add('kappaIR', 'loguniform', [1e-4, 1.])
        add('gamma', 'loguniform', [1e-2, 10.])
        add('Tint', 'fixed', TINT)
        add('refP', 'fixed', TRUTHS[case]['refP'])
        add('rprs', 'fixed', RPRS)
    elif native:
        names.append('refP'); dists.append('fixed'); hypers.append(TRUTHS[case]['refP'])
        add('rprs', 'uniform', [0.08, 0.12])
    else:
        add('refP', 'loguniform', [1e-5, 1e1])
        add('rprs', 'fixed', RPRS)
    for name, value in [('mp', MP), ('rst', RST)]:
        add(name, 'fixed', value)
    for ins in INSTRUMENTS:
        add('offset_' + ins, 'fixed', 0.)
        add('sigma_w_' + ins, 'fixed', 0.)
    return utils.generate_priors(names, dists, hypers), names, dists


def opacity_settings():
    ## BeAR opacity locations from the environment: BEAR_OPACITY_PATH (all data), or BEAR_MOLECULE_PATH, BEAR_ATOM_PATH,
    ## and BEAR_CIA_PATH (each defaults to BEAR_OPACITY_PATH), and BEAR_OPACITY_FOLDERS to choose folders (comma-separated
    ## species=folder, e.g. CH4=12C-1H4_HITEMP2020). Returns (bear_settings entries, whether CIA data exist).
    keys = {'opacity_path': 'BEAR_OPACITY_PATH', 'molecule_path': 'BEAR_MOLECULE_PATH', 'atom_path': 'BEAR_ATOM_PATH',
            'cia_path': 'BEAR_CIA_PATH'}
    settings = { key: os.environ[name] for key, name in keys.items() if os.environ.get(name) }
    folders = [item.split('=', 1) for item in os.environ.get('BEAR_OPACITY_FOLDERS', '').split(',') if '=' in item]
    if folders:
        settings['opacity_folders'] = { species.strip(): folder.strip() for species, folder in folders }
    cia_path = settings.get('cia_path', os.path.join(settings['opacity_path'], 'CIA') if 'opacity_path' in settings else None)
    return settings, cia_path is not None and os.path.isdir(os.path.join(cia_path, 'H2-H2'))


def model_settings(args, code, resolution=None):
    ## resolution: BeAR resolving power (default: args.resolution, the retrieval's)
    resolution = args.resolution if resolution is None else resolution
    opacities, has_cia = opacity_settings()
    cia = ['H2--H2', 'H2--He'] if ( code == 'petit' or has_cia ) else []
    settings = dict(mode='transmission', pressure_range=[-6, 2], rayleigh_species=['H2', 'He'], cia=cia)
    if occultation(args.case):
        settings.update(mode='occultations', star_effective_temperature=getattr(args, 'star_teff', STAR_TEFF))
        opacities = dict(opacities, stellar_grid=os.environ.get('BEAR_STELLAR_GRID'))
    if args.case.startswith('free'):
        ## (code='bear-native' needs BeAR's solar H2/He ratio; the bear-native configurations use it for all codes)
        settings['filling_species'] = {'H2': 0.5, 'He': 0.085114} if native_setup(args) else {'H2': 0.85, 'He': 0.15}
    else:
        settings.update(chemistry='fastchem', line_species=['H2O', 'CO2', 'CH4', 'CO'],
                        chemistry_settings={'input_path': os.environ.get('FASTCHEM_INPUT_PATH')})
        if args.case == 'eq-occ':
            settings['chemistry_settings'].update(mode='grid', grid_nthreads=max(getattr(args, 'nthreads', 1), 1), **EQ_OCC_GRID)
    if code == 'bear':
        settings.update(code='bear', resolution=resolution,
                        bear_settings=dict(opacities, use_gpu=args.gpu, backend=args.backend))
    elif code == 'bear-native':
        settings.update(code='bear-native', resolution=resolution,
                        bear_settings=dict(opacities, use_gpu=args.gpu, likelihood=args.likelihood))
    else:
        settings.update(code='petit', petit_vmr=True, resolution='c-k')
    return settings


def synthetic_data(args, out):
    from chatak import load, model
    wav, err, wav_band, res_func = load_observations(response=not native_setup(args))
    files = {ins: os.path.join(out, f'synthetic_{ins}.txt') for ins in INSTRUMENTS}
    if all(os.path.exists(f) for f in files.values()):
        dep = {ins: np.loadtxt(files[ins], usecols=1) for ins in INSTRUMENTS}
        return wav, dep, err, wav_band, res_func

    priors, _, _ = build_priors(args.case, fixed=True, native=native_setup(args))
    data = load(wavelength=wav, depth={ins: np.zeros_like(wav[ins]) for ins in INSTRUMENTS}, depth_err=err,
                wav_band=wav_band, res_func=res_func, priors=priors, pout=os.path.join(out, 'truth_model'),
                **model_settings(args, args.truth_code, resolution=args.truth_resolution))
    truth_model = model(data)
    truth_model.generate_forward_models({p: v['hyperparameters'] for p, v in priors.items()}, rebin=True)
    if not truth_model.modelOK:
        raise RuntimeError(f'The injected model is invalid: {truth_model.invalid_reason}')

    rng = np.random.default_rng(args.seed)
    dep = {}
    for ins in INSTRUMENTS:
        clean = truth_model.model_spec[ins]['deterministic']
        dep[ins] = clean + rng.normal(0., err[ins])
        np.savetxt(files[ins], np.column_stack([wav[ins], dep[ins], err[ins], clean]),
                   header='wavelength_micron depth_ppm depth_err_ppm noiseless_model_ppm')
    ## Frees the injected model's BeAR objects (and their GPU memory) before the retrieval
    del truth_model, data
    gc.collect()
    return wav, dep, err, wav_band, res_func


def share_fastchem_grid(out):
    ## The retrieval uses the FastChem grid of the synthetic data (eq-occ: same axes, so the same cache key; see
    ## chatak/chemistry.py) instead of computing it again.
    import shutil
    target = os.path.join(out, 'retrieval', 'fastchem')
    for grid in glob(os.path.join(out, 'truth_model', 'fastchem', 'fastchem_grid_*.npz')):
        if not os.path.exists(os.path.join(target, os.path.basename(grid))):
            os.makedirs(target, exist_ok=True)
            shutil.copy2(grid, target)


def summarize(res, names, dists, args, out):
    truths = truth_values(args.case, native_setup(args))
    lines = [f'# {"parameter":<14s} {"injected":>12s} {"median":>12s} {"+1sigma":>10s} {"-1sigma":>10s} {"(med-inj)/sigma":>16s}']
    samples = res.posteriors['posterior_samples']
    for name, dist in zip(names, dists):
        if dist == 'fixed' or name not in samples:
            continue
        q16, q50, q84 = np.percentile(samples[name], [16, 50, 84])
        truth = truths.get(name, np.nan)
        if dist == 'loguniform':
            q16, q50, q84, truth, name = np.log10(q16), np.log10(q50), np.log10(q84), np.log10(truth), f'log10({name})'
        sigma = 0.5 * ( q84 - q16 )
        lines.append(f'{name:<16s} {truth:12.5g} {q50:12.5g} {q84 - q50:10.4g} {q50 - q16:10.4g} {( q50 - truth ) / sigma:16.2f}')
    lines.append(f'# lnZ = {res.posteriors.get("lnZ", np.nan):.3f}')
    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(out, 'recovery_summary.txt'), 'w') as f:
        f.write(text + '\n')
    try:
        import corner
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    columns, labels, values = [], [], []
    for name, dist in zip(names, dists):
        if dist == 'fixed' or name not in samples:
            continue
        log = dist == 'loguniform'
        columns.append(np.log10(samples[name]) if log else samples[name])
        labels.append(f'log10({name})' if log else name)
        truth = truths.get(name, None)
        values.append(None if truth is None else ( np.log10(truth) if log else truth ))
    fig = corner.corner(np.vstack(columns).T, labels=labels, truths=values, show_titles=True, title_fmt='.4g')
    fig.savefig(os.path.join(out, 'corner.png'), dpi=120)
    plt.close(fig)


def main():
    args = parse_args()
    out = args.out or os.path.join(HERE, 'Analysis', 'BeARInjection_' + configuration_tag(args))
    os.makedirs(out, exist_ok=True)
    print(f'Configuration: {configuration_tag(args)}; output: {out}; nthreads: {args.nthreads}', flush=True)

    checkpoint = checkpoint_file(args, out)
    resume = os.path.exists(checkpoint) and not args.restart
    print(f'Resuming from {checkpoint}' if resume else
          'Starting a new run' + (' (overwriting the existing checkpoint)' if os.path.exists(checkpoint) else ''))

    from chatak import load
    wav, dep, err, wav_band, res_func = synthetic_data(args, out)
    share_fastchem_grid(out)

    priors, names, dists = build_priors(args.case, fixed=False, native=native_setup(args))
    data = load(wavelength=wav, depth=dep, depth_err=err, wav_band=wav_band, res_func=res_func, priors=priors,
                pout=os.path.join(out, 'retrieval'), **model_settings(args, args.code))

    t0 = time.time()
    res = data.fit(sampler=args.sampler, n_live_points=args.nlive, nthreads=args.nthreads if args.nthreads > 1 else None,
                   dynesty_save_states=True, checkpoint_every=10 * 60, dynesty_resume=resume, resume=resume)
    print(f'Retrieval finished ({( time.time() - t0 ) / 3600.:.2f} h).')
    summarize(res, names, dists, args, out)


## The guard is required: multiprocessing workers re-import this script.
if __name__ == '__main__':
    main()
