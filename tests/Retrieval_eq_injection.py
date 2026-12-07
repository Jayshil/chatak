"""Injection-recovery test of equilibrium-chemistry retrievals (meant to run on a cluster; see cluster/).

A synthetic transmission spectrum is generated with equilibrium chemistry (known logZ, C/O, temperature, ...) on the
wavelengths, uncertainties, and NIRCam response functions of the M1 data set, with Gaussian noise. It is then
retrieved, and the posteriors are compared with the injected values (recovery_summary.txt).

Examples:
    python Retrieval_eq_injection.py --chemistry easychem
    python Retrieval_eq_injection.py --chemistry fastchem                          # direct mode, full network
    python Retrieval_eq_injection.py --chemistry fastchem --mode grid
    python Retrieval_eq_injection.py --chemistry fastchem --elements H He C N O    # reduced network
    python Retrieval_eq_injection.py --chemistry fastchem --hybrid --quench        # free SO2 + CH4/CO/H2O quenching
    python Retrieval_eq_injection.py --chemistry easychem --truth-chemistry fastchem   # cross-backend test
    python Retrieval_eq_injection.py --chemistry fastchem --elements H He C N O --truth-elements full   # reduced-network bias

Run it from the tests/ folder or anywhere (paths are relative to this file). FastChem needs FASTCHEM_INPUT_PATH (or
--fastchem-input) pointing to FastChem's input/ folder.
"""
import argparse
import os
import time
from glob import glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

## Injected ("true") values
TRUTHS = {'logZ': 1.0, 'CtoO': 0.55, 'isotemp': 1375., 'refP': 1e-3, 'line-logSO2': -5.0, 'logPquench': 0.0}
## Fixed planetary parameters (as in Retrieval_p1.py)
RPRS, RST, MP = 0.01460, 1.258, 3.55
INSTRUMENTS = ['F322W2', 'F444W', 'F150W2-F322', 'F150W2-F444']
LINE_SPECIES = ['H2O', 'CO', 'CO2', 'CH4']


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--chemistry', choices=['easychem', 'fastchem'], default='fastchem')
    parser.add_argument('--mode', choices=['direct', 'grid'], default='direct', help='FastChem mode')
    parser.add_argument('--elements', nargs='+', default=None, help='reduced FastChem network, e.g., H He C N O')
    parser.add_argument('--condensation', choices=['equilibrium', 'rainout'], default=None, help='FastChem condensation')
    parser.add_argument('--hybrid', action='store_true', help='add a free SO2 abundance (line-logSO2, VMR)')
    parser.add_argument('--quench', action='store_true', help='add a quench pressure (logPquench)')
    parser.add_argument('--truth-chemistry', choices=['easychem', 'fastchem'], default=None,
                        help='backend used for the synthetic data (default: --chemistry; FastChem truths use direct mode)')
    parser.add_argument('--truth-elements', nargs='+', default=None,
                        help='FastChem network of the synthetic data: "full" or elements, e.g., H He C N O '
                             '(default: --elements). E.g., --elements H He C N O --truth-elements full measures the '
                             'bias of a reduced network')
    parser.add_argument('--sampler', default='dynamic_dynesty')
    parser.add_argument('--nlive', type=int, default=500)
    parser.add_argument('--nthreads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', os.environ.get('LSB_DJOB_NUMPROC', 1))),
                        help='sampler processes (default: the cores of the SLURM/LSF job)')
    parser.add_argument('--grid-nthreads', type=int, default=None, help='processes for the FastChem grid (default: nthreads)')
    parser.add_argument('--fastchem-input', default=None, help="FastChem's input/ folder (default: $FASTCHEM_INPUT_PATH)")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', default=None, help='output folder (default: Analysis/EqInjection_<configuration>)')
    parser.add_argument('--resume', action='store_true',
                        help='resume the checkpointed dynesty run (automatic when a checkpoint exists; fails without one)')
    parser.add_argument('--restart', action='store_true',
                        help='start the sampling from scratch even if a checkpoint exists (the checkpoint is overwritten)')
    parser.add_argument('--plot-only', action='store_true',
                        help='only redraw corner.png from the finished run (retrieval/*posteriors.pkl); no models are built')
    return parser.parse_args()


def checkpoint_file(args, out):
    ## As named by chatak.fit: <pout>/<sampler prefix>_checkpoint.pkl
    prefix = {'dynamic_dynesty': '_dynesty_DNS_', 'dynesty': '_dynesty_NS_'}.get(args.sampler, args.sampler + '_')
    return os.path.join(out, 'retrieval', prefix + '_checkpoint.pkl')


def configuration_tag(args):
    tag = args.chemistry + ( f'_{args.mode}' if args.chemistry == 'fastchem' else '' )
    if args.elements:
        tag += '_' + ''.join(args.elements)
    if args.condensation:
        tag += '_' + args.condensation
    if args.hybrid:
        tag += '_hybrid'
    if args.quench:
        tag += '_quench'
    if args.truth_chemistry and args.truth_chemistry != args.chemistry:
        tag += f'_truth-{args.truth_chemistry}'
    if args.truth_elements is not None and truth_elements(args) != args.elements:
        tag += '_truth-' + ( ''.join(truth_elements(args)) if truth_elements(args) else 'full' )
    return tag


def truth_elements(args):
    ## FastChem elements of the synthetic data: None = full network.
    if args.truth_elements is None:
        return args.elements
    if [e.lower() for e in args.truth_elements] == ['full']:
        return None
    return args.truth_elements


def load_observations():
    ## Wavelengths, uncertainties, and response functions of the M1 data set (the depths are replaced by a model).
    wav, err, wav_band, res_func = {}, {}, {}, {}
    for ins in INSTRUMENTS:
        fname = glob(os.path.join(HERE, 'Data', 'M1', f'*{ins.lower()}_R250.txt'))[0]
        wav[ins], err[ins] = np.loadtxt(fname, usecols=(0, 3), unpack=True)
        filt = ins.split('-')[0]
        wb, rf = np.loadtxt(os.path.join(HERE, 'Data', 'M1', f'JWST_NIRCam.{filt}.dat'), usecols=(0, 1), unpack=True)
        wav_band[ins], res_func[ins] = wb * 1e-4, rf      # Angstrom -> micron
    return wav, err, wav_band, res_func


def chemistry_settings(args, chemistry, truth=False):
    if chemistry != 'fastchem':
        return {}
    settings = {'mode': 'direct' if truth else args.mode, 'elements': truth_elements(args) if truth else args.elements,
                'condensation': args.condensation,
                'grid_nthreads': args.grid_nthreads or args.nthreads}
    if args.fastchem_input:
        settings['input_path'] = args.fastchem_input
    if truth:
        settings.pop('grid_nthreads')
    return settings


def build_priors(args, fixed):
    ## fixed=True: all parameters at their injected values (synthetic data); otherwise the retrieval priors.
    from chatak import utils
    names, dists, hypers = [], [], []
    def add(name, dist, hyper):
        names.append(name)
        dists.append('fixed' if fixed and name in TRUTHS else dist)
        hypers.append(TRUTHS[name] if fixed and name in TRUTHS else hyper)

    add('logZ', 'uniform', [-1., 3.])
    add('CtoO', 'uniform', [0.1, 1.5])
    if args.quench:
        add('logPquench', 'uniform', [-3., 2.])
    if args.hybrid:
        add('line-logSO2', 'uniform', [-12., -2.])
    add('isotemp', 'uniform', [800., 2500.])
    add('refP', 'loguniform', [1e-5, 1e-1])
    for name, value in [('rprs', RPRS), ('mp', MP), ('rst', RST)]:
        add(name, 'fixed', value)
    for ins in INSTRUMENTS:
        ## The F444W transit depth is the reference (no offset), as in Retrieval_p1.py.
        if ins == 'F444W' or fixed:
            add('offset_' + ins, 'fixed', 0.)
        else:
            add('offset_' + ins, 'uniform', [-100., 100.])
        add('sigma_w_' + ins, 'fixed', 0.)
    return utils.generate_priors(names, dists, hypers), names, dists


def model_settings(args, chemistry, truth=False):
    return dict(mode='transmission', pressure_range=[-6, 2], rayleigh_species=['H2', 'He'], cia=['H2--H2', 'H2--He'],
                resolution='c-k', chemistry=chemistry, line_species=LINE_SPECIES,
                chemistry_settings=chemistry_settings(args, chemistry, truth=truth), petit_vmr=args.hybrid)


def synthetic_data(args, out):
    ## Generate (or reload) the synthetic spectrum with the injected parameters, and add Gaussian noise.
    from chatak import load, model
    wav, err, wav_band, res_func = load_observations()
    files = {ins: os.path.join(out, f'synthetic_{ins}.txt') for ins in INSTRUMENTS}
    if all(os.path.exists(f) for f in files.values()):
        dep = {ins: np.loadtxt(files[ins], usecols=1) for ins in INSTRUMENTS}
        return wav, dep, err, wav_band, res_func

    truth_chemistry = args.truth_chemistry or args.chemistry
    priors, _, _ = build_priors(args, fixed=True)
    data = load(wavelength=wav, depth={ins: np.zeros_like(wav[ins]) for ins in INSTRUMENTS}, depth_err=err,
                wav_band=wav_band, res_func=res_func, priors=priors, pout=os.path.join(out, 'truth_model'),
                **model_settings(args, truth_chemistry, truth=True))
    truth_model = model(data)
    truth_model.generate_forward_models({p: v['hyperparameters'] for p, v in priors.items()}, rebin=True)
    if not truth_model.modelOK:
        raise RuntimeError('The injected model is invalid.')

    rng = np.random.default_rng(args.seed)
    dep = {}
    for ins in INSTRUMENTS:
        clean = truth_model.model_spec[ins]['deterministic']
        dep[ins] = clean + rng.normal(0., err[ins])
        np.savetxt(files[ins], np.column_stack([wav[ins], dep[ins], err[ins], clean]),
                   header='wavelength_micron depth_ppm depth_err_ppm noiseless_model_ppm')
    return wav, dep, err, wav_band, res_func


def summarize(res, names, dists, out):
    lines = [f'# {"parameter":<14s} {"injected":>12s} {"median":>12s} {"+1sigma":>10s} {"-1sigma":>10s} {"(med-inj)/sigma":>16s}']
    samples = res.posteriors['posterior_samples']
    for name, dist in zip(names, dists):
        if dist == 'fixed' or name not in samples:
            continue
        q16, q50, q84 = np.percentile(samples[name], [16, 50, 84])
        truth = TRUTHS.get(name, 0. if name.startswith('offset_') else np.nan)
        sigma = 0.5 * ( q84 - q16 )
        lines.append(f'{name:<16s} {truth:12.5g} {q50:12.5g} {q84 - q50:10.4g} {q50 - q16:10.4g} {( q50 - truth ) / sigma:16.2f}')
    lnZ = res.posteriors.get('lnZ', np.nan)
    lines.append(f'# lnZ = {lnZ:.3f}')
    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(out, 'recovery_summary.txt'), 'w') as f:
        f.write(text + '\n')

    corner_plot(samples, names, dists, out)


def corner_plot(samples, names, dists, out):
    ## Corner plot of the free parameters with the injected values; log-uniform parameters (refP) are shown as log10.
    try:
        import corner
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('corner/matplotlib not available: no corner plot.')
        return
    columns, labels, truths = [], [], []
    for name, dist in zip(names, dists):
        if dist == 'fixed' or name not in samples:
            continue
        truth = TRUTHS.get(name, 0. if name.startswith('offset_') else None)
        if dist == 'loguniform':
            columns.append(np.log10(samples[name]))
            labels.append(f'log10({name})')
            truths.append(None if truth is None else np.log10(truth))
        else:
            columns.append(samples[name])
            labels.append(name)
            truths.append(truth)
    fig = corner.corner(np.vstack(columns).T, labels=labels, truths=truths, show_titles=True, title_fmt='.4g',
                        title_kwargs={'fontsize': 9}, label_kwargs={'fontsize': 10})
    fig.savefig(os.path.join(out, 'corner.png'), dpi=120)
    plt.close(fig)


def main():
    args = parse_args()
    if args.truth_elements is not None and ( args.truth_chemistry or args.chemistry ) != 'fastchem':
        raise SystemExit('--truth-elements needs FastChem synthetic data (--chemistry or --truth-chemistry fastchem).')
    out = args.out or os.path.join(HERE, 'Analysis', 'EqInjection_' + configuration_tag(args))
    if args.plot_only:
        import pickle
        posteriors = glob(os.path.join(out, 'retrieval', '*posteriors.pkl'))
        if not posteriors:
            raise SystemExit(f'--plot-only: no finished run in {out}')
        with open(posteriors[0], 'rb') as f:
            samples = pickle.load(f)['posterior_samples']
        _, names, dists = build_priors(args, fixed=False)
        corner_plot(samples, names, dists, out)
        print(f'Wrote {os.path.join(out, "corner.png")}')
        return
    os.makedirs(out, exist_ok=True)
    print(f'Configuration: {configuration_tag(args)}; output: {out}; nthreads: {args.nthreads}')
    print(f'OMP_NUM_THREADS={os.environ.get("OMP_NUM_THREADS", "unset")}')

    ## Resume automatically from an existing checkpoint: a new run would overwrite it within checkpoint_every.
    checkpoint = checkpoint_file(args, out)
    if args.resume and args.restart:
        raise SystemExit('--resume and --restart exclude each other.')
    if args.resume and not os.path.exists(checkpoint):
        raise SystemExit(f'--resume: no checkpoint at {checkpoint}')
    resume = os.path.exists(checkpoint) and not args.restart
    print(f'Resuming from {checkpoint}' if resume else
          'Starting a new run' + (' (overwriting the existing checkpoint)' if os.path.exists(checkpoint) else ''))

    from chatak import load
    t0 = time.time()
    wav, dep, err, wav_band, res_func = synthetic_data(args, out)
    print(f'Synthetic data ready ({time.time() - t0:.0f} s).')

    priors, names, dists = build_priors(args, fixed=False)
    data = load(wavelength=wav, depth=dep, depth_err=err, wav_band=wav_band, res_func=res_func, priors=priors,
                pout=os.path.join(out, 'retrieval'), **model_settings(args, args.chemistry))

    t0 = time.time()
    res = data.fit(sampler=args.sampler, n_live_points=args.nlive, nthreads=args.nthreads if args.nthreads > 1 else None,
                   dynesty_save_states=True, checkpoint_every=10 * 60, dynesty_resume=resume, resume=resume)
    print(f'Retrieval finished ({( time.time() - t0 ) / 3600.:.2f} h).')
    summarize(res, names, dists, out)


## The guard is required: multiprocessing workers (sampler and FastChem grid) re-import this script.
if __name__ == '__main__':
    main()
