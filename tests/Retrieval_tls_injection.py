"""Injection-recovery test of the stellar contamination (transit light source effect) retrievals (meant to run on a
cluster; see cluster/submit_tls_retrievals.lsf).

A synthetic transmission spectrum of a mini-Neptune transiting an M dwarf (free chemistry, isothermal) is generated on
the wavelengths, uncertainties, and NIRCam response functions of the M1 data set, with unocculted spots and/or faculae,
and Gaussian noise. It is then retrieved, and the posteriors are compared with the injected values (recovery_summary.txt).

Examples:
    python Retrieval_tls_injection.py --truth spots --model spots                     # fspot, Tspot
    python Retrieval_tls_injection.py --truth spots --model spots --free-tphot        # + Tphot (Gaussian prior)
    python Retrieval_tls_injection.py --truth spots+faculae --model spots+faculae     # + ffac, Tfac
    python Retrieval_tls_injection.py --truth none --model spots                      # null test: fspot -> 0
    python Retrieval_tls_injection.py --truth spots --model none                      # bias when it is ignored

Run it from the tests/ folder or anywhere (paths are relative to this file).
"""
import argparse
import os
import time
from glob import glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

## Injected ("true") values. The planet is scaled so that the contamination (a few per cent of the ~2500 ppm depth)
## is well above the M1 uncertainties (~15 ppm per bin).
TEFF = 3400.
TRUTHS = {'line-logH2O': -2.5, 'line-logCO2': -4.0, 'line-logCH4': -3.0, 'isotemp': 600., 'refP': 1e-2,
          'fspot': 0.08, 'Tspot': 2900., 'ffac': 0.10, 'Tfac': 3650., 'Tphot': TEFF}
RPRS, RST, MP = 0.05, 0.40, 10.0
INSTRUMENTS = ['F322W2', 'F444W', 'F150W2-F322', 'F150W2-F444']
CHOICES = ['none', 'spots', 'spots+faculae']


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--truth', choices=CHOICES, default='spots', help='stellar heterogeneities of the synthetic data')
    parser.add_argument('--model', choices=CHOICES, default=None, help='stellar heterogeneities retrieved (default: --truth)')
    parser.add_argument('--free-tphot', action='store_true',
                        help='retrieve Tphot (truncated normal prior: TEFF +- 50 K) instead of fixing it to TEFF')
    parser.add_argument('--sampler', default='dynamic_dynesty')
    parser.add_argument('--nlive', type=int, default=500)
    parser.add_argument('--nthreads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', os.environ.get('LSB_DJOB_NUMPROC', 1))),
                        help='sampler processes (default: the cores of the SLURM/LSF job)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', default=None, help='output folder (default: Analysis/TLSInjection_<configuration>)')
    parser.add_argument('--restart', action='store_true',
                        help='start the sampling from scratch even if a checkpoint exists (the checkpoint is overwritten)')
    args = parser.parse_args()
    args.model = args.model or args.truth
    if args.free_tphot and args.model == 'none':
        parser.error('--free-tphot needs stellar heterogeneities in the model (--model spots or spots+faculae).')
    return args


def configuration_tag(args):
    return f'truth-{args.truth}_model-{args.model}' + ( '_free-tphot' if args.free_tphot else '' )


def checkpoint_file(args, out):
    ## As named by chatak.fit: <pout>/<sampler prefix>_checkpoint.pkl
    prefix = {'dynamic_dynesty': '_dynesty_DNS_', 'dynesty': '_dynesty_NS_'}.get(args.sampler, args.sampler + '_')
    return os.path.join(out, 'retrieval', prefix + '_checkpoint.pkl')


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


def build_priors(heterogeneities, fixed, free_tphot=False):
    ## fixed=True: all parameters at their injected values (synthetic data); otherwise the retrieval priors.
    from chatak import utils
    names, dists, hypers = [], [], []
    def add(name, dist, hyper):
        names.append(name)
        dists.append('fixed' if fixed and name in TRUTHS else dist)
        hypers.append(TRUTHS[name] if fixed and name in TRUTHS else hyper)

    for species in ('H2O', 'CO2', 'CH4'):
        add('line-log' + species, 'uniform', [-10., -0.5])
    add('isotemp', 'uniform', [300., 1200.])
    add('refP', 'loguniform', [1e-5, 1e1])
    if heterogeneities != 'none':
        ## Spots cooler and faculae hotter than the photosphere (avoids swapping the two).
        add('fspot', 'uniform', [0., 0.5])
        add('Tspot', 'uniform', [2300., TEFF - 50.])
        if heterogeneities == 'spots+faculae':
            add('ffac', 'uniform', [0., 0.5])
            add('Tfac', 'uniform', [TEFF + 50., TEFF + 1000.])
        if free_tphot and not fixed:
            add('Tphot', 'truncatednormal', [TEFF, 50., TEFF - 200., TEFF + 200.])
    for name, value in [('rprs', RPRS), ('mp', MP), ('rst', RST)]:
        add(name, 'fixed', value)
    for ins in INSTRUMENTS:
        add('offset_' + ins, 'fixed', 0.)
        add('sigma_w_' + ins, 'fixed', 0.)
    return utils.generate_priors(names, dists, hypers), names, dists


def model_settings():
    return dict(mode='transmission', pressure_range=[-6, 2], filling_species={'H2': 37, 'He': 12}, filling_line=[],
                rayleigh_species=['H2', 'He'], cia=['H2--H2', 'H2--He'], resolution='c-k', star_effective_temperature=TEFF)


def synthetic_data(args, out):
    ## Generate (or reload) the synthetic spectrum with the injected parameters, and add Gaussian noise.
    from chatak import load, model
    wav, err, wav_band, res_func = load_observations()
    files = {ins: os.path.join(out, f'synthetic_{ins}.txt') for ins in INSTRUMENTS}
    if all(os.path.exists(f) for f in files.values()):
        dep = {ins: np.loadtxt(files[ins], usecols=1) for ins in INSTRUMENTS}
        return wav, dep, err, wav_band, res_func

    priors, _, _ = build_priors(args.truth, fixed=True)
    data = load(wavelength=wav, depth={ins: np.zeros_like(wav[ins]) for ins in INSTRUMENTS}, depth_err=err,
                wav_band=wav_band, res_func=res_func, priors=priors, pout=os.path.join(out, 'truth_model'),
                **model_settings())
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
    return wav, dep, err, wav_band, res_func


def injected_value(name, args):
    ## Injected value of a retrieved parameter (fspot/ffac = 0 if the data have no spots/faculae).
    if name == 'fspot' and args.truth == 'none':
        return 0.
    if name == 'ffac' and args.truth != 'spots+faculae':
        return 0.
    if name in ('Tspot', 'Tfac') and ( args.truth == 'none' or ( name == 'Tfac' and args.truth == 'spots' ) ):
        return np.nan
    return TRUTHS.get(name, np.nan)


def summarize(res, names, dists, args, out):
    lines = [f'# {"parameter":<14s} {"injected":>12s} {"median":>12s} {"+1sigma":>10s} {"-1sigma":>10s} {"(med-inj)/sigma":>16s}']
    samples = res.posteriors['posterior_samples']
    for name, dist in zip(names, dists):
        if dist == 'fixed' or name not in samples:
            continue
        q16, q50, q84 = np.percentile(samples[name], [16, 50, 84])
        truth = injected_value(name, args)
        sigma = 0.5 * ( q84 - q16 )
        lines.append(f'{name:<16s} {truth:12.5g} {q50:12.5g} {q84 - q50:10.4g} {q50 - q16:10.4g} {( q50 - truth ) / sigma:16.2f}')
    if 'fspot' in samples:
        lines.append(f'# fspot: 95% upper limit = {np.percentile(samples["fspot"], 95):.4f}')
    lines.append(f'# lnZ = {res.posteriors.get("lnZ", np.nan):.3f}')
    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(out, 'recovery_summary.txt'), 'w') as f:
        f.write(text + '\n')
    corner_plot(samples, names, dists, args, out)


def corner_plot(samples, names, dists, args, out):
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
        truth = injected_value(name, args)
        truth = None if not np.isfinite(truth) else truth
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
    out = args.out or os.path.join(HERE, 'Analysis', 'TLSInjection_' + configuration_tag(args))
    os.makedirs(out, exist_ok=True)
    print(f'Configuration: {configuration_tag(args)}; output: {out}; nthreads: {args.nthreads}')

    ## Resume automatically from an existing checkpoint: a new run would overwrite it within checkpoint_every.
    checkpoint = checkpoint_file(args, out)
    resume = os.path.exists(checkpoint) and not args.restart
    print(f'Resuming from {checkpoint}' if resume else
          'Starting a new run' + (' (overwriting the existing checkpoint)' if os.path.exists(checkpoint) else ''))

    from chatak import load
    wav, dep, err, wav_band, res_func = synthetic_data(args, out)

    priors, names, dists = build_priors(args.model, fixed=False, free_tphot=args.free_tphot)
    data = load(wavelength=wav, depth=dep, depth_err=err, wav_band=wav_band, res_func=res_func, priors=priors,
                pout=os.path.join(out, 'retrieval'), **model_settings())

    t0 = time.time()
    res = data.fit(sampler=args.sampler, n_live_points=args.nlive, nthreads=args.nthreads if args.nthreads > 1 else None,
                   dynesty_save_states=True, checkpoint_every=10 * 60, dynesty_resume=resume, resume=resume)
    print(f'Retrieval finished ({( time.time() - t0 ) / 3600.:.2f} h).')
    summarize(res, names, dists, args, out)


## The guard is required: multiprocessing workers re-import this script.
if __name__ == '__main__':
    main()
