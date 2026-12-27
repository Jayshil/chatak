"""Injection-recovery tests of the cross-correlation likelihood of low-resolution depths (likelihood='crosscorr' in
chatak.load; see chatak/crosscorr.py), with BeAR or petitRADTRANS. The retrievals are meant to run on a cluster: see
cluster/submit_crosscorr_retrievals_gpu.lsf (BeAR, GPU) and cluster/submit_crosscorr_retrievals_petit.lsf (petitRADTRANS,
CPU).

A synthetic transmission spectrum like that of NIRSpec G395H (two detectors, NRS1 and NRS2, bins at R = 1350) is computed
at --truth-resolution, noise is added, and it is retrieved at --resolution with one of these likelihoods (--likelihood):
    gaussian         the standard likelihood, with an offset of NRS2
    crosscorr        the cross-correlation likelihood: continuum (quadratic polynomial per detector) and noise scale removed
    crosscorr-fixed  the same with noise_scale = 'fixed' (the uncertainties are taken as they are)
    regressors       the standard likelihood with the same continuum as linear regressors with wide uniform priors
--systematics adds continuum systematics to the data: an offset between the detectors, a slope across NRS1, and a
curvature across NRS2.

Expected results:
    - 'crosscorr-fixed' and 'regressors' give the same posteriors (they are the same likelihood; 'regressors' has six more
      parameters);
    - with --systematics, 'gaussian' is biased (it only knows the offset), and the others are not;
    - the 'crosscorr' posteriors are the same with and without --systematics, and wider than those of 'gaussian' without
      them: rprs in particular is mostly set by the depth level, which they do not use.

--code petit uses petitRADTRANS' correlated-k tables (R = 1000) for both the synthetic data and the retrieval (the two
resolutions are not used), with wider bins (R = 400) and the same signal-to-noise ratio per wavelength interval.

Other modes:
    --check      no retrieval: compares the likelihoods with each other at a few parameter values and times them
    --compare    table of the results of all finished retrievals (Analysis/Crosscorr_*/)

Examples:
    python Retrieval_crosscorr_injection.py --check --resolution 20000 --truth-resolution 40000
    python Retrieval_crosscorr_injection.py --likelihood crosscorr --systematics --gpu
    python Retrieval_crosscorr_injection.py --code petit --likelihood crosscorr --systematics
    python Retrieval_crosscorr_injection.py --compare

Environment (BeAR): BEAR_PATH and BEAR_OPACITY_PATH (or BEAR_MOLECULE_PATH, BEAR_CIA_PATH), see cluster/bear_env.sh.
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
sys.path.insert(0, HERE)

from Retrieval_bear_injection import opacity_settings

LIKELIHOODS = ('gaussian', 'crosscorr', 'crosscorr-fixed', 'regressors')
## Injected values: the warm sub-Saturn of Retrieval_bear_injection.py
TRUTHS = {'line-logH2O': -3.0, 'line-logCO2': -4.5, 'line-logCH4': -5.0, 'line-logCO': -3.5, 'isotemp': 900., 'ctp': 1e-3,
          'rprs': 0.10}
FIXED = {'refP': 1e-2, 'mp': 60., 'rst': 0.75}
DETECTORS = {'NRS1': (2.87, 3.72), 'NRS2': (3.82, 5.14)}
BIN_RESOLUTION, ERROR = 1350., 60.              # data bins, and their uncertainties (ppm)
PETIT_BIN_RESOLUTION = 400.                     # data bins with --code petit (correlated-k tables at R = 1000)
DEGREE = 2                                      # continuum polynomials (one per detector)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--likelihood', choices=LIKELIHOODS, default='crosscorr')
    parser.add_argument('--systematics', action='store_true', help='add continuum systematics to the data')
    parser.add_argument('--code', choices=['bear', 'bear-native', 'petit'], default='bear-native')
    parser.add_argument('--gpu', action='store_true', help='BeAR on the GPU (with nthreads > 1: needs MPS)')
    parser.add_argument('--resolution', type=int, default=100000, help='BeAR resolving power of the retrieval')
    parser.add_argument('--truth-resolution', type=int, default=200000, help='BeAR resolving power of the synthetic data')
    parser.add_argument('--sampler', default='dynamic_dynesty')
    parser.add_argument('--nlive', type=int, default=500)
    parser.add_argument('--nthreads', type=int, default=int(os.environ.get('LSB_DJOB_NUMPROC', 1)))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', default=None, help='output folder (default: Analysis/Crosscorr_<configuration>)')
    parser.add_argument('--restart', action='store_true', help='ignore an existing checkpoint')
    parser.add_argument('--check', action='store_true', help='compare the likelihoods at a few points; no retrieval')
    parser.add_argument('--compare', action='store_true', help='table of the finished retrievals')
    args = parser.parse_args()
    if args.code == 'petit' and args.gpu:
        parser.error('petitRADTRANS runs on the CPU: use --code petit without --gpu.')
    return args


def tag(args):
    if args.code == 'petit':
        return f"{args.likelihood}_{'systematics' if args.systematics else 'clean'}_petit"
    return ( f"{args.likelihood}_{'systematics' if args.systematics else 'clean'}_R{args.truth_resolution}-{args.resolution}"
             + ( '_native' if args.code == 'bear-native' else '' ) + ( '_gpu' if args.gpu else '' ) )


def data_grid(code):
    wav, R = {}, PETIT_BIN_RESOLUTION if code == 'petit' else BIN_RESOLUTION
    for ins, (lo, hi) in DETECTORS.items():
        wav[ins] = np.geomspace(lo, hi, int(np.log(hi / lo) * R) + 1)
    return wav, { ins: np.full(w.size, ERROR * np.sqrt(R / BIN_RESOLUTION)) for ins, w in wav.items() }


def scaled(ins, wavelength):
    lo, hi = DETECTORS[ins]
    return 2. * ( wavelength - lo ) / ( hi - lo ) - 1.


def systematics(ins, wavelength):
    ## Continuum systematics (ppm)
    x = scaled(ins, wavelength)
    return 100. * x if ins == 'NRS1' else 150. + 120. * x**2


def regressors(wav):
    return { ins: np.polynomial.legendre.legvander(scaled(ins, w), DEGREE) for ins, w in wav.items() }


def build_priors(likelihood, fixed=False):
    def prior(distribution, value):
        return {'distribution': distribution, 'hyperparameters': value}
    if fixed:
        return { name: prior('fixed', value) for name, value in {**TRUTHS, **FIXED}.items() }
    priors = { 'line-log' + species: prior('uniform', [-10., -0.5]) for species in ('H2O', 'CO2', 'CH4', 'CO') }
    priors.update({'ctp': prior('loguniform', [1e-6, 1e2]), 'isotemp': prior('uniform', [400., 1600.]),
                   'rprs': prior('uniform', [0.08, 0.12])})
    priors.update({ name: prior('fixed', value) for name, value in FIXED.items() })
    if likelihood == 'gaussian':
        priors['offset_NRS2'] = prior('uniform', [-1000., 1000.])
    if likelihood == 'regressors':
        priors.update({ f'theta{k}_{ins}': prior('uniform', [-1e4, 1e4]) for ins in DETECTORS for k in range(DEGREE + 1) })
    return priors


def make_data(args, likelihood, wav, dep, err, pout, resolution, fixed=False):
    from chatak import load
    if args.code == 'petit':
        code, has_cia = dict(code='petit', petit_vmr=True, resolution='c-k'), True
    else:
        opacities, has_cia = opacity_settings()
        code = dict(code=args.code, resolution=resolution, bear_settings=dict(opacities, use_gpu=args.gpu))
    settings = {}
    if likelihood.startswith('crosscorr'):
        settings = dict(likelihood='crosscorr',
                        crosscorr_settings={'degree': DEGREE, 'noise_scale': 'fixed' if likelihood.endswith('fixed') else 'free'})
    if likelihood == 'regressors':
        settings = dict(LM_regressors=regressors(wav))
    return load(wavelength=wav, depth=dep, depth_err=err, priors=build_priors(likelihood, fixed), pout=pout,
                mode='transmission', pressure_range=[-6, 2], filling_species={'H2': 0.5, 'He': 0.085114},
                cia=['H2--H2', 'H2--He'] if has_cia else [], rayleigh_species=['H2', 'He'], **code, **settings)


def synthetic_data(args, out):
    ## The same noise for all configurations (seed), so that their results can be compared directly.
    from chatak import model
    wav, err = data_grid(args.code)
    files = { ins: os.path.join(out, f'synthetic_{ins}.txt') for ins in wav }
    if all(os.path.exists(f) for f in files.values()):
        return wav, { ins: np.loadtxt(files[ins], usecols=1) for ins in wav }, err
    data = make_data(args, 'gaussian', wav, { ins: np.zeros_like(w) for ins, w in wav.items() }, err,
                     os.path.join(out, 'truth_model'), args.truth_resolution, fixed=True)
    truth = model(data)
    truth.generate_forward_models({**TRUTHS, **FIXED}, rebin=True)
    if not truth.modelOK:
        raise RuntimeError(f'The injected model is invalid: {truth.invalid_reason}')
    rng, dep = np.random.default_rng(args.seed), {}
    for ins, w in wav.items():
        clean = np.array(truth.model_spec[ins]['spectrum'])
        dep[ins] = clean + rng.normal(0., err[ins]) + ( systematics(ins, w) if args.systematics else 0. )
        np.savetxt(files[ins], np.column_stack([w, dep[ins], err[ins], clean]),
                   header='wavelength_micron depth_ppm depth_err_ppm noiseless_model_ppm')
    del truth, data
    gc.collect()            # frees BeAR's (GPU) memory before the retrieval
    return wav, dep, err


def check(args):
    ## The likelihoods at a few parameter values. For 'regressors', the coefficients are those that maximise the
    ## likelihood: for a Gaussian, this gives the same lnL differences as integrating over them ('crosscorr-fixed').
    from chatak import model
    out = args.out or os.path.join(HERE, 'Analysis', 'CrosscorrCheck_' + tag(args))
    os.makedirs(out, exist_ok=True)
    wav, dep, err = synthetic_data(args, out)
    models = { name: model(make_data(args, name, wav, dep, err, os.path.join(out, name), args.resolution))
               for name in LIKELIHOODS }
    rng = np.random.default_rng(0)
    points = [dict(TRUTHS)] + [dict(TRUTHS, **{'line-logH2O': rng.uniform(-6., -1.), 'line-logCO2': rng.uniform(-7., -2.),
                                               'isotemp': rng.uniform(600., 1300.), 'ctp': 10**rng.uniform(-4., 1.),
                                               'rprs': rng.uniform(0.095, 0.105)}) for _ in range(5)]
    B = regressors(wav)
    values, seconds = { name: [] for name in LIKELIHOODS }, { name: [] for name in LIKELIHOODS }
    for point in points:
        for name, m in models.items():
            p = {**point, **FIXED}
            if name == 'gaussian':
                p['offset_NRS2'] = 0.
            if name == 'regressors':
                p.update({ f'theta{k}_{ins}': 0. for ins in wav for k in range(DEGREE + 1) })
                m.generate_forward_models(p, rebin=True)
                for ins in wav:
                    r = ( dep[ins] - m.model_spec[ins]['spectrum'] ) / err[ins]
                    c = np.linalg.lstsq(B[ins] / err[ins][:, None], r, rcond=None)[0]
                    p.update({ f'theta{k}_{ins}': c[k] for k in range(DEGREE + 1) })
            t0 = time.perf_counter()
            m.generate_forward_models(p, rebin=True)
            values[name].append(m.get_loglikelihood(p))
            seconds[name].append(time.perf_counter() - t0)
    lines = [f'# {tag(args)}: lnL relative to the injected values (first line: lnL at the injected values)',
             '# point ' + ' '.join(f'{name:>16s}' for name in LIKELIHOODS)]
    lines.append('  truth ' + ' '.join(f'{values[name][0]:16.4f}' for name in LIKELIHOODS))
    for k in range(1, len(points)):
        lines.append(f'  {k:5d} ' + ' '.join(f'{values[name][k] - values[name][0]:16.4f}' for name in LIKELIHOODS))
    delta = np.diff([values['crosscorr-fixed'], values['regressors']], axis=0)[0]
    worst = np.max(np.abs(delta - delta[0]))
    lines.append(f'# largest difference between crosscorr-fixed and regressors: {worst:.2e}')
    lines.append('# median time per likelihood (ms): ' + ', '.join(f'{n} {1e3 * np.median(t):.2f}' for n, t in seconds.items()))
    print('\n'.join(lines))
    with open(os.path.join(out, 'check_summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    if not worst < 1e-3:
        sys.exit('FAILED: crosscorr-fixed and regressors differ.')


def summarize(res, args, out):
    samples = res.posteriors['posterior_samples']
    lines = [f'# {"parameter":<14s} {"injected":>10s} {"median":>10s} {"+1sigma":>10s} {"-1sigma":>10s} {"(med-inj)/sigma":>16s}']
    for name, truth in TRUTHS.items():
        values = np.asarray(samples[name])
        if name == 'ctp':
            name, truth, values = 'log10(ctp)', np.log10(truth), np.log10(values)
        q16, q50, q84 = np.percentile(values, [16, 50, 84])
        lines.append(f'{name:<16s} {truth:10.5g} {q50:10.5g} {q84 - q50:10.3g} {q50 - q16:10.3g} '
                     f'{( q50 - truth ) / ( 0.5 * ( q84 - q16 ) ):16.2f}')
    lines.append(f'# lnZ = {res.posteriors.get("lnZ", np.nan):.3f}')
    print('\n'.join(lines))
    with open(os.path.join(out, 'recovery_summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


def plots(res, out):
    ## Data, models, and corner plot of the retrieval (a problem here must not hide the finished retrieval).
    try:
        import matplotlib
        matplotlib.use('Agg')
        from chatak import RetrievalPlots
        figures = RetrievalPlots(res, nsamples=100)
        figures.full_model(show_components=True, save=True)
        figures.detrended_spectrum(R_bin=3000, save=True)
    except Exception as e:
        print(f'Plots not made: {e!r}')


def compare():
    files = sorted(glob(os.path.join(HERE, 'Analysis', 'Crosscorr_*', 'recovery_summary.txt')))
    if not files:
        sys.exit('No finished retrievals (Analysis/Crosscorr_*/recovery_summary.txt).')
    table = {}
    for path in files:
        rows = [line.split() for line in open(path) if not line.startswith('#')]
        table[os.path.basename(os.path.dirname(path))[len('Crosscorr_'):]] = { r[0]: r for r in rows }
    for name in next(iter(table.values())):
        print(f'\n{name}  (injected: {next(iter(table.values()))[name][1]})')
        for config, rows in table.items():
            _, _, median, up, down, bias = rows[name]
            print(f'  {config:<55s} {median:>10s} +{up} -{down}   {bias:>6s} sigma')


def main():
    args = parse_args()
    if args.compare:
        return compare()
    if args.check:
        return check(args)
    out = args.out or os.path.join(HERE, 'Analysis', 'Crosscorr_' + tag(args))
    os.makedirs(out, exist_ok=True)
    prefix = {'dynamic_dynesty': '_dynesty_DNS_', 'dynesty': '_dynesty_NS_'}.get(args.sampler, args.sampler + '_')
    resume = os.path.exists(os.path.join(out, 'retrieval', prefix + '_checkpoint.pkl')) and not args.restart
    print(f'Configuration: {tag(args)}; output: {out}; nthreads: {args.nthreads}; resume: {resume}', flush=True)
    wav, dep, err = synthetic_data(args, out)
    data = make_data(args, args.likelihood, wav, dep, err, os.path.join(out, 'retrieval'), args.resolution)
    t0 = time.time()
    res = data.fit(sampler=args.sampler, n_live_points=args.nlive, nthreads=args.nthreads if args.nthreads > 1 else None,
                   dynesty_save_states=True, checkpoint_every=10 * 60, dynesty_resume=resume, resume=resume)
    print(f'Retrieval finished ({( time.time() - t0 ) / 3600.:.2f} h).')
    summarize(res, args, out)
    plots(res, out)


## The guard is required: multiprocessing workers re-import this script.
if __name__ == '__main__':
    main()
