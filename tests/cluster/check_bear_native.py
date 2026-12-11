"""code='bear-native' (BeAR's own retrieval models, chatak/bear_native.py) on the GPU: agreement with the CPU and with
code='bear' (chatak's extension), the two likelihood routes, and the time per likelihood. Short job, no retrieval (see
submit_bear_native_check.lsf).

Setup: the four NIRCam instruments of tests/Retrieval_bear_injection.py in its bear-native configuration (BeAR's
H2/He ratio, refP fixed, rprs fitted, no response functions). Cases: free, eq, and free-occ (occultation spectrum:
Guillot profile, rprs fixed, stellar grid BEAR_STELLAR_GRID); eq-occ is not available (FastChem grid mode). Per case, the injected spectrum is a code='bear' model at
--reference-resolution (or the highest of --resolutions), plus noise; it also serves as the reference for the accuracy
of the models. At each resolution, and at --points parameter values (the injected ones and random draws around them):

  - binned spectra: native GPU - native CPU, native GPU - bear (GPU extension), and both against the reference;
  - log-likelihoods: route L (bear_settings['likelihood'] = 'bear', BeAR's computeLikelihood) - route M ('chatak'),
    native GPU - native CPU, native - bear;
  - median time per likelihood: bear (GPU, shared spectrum), native route M and route L (GPU), and native route M on
    the CPU (one OpenMP thread, fewer calls).

The native and bear grids differ (BeAR's own grid includes the data bin edges), so their spectra differ by the
opacity-sampling noise of the model resolution; the reference shows which of the two is closer.

Results: tests/Analysis/BeARNativeCheck/summary.txt.
"""
import argparse
import gc
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', '..'))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cases', nargs='+', default=['free', 'eq'], help='cases of Retrieval_bear_injection.py')
    parser.add_argument('--resolutions', type=int, nargs='+', default=[2000, 20000], help='BeAR resolving powers')
    parser.add_argument('--reference-resolution', type=int, default=100000,
                        help='resolving power of the injected/reference model (code=bear; 0: highest of --resolutions)')
    parser.add_argument('--points', type=int, default=20, help='parameter values for the likelihood comparisons')
    parser.add_argument('--calls', type=int, default=300, help='likelihood evaluations per GPU timing')
    parser.add_argument('--cpu-calls', type=int, default=20, help='likelihood evaluations for the CPU timing')
    parser.add_argument('--no-gpu', action='store_true', help='CPU only (to test this script on a CPU-only build)')
    parser.add_argument('--star-teff', type=float, default=4500.,
                        help='stellar effective temperature [K] of the occultation cases (in the stellar grid)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', default=os.path.join(HERE, '..', 'Analysis', 'BeARNativeCheck'))
    return parser.parse_args()


def build(case, code, resolution, gpu, depth, out, likelihood='chatak', star_teff=4500.):
    ## A chatak model of the bear-native setup with code 'bear' or 'bear-native' (all parameters fixed at the truth).
    import Retrieval_bear_injection as R
    from chatak import load, model
    args = argparse.Namespace(case=case, gpu=gpu, backend='auto', resolution=resolution, code='bear-native',
                              likelihood=likelihood, star_teff=star_teff, nthreads=1)
    wav, err, _, _ = R.load_observations(response=False)
    priors, _, _ = R.build_priors(case, fixed=True, native=True)
    if depth is None:
        depth = { ins: np.zeros_like(wav[ins]) for ins in R.INSTRUMENTS }
    tag = f'{case}_{code}_{likelihood}_R{resolution}_{"gpu" if gpu else "cpu"}'
    data = load(wavelength=wav, depth=depth, depth_err=err, wav_band=None, res_func=None, priors=priors,
                pout=os.path.join(out, 'run_' + tag), share_spectra=True, **R.model_settings(args, code))
    values = { name: prior['hyperparameters'] for name, prior in priors.items() }
    return model(data), values, err, R.INSTRUMENTS


def binned(m, values, instruments):
    m.generate(dict(values), True)
    if not m.modelOK:
        raise RuntimeError(f'Invalid model: {m.invalid_reason}')
    return { ins: np.copy(m.model_spec[ins]['spectrum']) for ins in instruments }


def loglike(m, values):
    ## fit.loglike's evaluation (without creating fit, whose constructor runs the sampler).
    p = dict(values)
    if m.native_likelihood:
        value = m.native_loglike(p)
        return -1e101 if value is None else value
    m.generate(p, True)
    return m.get_loglikelihood(p) if m.modelOK else -1e101


def perturb(values, case, rng):
    p = dict(values)
    if case.endswith('-occ'):
        ## occultations: Guillot profile, rprs fixed
        p['Teq'] = values['Teq'] * ( 1. + 0.05 * rng.standard_normal() )
        p['kappaIR'] = values['kappaIR'] * 10**( 0.2 * rng.standard_normal() )
        p['gamma'] = values['gamma'] * 10**( 0.1 * rng.standard_normal() )
    else:
        p['isotemp'] = values['isotemp'] * ( 1. + 0.05 * rng.standard_normal() )
        p['rprs'] = values['rprs'] * ( 1. + 0.002 * rng.standard_normal() )
    if case.startswith('free'):
        for name in values:
            if name.startswith('line-log'):
                p[name] = values[name] + 0.3 * rng.standard_normal()
    else:
        p['logZ'] = values['logZ'] + 0.2 * rng.standard_normal()
        p['CtoO'] = float(np.clip(values['CtoO'] + 0.05 * rng.standard_normal(), 0.15, 1.4))
    return p


def time_likelihood(m, values, case, calls):
    rng = np.random.default_rng(1)
    for _ in range(3):
        loglike(m, values)
    times = []
    for _ in range(calls):
        p = perturb(values, case, rng)
        t0 = time.perf_counter()
        loglike(m, p)
        times.append(time.perf_counter() - t0)
    return 1e3 * np.median(times)


def stats(d):
    return np.max(np.abs(d)), np.sqrt(np.mean(d**2))


def main():
    args = parse_args()
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    gpu = not args.no_gpu
    lines = [f'# code=bear-native, GPU: {gpu}; 4 NIRCam instruments, bear-native setup; {args.points} parameter values '
             f'for the likelihoods; timings: median of {args.calls} (GPU) and {args.cpu_calls} (CPU) evaluations']
    timing_lines = ['\n## Time per likelihood (ms)', f'  {"case":8s} {"R":>6s} {"bear":>8s} {"native M":>9s} '
                    f'{"native L":>9s} {"native M CPU":>13s}']
    for case in args.cases:
        ## Injected spectrum and reference: code='bear' at the reference resolution.
        reference_resolution = args.reference_resolution or max(args.resolutions)
        m, values, err, instruments = build(case, 'bear', reference_resolution, gpu, None, out,
                                            star_teff=args.star_teff)
        reference = binned(m, values, instruments)
        del m; gc.collect()             # frees the BeAR objects (and their GPU memory)
        rng = np.random.default_rng(args.seed)
        depth = { ins: reference[ins] + rng.normal(0., err[ins]) for ins in instruments }
        points = [dict(values)] + [ perturb(values, case, rng) for _ in range(args.points - 1) ]
        nbins = sum(len(err[ins]) for ins in instruments)

        for resolution in args.resolutions:
            spectra, lnl, timing = {}, {}, {}
            runs = [('bear', 'bear', 'chatak', gpu, args.calls), ('native M', 'bear-native', 'chatak', gpu, args.calls),
                    ('native L', 'bear-native', 'bear', gpu, args.calls)]
            if gpu:
                runs.append(('native M CPU', 'bear-native', 'chatak', False, args.cpu_calls))
            for label, code, likelihood, on_gpu, calls in runs:
                t0 = time.perf_counter()
                m, values, _, _ = build(case, code, resolution, on_gpu, depth, out, likelihood, args.star_teff)
                if likelihood == 'chatak':
                    spectra[label] = binned(m, values, instruments)
                setup = time.perf_counter() - t0
                lnl[label] = np.array([ loglike(m, p) for p in points ])
                timing[label] = time_likelihood(m, values, case, calls)
                del m; gc.collect()             # frees the BeAR objects (and their GPU memory)
                print(f'{case} R={resolution} {label}: set-up and first model {setup:.1f} s, {timing[label]:.2f} ms per '
                      f'likelihood, lnL at the truth {lnl[label][0]:.3f} (chi2/N ~ '
                      f'{(-2 * lnl[label][0] - sum(np.sum(np.log(2 * np.pi * err[i]**2)) for i in instruments)) / nbins:.3f})',
                      flush=True)

            lines.append(f'\n## case {case}, R = {resolution}')
            pairs = [('native M', 'bear')]
            if 'native M CPU' in spectra:
                pairs.insert(0, ('native M', 'native M CPU'))
            for a, b in pairs:
                lines.append(f'  binned spectra, {a} - {b}:')
                for ins in instruments:
                    mx, rms = stats(spectra[a][ins] - spectra[b][ins])
                    lines.append(f'    {ins:12s} max |d| {mx:8.3f} ppm, rms {rms:7.3f} ppm')
            lines.append(f'  rms error vs the R = {reference_resolution} bear model (ppm):')
            for ins in instruments:
                errors = ', '.join(f'{label} {stats(spectra[label][ins] - reference[ins])[1]:6.2f}' for label in spectra)
                lines.append(f'    {ins:12s} {errors}')
            lnl_pairs = [('native L', 'native M'), ('native M', 'bear')]
            if 'native M CPU' in lnl:
                lnl_pairs.insert(1, ('native M', 'native M CPU'))
            for a, b in lnl_pairs:
                d = lnl[a] - lnl[b]
                lines.append(f'  lnL, {a} - {b}: max |d| {np.max(np.abs(d)):.3e}, mean {np.mean(d):+.3e} '
                             f'(lnL at the truth: {lnl[a][0]:.3f} vs {lnl[b][0]:.3f})')
            timing_lines.append(f'  {case:8s} {resolution:6d} ' + ' '.join(
                f'{timing.get(label, np.nan):{width}.2f}' for label, width in
                (('bear', 8), ('native M', 9), ('native L', 9), ('native M CPU', 13))))
            text = '\n'.join(lines + timing_lines)
            with open(os.path.join(out, 'summary.txt'), 'w') as f:      # written after each step (partial results)
                f.write(text + '\n')
    print('\n'.join(lines + timing_lines))


if __name__ == '__main__':
    main()
