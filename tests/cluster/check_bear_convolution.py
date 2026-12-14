"""Response functions, convolution and per-point resolving power on the GPU: code='bear-native' (BeAR filters and
convolves inside its retrieval) and code='bear' (chatak convolves the extension's spectra with its sparse Gaussian
matrices, chatak/utils.py). Short job, no retrieval (see submit_bear_convolution_check.lsf).

Setup: the four NIRCam instruments of tests/Retrieval_bear_injection.py in its bear-native configuration (BeAR's
H2/He ratio), cases free (transmission) and free-occ (occultation, stellar grid BEAR_STELLAR_GRID at --star-teff).
The data are a code='bear' model at --resolution (no response, no convolution) plus noise. Configurations:

    plain           no response function, no convolution
    response        NIRCam response functions (wav_band / res_func)
    conv            convolution, R_inst = --rinst for all instruments
    response+conv   both
    conv-array      a resolving power per data point, all equal to --rinst (must equal conv exactly)
    stepped         per-point R: --r-low in the outer thirds of each instrument, --r-high in the middle third
    conv-low        R_inst = --r-low;  conv-high: R_inst = --r-high (the plateaus of stepped)

For each: binned spectra of bear-native on the GPU and the CPU (the CPU only for --cpu-configs), of code='bear' on
the GPU, and lnL at --points parameter values (the injected ones and random draws); BeAR's likelihood (route L) where
it is allowed (it must refuse transmission with response functions); the flat-line normalisation of the response
functions on the GPU and the CPU; and the time per likelihood. Then the convolution timing at --rinst-timing.

Expected (from the CPU tests on the laptop, R = 100,000):
  - conv-array - conv: 0 (both codes); stepped: the plateaus equal conv-low / conv-high (code='bear' exactly: its
    plateau configurations share one data object, so one model grid; bear-native exactly in the outer thirds, and
    in the middle third up to the opacity-sampling noise, since its grid follows the outermost FWHM: a few ppm);
  - native GPU - CPU: ~0.01 ppm, except bug #5 (CO Li2015 pressure interpolation on the GPU, up to ~2 ppm in F444W for
    occultations);
  - native - bear: F322W2 / F444W ~0.05-0.2 ppm rms with convolution; F150W2 ~1-3 ppm rms (the two grids of 1-2 micron
    differ: sampling noise); the response-function effect agrees to <~0.1 ppm rms (CPU: 0.002-0.094);
  - route L - route M: <~1e-6 in lnL. (native - bear lnL: ~1 at the injected values; at the perturbed points the
    models are far from the data, lnL ~ -1e5 to -1e6, so 0.2 ppm spectral differences give ~100.)
Results: <out>/summary.txt (PASS/FAIL for the exact checks; the rest for inspection), written after each case; the
timing at --rinst-timing runs last.

V100 (and other GPUs with 96 KB or less of opt-in shared memory per block): BeAR's GPU convolution
(src/CUDA_kernels/convolution_kernels.cu) asks for exactly 96 KB of dynamic shared memory once an instrument's tile
needs more than 48 KB; with the kernel's 8 bytes of static shared memory that exceeds the V100's limit (98,304 bytes in
all), and BeAR ends the process ("GPUassert: invalid argument ... convolution_kernels.cu 241", job 30766464). At BeAR
R = 100,000 the tiles are 41-51 KB at R_inst = 100 (F322W2 and F444W above 48 KB) and 15 KB at R_inst = 400. chatak now
raises a BeARNativeError instead (bear_native.NativeRetrieval._check_gpu_convolution); the timing records it. A100 /
H100 (and A10 / A40) have more shared memory and are not affected.
"""
import argparse
import gc
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', '..'))

from check_bear_native import perturb, loglike       # noqa: E402

CONFIGS = ['plain', 'response', 'conv', 'response+conv', 'conv-array', 'stepped', 'conv-low', 'conv-high']


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cases', nargs='+', default=['free', 'free-occ'])
    parser.add_argument('--resolution', type=int, default=100000, help='BeAR resolving power (opacity sampling)')
    parser.add_argument('--rinst', type=float, default=1000., help='instrument resolving power of conv')
    parser.add_argument('--r-low', type=float, default=400.)
    parser.add_argument('--r-high', type=float, default=3000.)
    parser.add_argument('--rinst-timing', type=float, nargs='*', default=[100.],
                        help='further instrument resolving powers for the convolution timing')
    parser.add_argument('--cpu-configs', nargs='*', default=['plain', 'response', 'conv', 'response+conv', 'stepped'])
    parser.add_argument('--points', type=int, default=10, help='parameter values for the likelihood comparisons')
    parser.add_argument('--calls', type=int, default=100, help='likelihood evaluations per GPU timing')
    parser.add_argument('--no-gpu', action='store_true', help='CPU only (to test this script on a CPU-only build)')
    parser.add_argument('--star-teff', type=float, default=3000.)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', default=os.path.join(HERE, '..', 'Analysis', 'BeARConvolutionCheck'))
    return parser.parse_args()


def resolving_power(config, wav, args):
    if config in ('plain', 'response'):
        return None
    if config in ('conv', 'response+conv'):
        return { ins: args.rinst for ins in wav }
    if config == 'conv-array':
        return { ins: np.full(wav[ins].size, args.rinst) for ins in wav }
    if config == 'conv-low':
        return { ins: args.r_low for ins in wav }
    if config == 'conv-high':
        return { ins: args.r_high for ins in wav }
    if config == 'stepped':
        out = {}
        for ins in wav:
            n = wav[ins].size
            r = np.full(n, args.r_low)
            r[n // 3: 2 * n // 3] = args.r_high
            out[ins] = r
        return out
    if config.startswith('conv-R'):
        return { ins: float(config[len('conv-R'):]) for ins in wav }
    raise ValueError(config)


def build(case, code, config, gpu, depth, out, args, likelihood='chatak', data=None):
    ## A chatak model of the bear-native setup (all parameters fixed at the truth) for a configuration; with data, a
    ## model of that data object (its model grid; code='bear' extends the model range for the convolution, so models of
    ## one data object share the grid if the first has the widest instrument profile).
    import Retrieval_bear_injection as R
    from chatak import load, model
    ns = argparse.Namespace(case=case, gpu=gpu, backend='auto', resolution=args.resolution, code='bear-native',
                            likelihood=likelihood, star_teff=args.star_teff, nthreads=1)
    response = config in ('response', 'response+conv')
    wav, err, wav_band, res_func = R.load_observations(response=response)
    priors, _, _ = R.build_priors(case, fixed=True, native=True)
    if depth is None:
        depth = { ins: np.zeros_like(wav[ins]) for ins in R.INSTRUMENTS }
    tag = f'{case}_{code}_{likelihood}_{config}_{"gpu" if gpu else "cpu"}'
    if data is None:
        data = load(wavelength=wav, depth=depth, depth_err=err, wav_band=wav_band if response else None,
                    res_func=res_func if response else None, priors=priors, pout=os.path.join(out, 'run_' + tag),
                    share_spectra=True, **R.model_settings(ns, code))
    rp = resolving_power(config, wav, args)
    m = model(data, convolve=rp is not None, resolving_power=rp)
    values = { name: prior['hyperparameters'] for name, prior in priors.items() }
    return m, values, err, wav, R.INSTRUMENTS


def binned(m, values, instruments):
    m.generate(dict(values), True)
    if not m.modelOK:
        raise RuntimeError(f'Invalid model: {m.invalid_reason}')
    return { ins: np.copy(m.model_spec[ins]['spectrum']) for ins in instruments }


def time_likelihood(m, values, case, calls):
    rng = np.random.default_rng(1)
    loglike(m, values)
    times = []
    for _ in range(calls):
        p = perturb(values, case, rng)
        t0 = time.perf_counter()
        loglike(m, p)
        times.append(time.perf_counter() - t0)
    return 1e3 * np.median(times)


def rms_max(d, edge=0):
    d = d[edge:len(d) - edge] if edge else d
    return np.sqrt(np.mean(d**2)), np.max(np.abs(d))


def normalisation(m):
    native = getattr(m, 'native', None)
    if native is None or native._retrieval is None:
        return None
    return native._retrieval.get('normalisation', None)


def main():
    args = parse_args()
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    gpu = not args.no_gpu
    lines = [f'# Response functions, convolution, per-point R; BeAR R = {args.resolution}, GPU: {gpu}; R_inst = '
             f'{args.rinst:g} (stepped: {args.r_low:g} / {args.r_high:g}); {args.points} parameter values; timings: '
             f'median of {args.calls} likelihoods']
    checks = []                                     # (PASS/FAIL, text)

    def check(ok, text):
        checks.append(('PASS' if ok else 'FAIL', text))
        print(('PASS ' if ok else 'FAIL ') + text, flush=True)

    def write():
        text = '\n'.join(lines + ['\n## Checks'] + [f'  {s} {t}' for s, t in checks])
        with open(os.path.join(out, 'summary.txt'), 'w') as f:
            f.write(text + '\n')
        return text

    for case in args.cases:
        occultation = case.endswith('-occ')
        m, values, err, wav, instruments = build(case, 'bear', 'plain', gpu, None, out, args)
        truth = binned(m, values, instruments)
        del m; gc.collect()
        rng = np.random.default_rng(args.seed)
        depth = { ins: truth[ins] + rng.normal(0., err[ins]) for ins in instruments }
        points = [dict(values)] + [ perturb(values, case, rng) for _ in range(args.points - 1) ]

        spectra, lnl, timing, norm = {}, {}, {}, {}
        ## code='bear', stepped and its plateaus: one data object, first extended for the widest profile (conv-low), so
        ## that they share the model grid (the plateaus are then exact). (conv, conv-array and response+conv have the
        ## same margin, R_inst = --rinst, so they share their grid too; plain and response have none: in the convolution
        ## effect, the 1-2 micron grids of the two codes differ, opacity-sampling noise.)
        shared = build(case, 'bear', 'conv-low', gpu, depth, out, args)[0].data
        for config in CONFIGS:
            runs = [('native', 'bear-native', 'chatak', gpu), ('bear', 'bear', 'chatak', gpu)]
            if gpu and config in args.cpu_configs:
                runs.append(('native CPU', 'bear-native', 'chatak', False))
            if config in ('response', 'conv', 'response+conv', 'stepped'):
                runs.append(('native L', 'bear-native', 'bear', gpu))
            for label, code, likelihood, on_gpu in runs:
                key = (config, label)
                t0 = time.perf_counter()
                try:
                    share = code == 'bear' and config in ('stepped', 'conv-low', 'conv-high')
                    m, values, _, _, _ = build(case, code, config, on_gpu, depth, out, args, likelihood,
                                               data=shared if share else None)
                except Exception as error:          # route L with transmission response functions must refuse
                    if label == 'native L' and not occultation and 'response' in config:
                        check(type(error).__name__ == 'BeARNativeError',
                              f'{case} {config}: route L refuses transmission response functions ({type(error).__name__})')
                        continue
                    raise
                if label == 'native L' and not occultation and 'response' in config:
                    check(False, f'{case} {config}: route L accepted transmission response functions')
                if likelihood == 'chatak':
                    spectra[key] = binned(m, values, instruments)
                setup = time.perf_counter() - t0
                if label != 'native CPU':
                    lnl[key] = np.array([ loglike(m, p) for p in points ])
                    timing[key] = time_likelihood(m, values, case, args.calls)
                else:
                    lnl[key] = np.array([ loglike(m, points[0]) ])
                if normalisation(m) is not None:
                    norm[key] = normalisation(m)
                del m; gc.collect()
                print(f'{case} {config} {label}: set-up and first model {setup:.1f} s'
                      + (f', {timing[key]:.2f} ms per likelihood' if key in timing else ''), flush=True)

        ## Summary of the case
        lines.append(f'\n## case {case}')
        lines.append('  binned spectra, rms / max |d| (ppm), all bins | without 8 edge bins:')
        for config in CONFIGS:
            pairs = [('native', 'bear')]
            if (config, 'native CPU') in spectra:
                pairs.insert(0, ('native', 'native CPU'))
            for a, b in pairs:
                if (config, a) in spectra and (config, b) in spectra:
                    parts = []
                    for ins in instruments:
                        d = spectra[(config, a)][ins] - spectra[(config, b)][ins]
                        r, mx = rms_max(d)
                        r8, mx8 = rms_max(d, 8)
                        parts.append(f'{ins} {r:.3f}/{mx:.3f} | {r8:.3f}/{mx8:.3f}')
                    lines.append(f'    {config:14s} {a} - {b}: ' + '; '.join(parts))
        lines.append('  effects (native effect - bear effect), rms / max (ppm); effect size (bear, rms):')
        for name, with_, without in (('response', 'response', 'plain'), ('convolution', 'conv', 'plain'),
                                     ('response under convolution', 'response+conv', 'conv')):
            parts = []
            for ins in instruments:
                en = spectra[(with_, 'native')][ins] - spectra[(without, 'native')][ins]
                eb = spectra[(with_, 'bear')][ins] - spectra[(without, 'bear')][ins]
                r, mx = rms_max(en - eb)
                parts.append(f'{ins} {r:.3f}/{mx:.3f} (size {rms_max(eb)[0]:.2f})')
            lines.append(f'    {name:28s} ' + '; '.join(parts))
            if name.startswith('response'):
                worst = max(rms_max(spectra[(with_, 'native')][i] - spectra[(without, 'native')][i]
                                    - spectra[(with_, 'bear')][i] + spectra[(without, 'bear')][i])[0] for i in instruments)
                check(worst < 0.2, f'{case}: {name} effect, native vs bear, worst rms {worst:.3f} ppm (< 0.2)')
        for label in ('native', 'bear'):
            d = max(np.max(np.abs(spectra[('conv-array', label)][i] - spectra[('conv', label)][i])) for i in instruments)
            check(d < 1e-6, f'{case}: {label} constant per-point R - scalar R: max {d:.2e} ppm (< 1e-6)')
            lines.append(f'  stepped plateaus, {label} (max |stepped - constant| in ppm, without 6 bins at each step):')
            for ins in instruments:
                n = wav[ins].size
                outer = np.r_[0:n // 3 - 6, 2 * n // 3 + 6:n]
                inner = np.arange(n // 3 + 6, 2 * n // 3 - 6)
                s = spectra[('stepped', label)][ins]
                d_out = np.max(np.abs(s[outer] - spectra[('conv-low', label)][ins][outer]))
                d_in = np.max(np.abs(s[inner] - spectra[('conv-high', label)][ins][inner]))
                lines.append(f'    {ins:12s} outer vs R={args.r_low:g}: {d_out:.4f}, inner vs R={args.r_high:g}: {d_in:.4f} '
                             f'(the two differ by up to {np.max(np.abs(spectra[("conv-low", label)][ins] - spectra[("conv-high", label)][ins])):.1f})')
                if label == 'bear':
                    check(max(d_out, d_in) < 1e-4, f'{case}: bear stepped plateaus {ins}: max {max(d_out, d_in):.2e} ppm')
        lines.append('  lnL differences (max |d| over the points):')
        for config in CONFIGS:
            if (config, 'native L') in lnl:
                d = np.max(np.abs(lnl[(config, 'native L')] - lnl[(config, 'native')]))
                lines.append(f'    {config:14s} route L - route M: {d:.3e}')
                check(d < 1e-3, f'{case} {config}: route L - route M max {d:.2e} (< 1e-3)')
            if (config, 'native') in lnl and (config, 'bear') in lnl:
                d = lnl[(config, 'native')] - lnl[(config, 'bear')]
                lines.append(f'    {config:14s} native - bear: max |d| {np.max(np.abs(d)):.3e}, mean {np.mean(d):+.3e}')
            if (config, 'native CPU') in lnl:
                lines.append(f'    {config:14s} native GPU - CPU at the truth: '
                             f'{lnl[(config, "native")][0] - lnl[(config, "native CPU")][0]:+.3e}')
        for config in ('response', 'response+conv'):
            if (config, 'native') in norm and (config, 'native CPU') in norm:
                d = max(np.max(np.abs(norm[(config, 'native')][i] / norm[(config, 'native CPU')][i] - 1.))
                        for i in norm[(config, 'native')])
                lines.append(f'  flat-line normalisation {config}: max |GPU / CPU - 1| {d:.2e}')
                check(d < 1e-4, f'{case} {config}: flat-line normalisation GPU vs CPU {d:.2e} (< 1e-4)')
        lines.append('  time per likelihood (ms): ' + '; '.join(
            f'{config} ' + ', '.join(f'{label} {timing[(config, label)]:.2f}' for label in ('bear', 'native', 'native L')
                                     if (config, label) in timing) for config in CONFIGS))
        del shared; gc.collect()
        write()                                     # saved before the timing runs below (which may end the process)

    ## Convolution timing at other instrument resolving powers (set-up includes building the matrices), after all
    ## cases: on a V100, BeAR's GPU convolution ends the process for some kernel widths (see the module docstring)
    if args.rinst_timing:
        lines.append('\n## Time per likelihood at other instrument resolving powers')
    for case in args.cases:
        m, values, err, wav, instruments = build(case, 'bear', 'plain', gpu, None, out, args)
        truth = binned(m, values, instruments)
        del m; gc.collect()
        rng = np.random.default_rng(args.seed)
        depth = { ins: truth[ins] + rng.normal(0., err[ins]) for ins in instruments }
        for rinst in args.rinst_timing:
            config = f'conv-R{rinst:g}'
            for label, code in (('bear', 'bear'), ('native', 'bear-native')):
                print(f'{case}: timing at R_inst = {rinst:g}, {label}', flush=True)
                t0 = time.perf_counter()
                try:
                    m, values, _, _, _ = build(case, code, config, gpu, depth, out, args)
                    binned(m, values, instruments)
                except Exception as error:          # chatak's guard against BeAR's V100 convolution failure
                    if type(error).__name__ != 'BeARNativeError':
                        raise
                    lines.append(f'  {case}, R_inst = {rinst:g}, {label}: not run, {str(error)[:200]} ...')
                    print(f'{case}: R_inst = {rinst:g}, {label}: BeARNativeError: {error}', flush=True)
                    write()
                    continue
                setup = time.perf_counter() - t0
                lines.append(f'  {case}, R_inst = {rinst:g}, {label}: {time_likelihood(m, values, case, args.calls):.2f} '
                             f'ms (set-up and first model {setup:.1f} s)')
                del m; gc.collect()
                write()
    print(write())


if __name__ == '__main__':
    main()
