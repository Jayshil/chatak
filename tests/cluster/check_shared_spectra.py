"""Shared model spectra (chatak.load's share_spectra) with code='bear' on the GPU: time per likelihood with and without
sharing, and the difference of the binned spectra. Short job, no retrieval (see submit_shared_spectra_check.lsf).

The four NIRCam instruments of tests/Retrieval_bear_injection.py (two short-wavelength setups at 1.0-2.0 micron, F322W2
at 2.4-4.1 micron and F444W at 3.8-5.0 micron) share one BeAR spectrum when share_spectra is True: one radiative
transfer call per likelihood instead of four, on a grid without points in the 2.0-2.4 micron gap.

The shared spectrum is sampled at other wavelengths than the per-instrument spectra where an instrument's range is joined
with another one (BeAR's grid starts at the long-wavelength edge of each range), so the binned spectra differ by the
opacity-sampling noise of the model resolution. Both are also compared with a model at --reference-resolution (one
spectrum per instrument), which shows that the shared spectrum is as accurate, and how large that noise is.

Results: tests/Analysis/SharedSpectraCheck/summary.txt.
"""
import argparse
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
                        help='resolving power of the reference model (0: no reference)')
    parser.add_argument('--calls', type=int, default=300, help='likelihood evaluations per timing')
    parser.add_argument('--no-gpu', action='store_true', help='CPU (only to test this script on a CPU-only build)')
    parser.add_argument('--out', default=os.path.join(HERE, '..', 'Analysis', 'SharedSpectraCheck'))
    return parser.parse_args()


def build(case, resolution, share, gpu, out):
    import Retrieval_bear_injection as R
    from chatak import load, model
    settings_args = argparse.Namespace(case=case, gpu=gpu, backend='auto', resolution=resolution)
    wav, err, wav_band, res_func = R.load_observations()
    priors, _, _ = R.build_priors(case, fixed=True)
    data = load(wavelength=wav, depth={ins: np.zeros_like(wav[ins]) for ins in R.INSTRUMENTS}, depth_err=err,
                wav_band=wav_band, res_func=res_func, priors=priors,
                pout=os.path.join(out, f'run_{case}_R{resolution}_share{int(share)}'), share_spectra=share,
                **R.model_settings(settings_args, 'bear'))
    m = model(data)
    values = { name: prior['hyperparameters'] for name, prior in priors.items() }
    return data, m, values, R.INSTRUMENTS


def binned(m, values, instruments):
    m.generate(dict(values), True)
    if not m.modelOK:
        raise RuntimeError(f'Invalid model: {m.invalid_reason}')
    return { ins: np.copy(m.model_spec[ins]['spectrum']) for ins in instruments }


def time_likelihood(m, values, calls):
    rng = np.random.default_rng(1)
    for _ in range(3):
        m.generate(dict(values), True)
    times = []
    for _ in range(calls):
        p = dict(values)
        p['isotemp'] = values['isotemp'] * ( 1. + 0.05 * rng.standard_normal() )
        t0 = time.perf_counter()
        m.generate(p, True)
        m.get_loglikelihood(p)
        times.append(time.perf_counter() - t0)
    return 1e3 * np.median(times)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    gpu = not args.no_gpu
    lines = [f'# code=bear, GPU: {gpu}, likelihood of the 4 NIRCam instruments, median of {args.calls} evaluations']
    for case in args.cases:
        reference = None
        if args.reference_resolution:
            _, m, values, instruments = build(case, args.reference_resolution, False, gpu, args.out)
            reference = binned(m, values, instruments)
        for resolution in args.resolutions:
            spectra, timing = {}, {}
            for share in (False, True):
                data, m, values, instruments = build(case, resolution, share, gpu, args.out)
                spectra[share] = binned(m, values, instruments)
                timing[share] = time_likelihood(m, values, args.calls)
                groups = list(data.spectrum_members.values())
                print(f'{case} R={resolution} share={share}: {timing[share]:.2f} ms per likelihood; groups {groups}',
                      flush=True)
            lines.append(f'\n## case {case}, R = {resolution}: {timing[False]:.2f} ms per likelihood without sharing, '
                         f'{timing[True]:.2f} ms with sharing (x{timing[False] / timing[True]:.2f})')
            for ins in instruments:
                d = spectra[True][ins] - spectra[False][ins]
                line = (f'  {ins:12s} shared - per instrument: max |d| {np.max(np.abs(d)):7.2f} ppm, rms '
                        f'{np.sqrt(np.mean(d**2)):6.2f} ppm')
                if reference is not None:
                    e0, e1 = spectra[False][ins] - reference[ins], spectra[True][ins] - reference[ins]
                    line += (f' | rms error vs R={args.reference_resolution}: per instrument '
                             f'{np.sqrt(np.mean(e0**2)):6.2f} ppm, shared {np.sqrt(np.mean(e1**2)):6.2f} ppm')
                lines.append(line)
    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(args.out, 'summary.txt'), 'w') as f:
        f.write(text + '\n')


if __name__ == '__main__':
    main()
