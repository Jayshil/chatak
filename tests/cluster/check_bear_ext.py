"""chatak's BeAR extension (bear_settings['backend'] = 'extension') against BeAR's Python module ('python'), through
chatak (forward transmission models of chatak.load / chatak.model). No retrievals.

For each case (clear, gray cloud deck, haze, deck + haze, FastChem with a deck) and each device (CPU; GPU unless
--no-gpu), it computes the spectrum with both backends and reports the maximum difference and the time per spectrum.
The backends should agree to rounding (CPU: ~1e-12 ppm; GPU: float32, well below 1 ppm).

Build the extension first (bear_ext/build.sh). Run on a GPU node:
    source tests/cluster/bear_env.sh
    python tests/cluster/check_bear_ext.py
or locally with a CPU-only build: python tests/cluster/check_bear_ext.py --no-gpu
"""
import argparse
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--resolution', type=int, default=2000, help='BeAR resolving power')
    parser.add_argument('--wavelength-range', type=float, nargs=2, default=[1.0, 5.0])
    parser.add_argument('--no-gpu', action='store_true', help='CPU only (e.g., a CPU-only build)')
    parser.add_argument('--repeat', type=int, default=20, help='spectra per timing')
    parser.add_argument('--out', default=os.path.join(HERE, '..', 'Analysis', 'BeARExtCheck'))
    return parser.parse_args()


def cases():
    from Check_bear import fixed
    base = {'rst': fixed(0.8), 'rprs': fixed(0.12), 'surfgrav': fixed(1000.), 'refP': fixed(0.01)}
    free = dict(base, **{'isotemp': fixed(1000.), 'line-logH2O': fixed(-3.), 'line-logCO2': fixed(-5.),
                         'line-logCO': fixed(-4.), 'line-logCH4': fixed(-5.)})
    return {
        'free_clear': dict(priors=free, chemistry='free'),
        'free_deck': dict(priors=dict(free, ctp=fixed(1e-3)), chemistry='free'),
        'free_haze': dict(priors=dict(free, hazefac=fixed(10.)), chemistry='free'),
        'free_deck_haze': dict(priors=dict(free, ctp=fixed(1e-3), hazefac=fixed(10.)), chemistry='free'),
        'free_deck_deep': dict(priors=dict(free, ctp=fixed(1.)), chemistry='free'),
        'fastchem_logZ2_deck': dict(priors=dict(base, isotemp=fixed(1200.), logZ=fixed(2.), CtoO=fixed(0.55),
                                                ctp=fixed(1e-2)), chemistry='fastchem'),
    }


def load_model(name, case, backend, use_gpu, args, cia):
    from chatak import load
    from Check_bear import opacity_settings
    settings = dict(mode='forward-transmission', rayleigh_species=['H2', 'He'], cia=cia,
                    wavelength_range=list(args.wavelength_range), chemistry=case['chemistry'])
    if case['chemistry'] == 'fastchem':
        settings['line_species'] = ['H2O', 'CO2', 'CO', 'CH4']
        settings['chemistry_settings'] = {'input_path': os.environ.get('FASTCHEM_INPUT_PATH')}
    else:
        settings['filling_species'] = {'H2': 0.85, 'He': 0.15}
    settings['bear_settings'] = dict(opacity_settings()[0], use_gpu=use_gpu, backend=backend)
    pout = os.path.join(args.out, f'{name}_{backend}' + ('_gpu' if use_gpu else ''))
    return load(priors=case['priors'], pout=pout, code='bear', resolution=args.resolution, **settings)


def timed_spectrum(data, repeat):
    from chatak import model
    mod = model(data)
    values = {p: v['hyperparameters'] for p, v in data.priors.items()}
    mod.generate_forward_models(dict(values), rebin=False)        # first call: loads the opacities
    t0 = time.perf_counter()
    for _ in range(repeat):
        mod.generate_forward_models(dict(values), rebin=False)
    dt = ( time.perf_counter() - t0 ) / repeat
    if not mod.modelOK:
        raise RuntimeError(mod.invalid_reason)
    return (mod.models['FORWARD'].backend, np.copy(mod.model_spec['FORWARD']['wavelength']),
            np.copy(mod.model_spec['FORWARD']['spectrum']), dt)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    from chatak import bear_utils as bu
    from Check_bear import opacity_settings
    ext, reason = bu.import_bear_ext()
    if ext is None:
        sys.exit(f'ERROR: {reason}')
    cia = ['H2--H2', 'H2--He'] if opacity_settings()[1] else []
    lines = [f'# chatak BeAR extension ({ext.__file__}; CUDA: {ext.cuda}; BeAR {ext.bear_commit[:10]}) vs BeAR\'s Python '
             f'module: R = {args.resolution}, {args.wavelength_range} micron, CIA = {cia}']
    devices = [False] if args.no_gpu else [False, True]
    failed = False
    for name, case in cases().items():
        for use_gpu in devices:
            device = 'GPU' if use_gpu else 'CPU'
            print(f'--- {name} ({device})', flush=True)
            try:
                b_py, w_py, s_py, t_py = timed_spectrum(load_model(name, case, 'python', use_gpu, args, cia), args.repeat)
                b_ext, w_ext, s_ext, t_ext = timed_spectrum(load_model(name, case, 'extension', use_gpu, args, cia),
                                                            args.repeat)
            except Exception as error:
                lines.append(f'{name:<20s} {device}: FAILED ({type(error).__name__}: {error})')
                print(lines[-1], flush=True)
                failed = True
                continue
            assert (b_py, b_ext) == ('python', 'extension'), (b_py, b_ext)
            assert np.array_equal(w_py, w_ext)
            diff = np.max(np.abs(s_ext - s_py))
            ok = diff < ( 1e-6 if not use_gpu else 0.5 )
            failed |= not ok
            lines.append(f'{name:<20s} {device}: max |extension - python| {diff:.3g} ppm (rel '
                         f'{np.max(np.abs(s_ext - s_py) / np.abs(s_py)):.1e}) {"ok" if ok else "DIFFERENT"}; '
                         f'{len(w_py)} points; per spectrum: python {t_py * 1e3:.2f} ms, extension {t_ext * 1e3:.2f} ms '
                         f'(x{t_py / t_ext:.1f}); spectrum {np.min(s_py):.0f}-{np.max(s_py):.0f} ppm')
            print(lines[-1], flush=True)
            np.savetxt(os.path.join(args.out, f'spectra_{name}_{device}.txt'), np.column_stack([w_py, s_py, s_ext]),
                       header='wavelength_micron python_ppm extension_ppm')

    lines.append('ALL OK' if not failed else 'SOME CHECKS FAILED')
    with open(os.path.join(args.out, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n===== Summary\n' + '\n'.join(lines))


if __name__ == '__main__':
    main()
