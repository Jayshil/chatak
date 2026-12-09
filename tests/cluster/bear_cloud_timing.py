"""Time BeAR's standalone transmission model (bear.TransmissionModel, as chatak calls it) with and without a cloud
optical-depth array, on the GPU (or the CPU with --no-gpu). Uses BeAR directly, not chatak.

For each spectral grid it times:
    clear          clouds = []
    deck (1 layer) cloud_optical_depth[30, :] = 100, as in BeAR's python/transmission example
    deck (chatak)  every layer below the cloud top opaque (what chatak passes for a grey deck)
and, for each, the conversion of the arguments alone (pybind11, numpy -> std::vector), measured by giving an invalid
last argument so that BeAR rejects the call after converting the others.

Run on a GPU node:
    source tests/cluster/bear_env.sh
    python tests/cluster/bear_cloud_timing.py
High resolution, clear sky only (a cloud array at R ~ 1e6 would need ~ 1 GB per call), e.g.:
    python tests/cluster/bear_cloud_timing.py --resolutions 100000 300000 1000000 --clear-only --repeat 10
--wmin/--wmax set the wavelength range in micron (default 1-5).
"""
import argparse
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))

LINES = ['H2O', 'CO2', 'CH4', 'CO']
NLEV = 100


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--no-gpu', action='store_true')
    parser.add_argument('--repeat', type=int, default=50)
    parser.add_argument('--resolutions', type=int, nargs='+', default=[2000, 20000])
    parser.add_argument('--clear-only', action='store_true', help='time only the clear spectrum')
    parser.add_argument('--wmin', type=float, default=1.)
    parser.add_argument('--wmax', type=float, default=5.)
    args = parser.parse_args()

    from chatak import bear_utils as bu, bear_model as bm
    from Check_bear import opacity_settings
    bear = bu.import_bear()
    opacities, has_cia = opacity_settings()
    settings = bm.normalize_settings(dict(opacities, use_gpu=not args.no_gpu))
    symbols = list(LINES)
    folders = [bm.find_opacity_folder(sp, settings['molecule_path'], settings['opacity_folders'], 'molecule_path')
               for sp in LINES]
    if has_cia:
        for pair in ('H2--H2', 'H2--He'):
            symbols.append(bu.BEAR_CIA[pair][0])
            folders.append(bm.find_cia_folder(pair, settings))
    symbols += ['H2', 'He']
    folders += ['Rayleigh', 'Rayleigh']

    p = np.logspace(2, -6, NLEV)
    T = np.full(NLEV, 900.)
    species = ['H2', 'He'] + LINES
    x = np.array([0., 0.15, 1e-3, 3e-5, 1e-5, 3e-4])
    x[0] = 1. - x.sum()
    mix = np.ascontiguousarray(np.tile(x, (NLEV, 1)))
    rows = []
    for resolution in args.resolutions:
        config = bear.Config()
        config.use_gpu = not args.no_gpu
        config.forward_model_type = 'transmission'
        config.cross_section_file_path = ''
        config.wavenumber_file_path = ''
        config.spectral_disecretisation = 2
        config.spectral_resolution = resolution
        config.nb_omp_processes = 1
        grid = bear.SpectralGrid(config, args.wmin, args.wmax)
        nw = len(grid.wavelength_list)
        model = bear.TransmissionModel(config, grid, NLEV, symbols, folders)
        cases = [('clear', [])]
        if not args.clear_only:
            one_layer = np.zeros((NLEV - 1, nw))
            one_layer[30, :] = 100.
            below = np.zeros((NLEV - 1, nw))
            below[:40, :] = 100.                 # layers 0-39 (bottom up): below a cloud top at ~1e-1 bar
            cases += [('deck (1 layer)', one_layer), ('deck (chatak)', below)]
        for label, clouds in cases:
            call = lambda last: model.calcSpectrum(1000., 7e9, 0.1, p, T, species, mix, clouds, last, 0.01)
            call(True)
            call(True)
            t0 = time.perf_counter()
            for _ in range(args.repeat):
                s = call(True)
            t_call = ( time.perf_counter() - t0 ) / args.repeat
            t0 = time.perf_counter()
            for _ in range(args.repeat):
                np.asarray(s, dtype=float)
            t_out = ( time.perf_counter() - t0 ) / args.repeat
            t0 = time.perf_counter()
            for _ in range(args.repeat):
                try:
                    call('invalid')
                except TypeError:
                    pass
            t_args = ( time.perf_counter() - t0 ) / args.repeat
            rows.append((resolution, nw, label, t_call, t_args, t_out))
            print(f'R = {resolution:6d} ({nw:6d} points), {label:15s}: {t_call * 1e3:8.2f} ms per call; argument '
                  f'conversion {t_args * 1e3:7.2f} ms; returned list -> numpy {t_out * 1e3:6.2f} ms', flush=True)

    print('\n===== Summary (ms per call)')
    print(f'{"R":>6s} {"points":>7s} {"clouds":15s} {"total":>8s} {"args":>8s} {"BeAR":>8s}')
    for resolution, nw, label, t_call, t_args, t_out in rows:
        print(f'{resolution:6d} {nw:7d} {label:15s} {t_call * 1e3:8.2f} {t_args * 1e3:8.2f} {( t_call - t_args ) * 1e3:8.2f}')


if __name__ == '__main__':
    main()
