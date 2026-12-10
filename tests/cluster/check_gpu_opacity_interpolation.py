"""Does BeAR's GPU opacity interpolation differ from its CPU interpolation between temperature nodes? Short job, no
retrieval (see submit_gpu_opacity_interpolation_check.lsf).

Background (tests/cluster/check_bear_native.py, 2026-12-10): at the injected values (isotemp = 900 K, a node of the
opacity temperature grid) code='bear-native' gives the same spectra on the GPU and the CPU (<= 0.04 ppm), but at
perturbed values the log-likelihoods differ by up to ~100. In BeAR's source, the CPU (OpacitySpecies::
calcAbsorptionCrossSections) interpolates the tables of each of the two bracketing temperatures in pressure with that
temperature's own pressure nodes, while the GPU (prepareCrossSectionMetadata) uses one pressure factor, computed from
the lower temperature's nodes, for both. The two agree only if all temperatures of a species have the same pressure
nodes; the CO (Li2015) tables do not (a different pressure set at each temperature).

This script:
  1. lists the opacity folders (BEAR_MOLECULE_PATH, BEAR_OPACITY_PATH) whose temperatures have different pressure
     nodes;
  2. compares GPU and CPU binned spectra (code='bear-native', free case of Retrieval_bear_injection.py, bear-native
     setup) at temperatures on and between the nodes, with CO at its injected abundance and with CO removed
     (line-logCO = -12). If the explanation is right, the spectra differ only between the nodes and only with CO.

Results: tests/Analysis/GPUOpacityInterpolationCheck/summary.txt.
"""
import argparse
import collections
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', '..'))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--temperatures', type=float, nargs='+', default=[900., 925., 950., 975., 1000., 1050.])
    parser.add_argument('--resolution', type=int, default=2000)
    parser.add_argument('--no-gpu', action='store_true', help='CPU only (to test this script on a CPU-only build)')
    parser.add_argument('--out', default=os.path.join(HERE, '..', 'Analysis', 'GPUOpacityInterpolationCheck'))
    return parser.parse_args()


def pressure_grids(folder):
    ## {temperature: set of pressures} of an opacity folder (filelist.dat: first line the mass, then p, T, file).
    with open(os.path.join(folder, 'filelist.dat')) as f:
        lines = f.read().split('\n')[1:]
    grids = collections.defaultdict(set)
    for line in lines:
        parts = line.split()
        if len(parts) >= 3:
            grids[float(parts[1])].add(float('%.5e' % float(parts[0])))
    return grids


def irregular_folders():
    lines = []
    roots = { os.environ[k] for k in ('BEAR_MOLECULE_PATH', 'BEAR_OPACITY_PATH') if os.environ.get(k) }
    for root in sorted(roots):
        for name in sorted(os.listdir(root)):
            folder = os.path.join(root, name)
            if not os.path.isfile(os.path.join(folder, 'filelist.dat')):
                continue
            grids = pressure_grids(folder)
            if len({ frozenset(v) for v in grids.values() }) > 1:
                full = set().union(*grids.values())
                holes = sum(len(full - v) for v in grids.values())
                lines.append(f'  {folder}: {len(grids)} temperatures, {min(len(v) for v in grids.values())}-'
                             f'{max(len(v) for v in grids.values())} pressures per temperature (of {len(full)}), '
                             f'{holes} missing (p, T) points')
    return lines or ['  none']


def main():
    args = parse_args()
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    import check_bear_native as C

    lines = ['# 1. Opacity folders whose temperatures have different pressure nodes'] + irregular_folders()
    print('\n'.join(lines), flush=True)

    models = {}
    for label, gpu in (('GPU', not args.no_gpu), ('CPU', False)):
        models[label] = C.build('free', 'bear-native', args.resolution, gpu, None, out)
    values, instruments = models['CPU'][1], models['CPU'][3]
    lines.append(f'\n# 2. code=bear-native, free case, R = {args.resolution}: GPU - CPU binned spectra (ppm)')
    for co in ('with CO', 'without CO'):
        for temperature in args.temperatures:
            p = dict(values, isotemp=temperature)
            if co == 'without CO':
                p['line-logCO'] = -12.
            spectra = { label: C.binned(m[0], p, instruments) for label, m in models.items() }
            diffs = ', '.join(f'{ins} max {np.max(np.abs(d)):7.3f} rms {np.sqrt(np.mean(d**2)):6.3f}'
                              for ins in instruments for d in [spectra['GPU'][ins] - spectra['CPU'][ins]])
            lines.append(f'  {co:10s} T = {temperature:6.1f} K: {diffs}')
            print(lines[-1], flush=True)
    with open(os.path.join(out, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
