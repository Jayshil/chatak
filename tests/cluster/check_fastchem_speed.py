"""Check that pyfastchem is an optimised build (the PyPI wheel was found to be ~10x slower than a -O3 source build).

Usage: python check_fastchem_speed.py [--input FASTCHEM_INPUT_FOLDER]
Exits with status 1 if a 100-layer solve with the full network is slower than --max-ms (default 150 ms).
"""
import argparse
import os
import sys
import time
import numpy as np
import pyfastchem

parser = argparse.ArgumentParser()
parser.add_argument('--input', default=os.environ.get('FASTCHEM_INPUT_PATH', os.path.expanduser('~/FastChem/input')),
                    help="FastChem's input/ folder (default: $FASTCHEM_INPUT_PATH or ~/FastChem/input)")
parser.add_argument('--max-ms', type=float, default=150.)
args = parser.parse_args()

fc = pyfastchem.FastChem(os.path.join(args.input, 'element_abundances', 'asplund_2009.dat'),
                         os.path.join(args.input, 'logK', 'logK.dat'), 0)
inp, out = pyfastchem.FastChemInput(), pyfastchem.FastChemOutput()
inp.pressure = np.logspace(-6, 2, 100)
inp.temperature = np.linspace(800., 2000., 100)

times = []
for _ in range(5):
    t0 = time.perf_counter()
    flag = fc.calcDensities(inp, out)
    times.append(time.perf_counter() - t0)
best = 1e3 * min(times)

print(f'pyfastchem: {pyfastchem.__file__}')
print(f'OMP_NUM_THREADS={os.environ.get("OMP_NUM_THREADS", "unset")}; FastChem flag: {pyfastchem.FASTCHEM_MSG[flag]}')
print(f'Full network ({fc.getGasSpeciesNumber()} species), 100 layers: {best:.1f} ms per call')
print('(reference: ~36 ms for a -O3 build and ~360 ms for the PyPI wheel, single thread, Apple M-series laptop)')
if best > args.max_ms:
    print(f'WARNING: slower than {args.max_ms:.0f} ms; pyfastchem is probably the unoptimised PyPI wheel. '
          'Rebuild it from source with setup_fastchem.sh.')
    sys.exit(1)
