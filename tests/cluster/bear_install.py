"""Quick test of the BeAR installation for chatak (code='bear'); about a minute on a GPU node.

Run it interactively on a GPU node after loading the environment (modules, conda, and the BeAR/opacity locations), or
submit submit_bear_install_test.lsf:
    source tests/cluster/bear_env.sh
    python tests/cluster/bear_install.py            # GPU and CPU
    python tests/cluster/bear_install.py --no-gpu   # CPU only

Steps (it stops at the first failure, with a hint):
    1. import BeAR's Python module (BEAR_PATH)
    2. find the opacity folders of H2O, CO2, CO, CH4 and the CIA data (BEAR_MOLECULE_PATH, BEAR_CIA_PATH,
       BEAR_OPACITY_FOLDERS, or BEAR_OPACITY_PATH)
    3. a transmission spectrum (R = 1000, 1-5 micron) on the GPU and on the CPU, and their difference
    4. an occultation spectrum with the stellar grid (BEAR_STELLAR_GRID), if set
"""
import argparse
import os
import sys
import tempfile
import time
import traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))

SPECIES = ['H2O', 'CO2', 'CO', 'CH4']


def step(number, text):
    print(f'\n[{number}] {text}', flush=True)


def fail(message, hint=None):
    if sys.exc_info()[0] is not None:
        traceback.print_exc()
    print(f'    FAILED: {message}')
    if hint:
        print(f'    Hint: {hint}')
    sys.exit(1)


def fixed(value):
    return {'distribution': 'fixed', 'hyperparameters': value}


def spectrum(bear_settings, species, cia, mode, pout):
    from chatak import load
    priors = {'rst': fixed(0.8), 'rprs': fixed(0.12), 'surfgrav': fixed(1000.), 'refP': fixed(0.01)}
    priors.update({'line-log' + sp: fixed(-4.) for sp in species})
    if mode == 'forward-transmission':
        priors['isotemp'] = fixed(1000.)
    else:
        priors.update({'Tint': fixed(200.), 'Teq': fixed(1500.), 'kappaIR': fixed(0.01), 'gamma': fixed(0.4)})
    data = load(priors=priors, mode=mode, pout=pout, code='bear', resolution=1000, bear_settings=bear_settings,
                filling_species={'H2': 0.85, 'He': 0.15}, rayleigh_species=['H2', 'He'], cia=cia,
                wavelength_range=[1., 5.], star_effective_temperature=5800.)
    t0 = time.time()
    w, s = data.generate_forward_models()          # includes reading the opacities
    t1 = time.time()
    data.generate_forward_models()                 # opacities loaded: the time per spectrum
    return w, s, t1 - t0, time.time() - t1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--no-gpu', action='store_true', help='CPU only')
    args = parser.parse_args()
    pout = tempfile.mkdtemp(prefix='bear_install_test_')

    step(1, "Importing BeAR's Python module")
    print(f'    Python {sys.version.split()[0]} ({sys.executable}); BEAR_PATH = {os.environ.get("BEAR_PATH", "not set (~/BeAR is tried)")}')
    from chatak import bear_utils as bu, bear_model as bm
    try:
        bear = bu.import_bear()
    except Exception as error:
        fail(f'{type(error).__name__}: {error}',
             'source tests/cluster/bear_env.sh first (modules, conda environment, BEAR_PATH); BeAR must have been '
             'built (setup_bear.sh) with the same modules and conda environment.')
    print(f'    OK: {bear.__file__}')

    step(2, 'Finding the opacity data')
    from Check_bear import opacity_settings
    opacities, has_cia = opacity_settings()
    if not opacities:
        fail('no opacity location', 'source tests/cluster/bear_env.sh first (it sets BEAR_MOLECULE_PATH, '
             'BEAR_CIA_PATH, and the other locations), or export them yourself.')
    try:
        settings = bm.normalize_settings(dict(opacities, use_gpu=False, stellar_grid=os.environ.get('BEAR_STELLAR_GRID')))
    except Exception as error:
        fail(str(error))
    found = []
    for sp in SPECIES:
        try:
            folder = bm.find_opacity_folder(sp, settings['molecule_path'], settings['opacity_folders'], 'molecule_path')
        except ValueError as error:
            print(f'    {sp:4s}: skipped ({error})')
            continue
        if not os.path.exists(os.path.join(folder, 'filelist.dat')):
            print(f'    {sp:4s}: skipped (no filelist.dat in {folder})')
            continue
        info = bm.read_filelist(os.path.join(folder, 'filelist.dat'))
        print(f'    {sp:4s}: {folder}  (T {info["T"][0]:.0f}-{info["T"][1]:.0f} K)' if info else f'    {sp:4s}: {folder}')
        found.append(sp)
    if not found:
        fail(f'none of {SPECIES} found', 'check BEAR_MOLECULE_PATH (folders named like 1H2-16O_POKAZATEL).')
    cia = []
    for name in ('H2--H2', 'H2--He'):
        try:
            folder = bm.find_cia_folder(name, settings)
        except ValueError as error:
            print(f'    {name}: skipped ({error})')
            continue
        if os.path.exists(os.path.join(folder, 'filelist.dat')):
            cia.append(name)
            print(f'    {name}: {folder}')
        else:
            print(f'    {name}: skipped (no {os.path.join(folder, "filelist.dat")}; BEAR_CIA_PATH must contain the '
                  f'folders H2-H2 and H2-He)')

    step(3, f'Transmission spectrum with {found} and CIA {cia}')
    results = {}
    for device in ( ['cpu'] if args.no_gpu else ['gpu', 'cpu'] ):
        try:
            w, s, t_first, t_next = spectrum(dict(opacities, use_gpu=device == 'gpu'), found, cia,
                                             'forward-transmission', os.path.join(pout, device))
        except Exception as error:
            hint = ('check that the GPU code was built for this GPU (setup_bear.sh prints sm_XX), and that the job has '
                    'a GPU (bsub -gpu ...).') if device == 'gpu' else None
            fail(f'{device.upper()}: {type(error).__name__}: {error}', hint)
        if not np.all(np.isfinite(s)):
            fail(f'{device.upper()}: non-finite spectrum')
        results[device] = s
        print(f'    {device.upper()}: {len(w)} wavelengths, transit depth {s.min():.0f}-{s.max():.0f} ppm; '
              f'first spectrum {t_first:.2f} s (reads the opacities), then {t_next:.3f} s per spectrum')
    if 'gpu' in results:
        diff = np.max(np.abs(results['gpu'] - results['cpu']))
        rel = np.max(np.abs(results['gpu'] - results['cpu']) / results['cpu'])
        print(f'    GPU vs CPU: max |diff| {diff:.3g} ppm (relative {rel:.1e}; the GPU uses single precision)')
        if rel > 1e-3:
            fail('the GPU and CPU spectra differ by more than 0.1%')

    step(4, 'Occultation spectrum with the stellar grid')
    if os.environ.get('BEAR_STELLAR_GRID') is None:
        print('    skipped (BEAR_STELLAR_GRID not set)')
    else:
        try:
            w, s, _, t_next = spectrum(dict(opacities, use_gpu=not args.no_gpu,
                                            stellar_grid=os.environ['BEAR_STELLAR_GRID']),
                                       found, cia, 'forward-occultations', os.path.join(pout, 'occultation'))
        except Exception as error:
            fail(f'{type(error).__name__}: {error}', 'BEAR_STELLAR_GRID must be the folder written by setup_bear.sh '
                 '(with grid_parameters.dat).')
        print(f'    OK: occultation depth {s.min():.0f}-{s.max():.0f} ppm, {t_next:.3f} s per spectrum')

    print(f'\nAll tests passed. (Outputs in {pout})')


if __name__ == '__main__':
    main()
