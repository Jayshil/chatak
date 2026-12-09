"""Find which ingredient makes BeAR's occultation model fail on the GPU (step 4 of bear_install.py:
"ValueError: cannot create std::vector larger than max_size()").

It calls bear.OccultationModel directly (as chatak does) for a series of cases, each in its own process, so that a crash
in one case does not stop the others. Run it on a GPU node after loading the environment:
    source tests/cluster/bear_env.sh
    python tests/cluster/bear_occultation_debug.py              # all cases
    python tests/cluster/bear_occultation_debug.py --case NAME  # one case, with the full output
and send the summary table (and the output of the first failing case).
"""
import argparse
import os
import subprocess
import sys
import time
import traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))

LINES = ['H2O', 'CO2', 'CO', 'CH4']
NLEV = 100

## name: (description, settings). Settings: gpu, model ('occultation' or 'transmission'), lines, cia, rayleigh,
## profile ('iso' or 'gradient'), cloud ('none' = [], 'zero' = zero array, 'deck' = opaque layers), star ('grid' = the
## stellar grid binned on the model grid, as chatak does; 'bb' = a blackbody on its own grid, as BeAR's example)
BASE = dict(gpu=True, model='occultation', lines=LINES, cia=False, rayleigh=False, profile='iso', cloud='none',
            star='grid')
CASES = {
    'occ_cpu_full':        ('CPU, as chatak (lines, CIA, Rayleigh, T gradient)',
                            dict(gpu=False, cia=True, rayleigh=True, profile='gradient')),
    'trans_gpu_full':      ('GPU transmission, lines, CIA, Rayleigh, T gradient', dict(model='transmission', cia=True,
                                                                                         rayleigh=True, profile='gradient')),
    'occ_gpu_lines':       ('GPU, lines only, isothermal, clouds []', dict()),
    'occ_gpu_zero_cloud':  ('GPU, lines only, isothermal, zero cloud array', dict(cloud='zero')),
    'occ_gpu_deck':        ('GPU, lines only, isothermal, cloud deck', dict(cloud='deck')),
    'occ_gpu_bb_star':     ('GPU, lines only, isothermal, blackbody star (BeAR example)', dict(star='bb')),
    'occ_gpu_h2o':         ('GPU, H2O only, isothermal', dict(lines=['H2O'])),
    'occ_gpu_no_lines':    ('GPU, CIA only, isothermal', dict(lines=[], cia=True)),
    'occ_gpu_cia':         ('GPU, lines + CIA, isothermal', dict(cia=True)),
    'occ_gpu_rayleigh':    ('GPU, lines + Rayleigh, isothermal', dict(rayleigh=True)),
    'occ_gpu_gradient':    ('GPU, lines only, T gradient', dict(profile='gradient')),
    'occ_gpu_full':        ('GPU, as chatak (lines, CIA, Rayleigh, T gradient)',
                            dict(cia=True, rayleigh=True, profile='gradient')),
}


def log(text):
    print(text, flush=True)


def run_case(name):
    description, changes = CASES[name]
    case = dict(BASE, **changes)
    log(f'case {name}: {description}')
    log(f'    settings: {case}')

    from chatak import bear_utils as bu, bear_model as bm
    from Check_bear import opacity_settings
    bear = bu.import_bear()
    log(f'    BeAR module: {bear.__file__}')
    opacities, _ = opacity_settings()
    settings = bm.normalize_settings(dict(opacities, use_gpu=case['gpu']))

    symbols, folders = [], []
    for sp in case['lines']:
        symbols.append(sp)
        folders.append(bm.find_opacity_folder(sp, settings['molecule_path'], settings['opacity_folders'],
                                              'molecule_path'))
    if case['cia']:
        for pair in ('H2--H2', 'H2--He'):
            try:
                folder = bm.find_cia_folder(pair, settings)
            except ValueError:
                folder = None
            if folder is None or not os.path.exists(os.path.join(folder, 'filelist.dat')):
                log(f'    no {pair} CIA data: skipped')
                continue
            symbols.append(bu.BEAR_CIA[pair][0])
            folders.append(folder)
    if case['rayleigh']:
        for sp in ('H2', 'He'):
            symbols.append(sp)
            folders.append('Rayleigh')
    for s, f in zip(symbols, folders):
        log(f'    opacity {s}: {f}')

    config = bear.Config()
    config.use_gpu = case['gpu']
    config.forward_model_type = 'transmission' if case['model'] == 'transmission' else 'secondary_eclipse'
    config.cross_section_file_path = ''
    config.wavenumber_file_path = ''
    config.spectral_disecretisation = 2
    config.spectral_resolution = 1000
    config.nb_omp_processes = 1
    grid = bear.SpectralGrid(config, 1., 5.)
    wavelengths = np.flip(np.array(grid.wavelength_list, dtype=float))
    log(f'    spectral grid: {wavelengths.size} points, {wavelengths[0]:.4f}-{wavelengths[-1]:.4f} micron')

    pressures = np.logspace(2, -6, NLEV)                 # bottom to top (bar)
    if case['profile'] == 'iso':
        temperatures = np.full(NLEV, 1000.)
    else:
        temperatures = np.linspace(2200., 900., NLEV)
    species = ['H2', 'He'] + LINES
    x = np.array([0., 0.15] + [1e-4] * len(LINES))
    x[0] = 1. - x.sum()
    mixing = np.ascontiguousarray(np.tile(x, (NLEV, 1)))

    if case['cloud'] == 'none':
        clouds = []
    else:
        clouds = np.zeros((NLEV - 1, wavelengths.size))
        if case['cloud'] == 'deck':
            clouds[:30] = 100.
    gravity, radius_ratio = 1000., 0.12

    t0 = time.time()
    if case['model'] == 'transmission':
        log('    constructing bear.TransmissionModel ...')
        model = bear.TransmissionModel(config, grid, NLEV, symbols, folders)
        call = lambda: model.calcSpectrum(gravity, 7e9, radius_ratio, pressures, temperatures, species, mixing, clouds,
                                          True, 0.01)
    else:
        if case['star'] == 'grid':
            stellar_grid = os.environ.get('BEAR_STELLAR_GRID')
            if not stellar_grid:
                raise RuntimeError('BEAR_STELLAR_GRID is not set (source tests/cluster/bear_env.sh)')
            spectra = bu.StellarSpectra(stellar_grid)
            star_wavelengths = wavelengths
            star_flux = spectra.binned(5800., bu.bin_edges(wavelengths))
        else:
            star_wavelengths = np.linspace(0.5, 10., 1000)
            star_flux = np.pi * bu.planck_lambda(star_wavelengths, 5800.)
        log(f'    star: {star_wavelengths.size} points, flux {np.min(star_flux):.3e}-{np.max(star_flux):.3e}, '
            f'finite: {bool(np.all(np.isfinite(star_flux)))}')
        log('    constructing bear.OccultationModel ...')
        model = bear.OccultationModel(config, grid, NLEV, list(star_wavelengths), list(star_flux), symbols, folders)
        call = lambda: model.calcSpectrum(gravity, radius_ratio, pressures, temperatures, species, mixing, clouds)
    log(f'    constructed ({time.time() - t0:.2f} s)')
    for i in (1, 2):
        t0 = time.time()
        log(f'    spectrum {i} ...')
        s = np.asarray(call(), dtype=float)
        log(f'    spectrum {i}: {s.size} points, {np.nanmin(s):.4g}-{np.nanmax(s):.4g}, '
            f'finite: {bool(np.all(np.isfinite(s)))} ({time.time() - t0:.3f} s)')
    log('    OK')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--case', choices=list(CASES), help='run one case in this process')
    parser.add_argument('--timeout', type=float, default=600., help='seconds per case')
    args = parser.parse_args()

    if args.case:
        try:
            run_case(args.case)
        except Exception:
            traceback.print_exc()
            sys.stdout.flush()
            sys.exit(1)
        return

    results = []
    for name, (description, _) in CASES.items():
        log(f'\n===== {name}: {description}')
        try:
            out = subprocess.run([sys.executable, os.path.abspath(__file__), '--case', name], capture_output=True,
                                 text=True, timeout=args.timeout)
            text = out.stdout + out.stderr
            status = 'OK' if out.returncode == 0 else f'FAILED (exit code {out.returncode})'
        except subprocess.TimeoutExpired as error:
            text = (error.stdout or b'').decode() if isinstance(error.stdout, bytes) else (error.stdout or '')
            status = 'TIMEOUT'
        ## keep BeAR's opacity-reading messages out, but show everything else
        lines = [line for line in text.splitlines() if not line.startswith(('Reading', 'reading'))]
        print('\n'.join(lines[-40:]), flush=True)
        where = ''
        if status != 'OK':
            step = next((line.strip() for line in reversed(lines)
                         if line.strip().startswith(('constructing', 'constructed', 'spectrum'))), 'before the model')
            error = next((line.strip() for line in reversed(lines) if line.strip()), '')
            where = f'after "{step}": {error}'
        results.append((name, status, where))

    print('\n===== Summary')
    for name, status, where in results:
        print(f'{name:20s} {status:25s} {where}')


if __name__ == '__main__':
    main()
