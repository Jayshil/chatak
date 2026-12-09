"""Forward-model checks of code='bear' (no retrievals; meant for a GPU node of the cluster, see
cluster/submit_bear_checks.lsf, but it also runs on a CPU-only build with --no-gpu).

For a set of models (free chemistry with clouds and haze, FastChem at 1x, 100x and 1000x solar, an occultation, and
stellar contamination), it computes:
    - the BeAR spectrum on the GPU (use_gpu = True) and on the CPU, their maximum difference, and the time per spectrum;
    - the petitRADTRANS spectrum of the same atmosphere (if petitRADTRANS and its opacities are installed; c-k, so only
      a comparison at R ~ 100 is meaningful: line lists and opacity treatment differ);
    - the mean molecular weight given to BeAR (with the carrier species) vs the full-network value of FastChem.
The results are written to Analysis/BeARChecks/summary.txt, and the spectra to spectra_<case>.txt.

Environment: BEAR_PATH (BeAR folder), BEAR_OPACITY_PATH (or BEAR_MOLECULE_PATH, BEAR_ATOM_PATH, BEAR_CIA_PATH),
BEAR_STELLAR_GRID, FASTCHEM_INPUT_PATH.
"""
import argparse
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--resolution', type=int, default=3000, help='BeAR resolving power')
    parser.add_argument('--wavelength-range', type=float, nargs=2, default=[0.6, 5.2])
    parser.add_argument('--no-gpu', action='store_true', help='CPU only (e.g., a CPU-only build)')
    parser.add_argument('--no-petit', action='store_true', help='skip the petitRADTRANS comparison')
    parser.add_argument('--repeat', type=int, default=5, help='spectra per timing')
    parser.add_argument('--out', default=os.path.join(HERE, 'Analysis', 'BeARChecks'))
    return parser.parse_args()


def opacity_settings():
    ## BeAR opacity locations from the environment: BEAR_OPACITY_PATH (all data), or BEAR_MOLECULE_PATH, BEAR_ATOM_PATH,
    ## and BEAR_CIA_PATH (each defaults to BEAR_OPACITY_PATH), and BEAR_OPACITY_FOLDERS to choose folders (comma-separated
    ## species=folder, e.g. CH4=12C-1H4_HITEMP2020). Returns (bear_settings entries, whether CIA data exist).
    keys = {'opacity_path': 'BEAR_OPACITY_PATH', 'molecule_path': 'BEAR_MOLECULE_PATH', 'atom_path': 'BEAR_ATOM_PATH',
            'cia_path': 'BEAR_CIA_PATH'}
    settings = { key: os.environ[name] for key, name in keys.items() if os.environ.get(name) }
    folders = [item.split('=', 1) for item in os.environ.get('BEAR_OPACITY_FOLDERS', '').split(',') if '=' in item]
    if folders:
        settings['opacity_folders'] = { species.strip(): folder.strip() for species, folder in folders }
    cia_path = settings.get('cia_path', os.path.join(settings['opacity_path'], 'CIA') if 'opacity_path' in settings else None)
    return settings, cia_path is not None and os.path.isdir(os.path.join(cia_path, 'H2-H2'))


def fixed(value):
    return {'distribution': 'fixed', 'hyperparameters': value}


def cases(stellar_grid):
    base = {'rst': fixed(0.8), 'rprs': fixed(0.12), 'surfgrav': fixed(1000.), 'refP': fixed(0.01)}
    free = dict(base, **{'isotemp': fixed(1000.), 'line-logH2O': fixed(-3.), 'line-logCO2': fixed(-5.),
                         'line-logCO': fixed(-4.), 'line-logCH4': fixed(-5.)})
    out = {
        'free_clear': dict(priors=free, chemistry='free'),
        'free_cloud_haze': dict(priors=dict(free, ctp=fixed(1e-3), hazefac=fixed(10.)), chemistry='free'),
    }
    for logz in (0., 2., 3.):
        out[f'fastchem_logZ{logz:g}'] = dict(priors=dict(base, isotemp=fixed(1200.), logZ=fixed(logz), CtoO=fixed(0.55)),
                                             chemistry='fastchem')
    if stellar_grid is not None:
        out['occultation_guillot'] = dict(
            priors=dict(base, **{'Tint': fixed(200.), 'Teq': fixed(1500.), 'kappaIR': fixed(0.01), 'gamma': fixed(0.4),
                                 'line-logH2O': fixed(-3.), 'line-logCO2': fixed(-5.), 'line-logCO': fixed(-4.),
                                 'line-logCH4': fixed(-6.)}),
            chemistry='free', mode='forward-occultations')
        out['free_spots'] = dict(priors=dict(free, fspot=fixed(0.05), Tspot=fixed(4500.)), chemistry='free')
    return out


def load_model(name, case, code, args, use_gpu, cia):
    from chatak import load
    settings = dict(mode=case.get('mode', 'forward-transmission'), rayleigh_species=['H2', 'He'], cia=cia,
                    wavelength_range=list(args.wavelength_range), star_effective_temperature=5800.,
                    chemistry=case['chemistry'])
    if case['chemistry'] == 'fastchem':
        settings['line_species'] = ['H2O', 'CO2', 'CO', 'CH4']
        settings['chemistry_settings'] = {'input_path': os.environ.get('FASTCHEM_INPUT_PATH')}
    else:
        settings['filling_species'] = {'H2': 0.85, 'He': 0.15}
    pout = os.path.join(args.out, f'{name}_{code}' + ('_gpu' if use_gpu else ''))
    if code == 'bear':
        settings['bear_settings'] = dict(opacity_settings()[0], use_gpu=use_gpu,
                                         stellar_grid=os.environ.get('BEAR_STELLAR_GRID'))
        return load(priors=case['priors'], pout=pout, code='bear', resolution=args.resolution, **settings)
    return load(priors=case['priors'], pout=pout, code='petit', petit_vmr=True, resolution='c-k', **settings)


def timed_spectrum(data, repeat):
    from chatak import model
    mod = model(data)
    values = {p: v['hyperparameters'] for p, v in data.priors.items()}
    mod.generate_forward_models(dict(values), rebin=False)        # first call: loads the opacities
    t0 = time.time()
    for _ in range(repeat):
        mod.generate_forward_models(dict(values), rebin=False)
    dt = ( time.time() - t0 ) / repeat
    if not mod.modelOK:
        raise RuntimeError(mod.invalid_reason)
    return mod, np.copy(mod.model_spec['FORWARD']['wavelength']), np.copy(mod.model_spec['FORWARD']['spectrum']), dt


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    from chatak import bear_utils as bu
    stellar_grid = os.environ.get('BEAR_STELLAR_GRID')
    cia = ['H2--H2', 'H2--He'] if opacity_settings()[1] else []
    lines = [f'# BeAR checks: R = {args.resolution}, {args.wavelength_range} micron, CIA = {cia}']
    edges = np.exp(np.arange(np.log(args.wavelength_range[0] * 1.02), np.log(args.wavelength_range[1] * 0.98), 1. / 100.))

    for name, case in cases(stellar_grid).items():
        print(f'--- {name}', flush=True)
        row = [f'{name:<22s}']
        cpu_data = load_model(name, case, 'bear', args, use_gpu=False, cia=cia)
        mod, w, cpu, t_cpu = timed_spectrum(cpu_data, args.repeat)
        row.append(f'CPU {t_cpu:.3f} s')
        columns, header = [w, cpu], 'wavelength_micron bear_cpu_ppm'

        if not args.no_gpu:
            gpu_data = load_model(name, case, 'bear', args, use_gpu=True, cia=cia)
            _, w_gpu, gpu, t_gpu = timed_spectrum(gpu_data, args.repeat)
            assert np.allclose(w, w_gpu)
            row.append(f'GPU {t_gpu:.4f} s; GPU-CPU max |diff| {np.max(np.abs(gpu - cpu)):.3g} ppm '
                       f'(rel {np.max(np.abs(gpu - cpu) / np.abs(cpu)):.2e})')
            columns.append(gpu); header += ' bear_gpu_ppm'

        if case['chemistry'] == 'fastchem':
            atm = mod.models['FORWARD'].atmosphere()
            species, mixing = mod.models['FORWARD']._bear_mixing_ratios(atm['vmr'], atm['mmw'])
            mu_bear = mixing @ np.array([bu.species_molar_mass(sp) for sp in species])
            row.append(f'carrier {mod.models["FORWARD"].carrier}: max |mu_BeAR/mu_FastChem - 1| '
                       f'{np.max(np.abs(mu_bear[::-1] / atm["mmw"] - 1)):.1e}')

        if not args.no_petit:
            try:
                prt_data = load_model(name, case, 'petit', args, use_gpu=False, cia=cia)
                _, w_prt, prt, t_prt = timed_spectrum(prt_data, args.repeat)
                b, p = bu.bin_average(w, cpu, edges), bu.bin_average(w_prt, prt, edges)
                row.append(f'pRT {t_prt:.3f} s; BeAR-pRT at R=100: median |diff| {np.median(np.abs(b - p)):.1f} ppm, '
                           f'max {np.max(np.abs(b - p)):.1f} ppm, features {np.ptp(b):.0f} vs {np.ptp(p):.0f} ppm')
                columns.append(np.interp(w, w_prt, prt)); header += ' petit_interpolated_ppm'
            except Exception as error:
                row.append(f'pRT: not compared ({type(error).__name__}: {str(error)[:80]})')

        np.savetxt(os.path.join(args.out, f'spectra_{name}.txt'), np.column_stack(columns), header=header)
        lines.append(' | '.join(row))
        print(lines[-1], flush=True)

    with open(os.path.join(args.out, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
