"""Checks of FastChem condensation in chatak ('equilibrium' and 'rainout'; forward models only, about 10 s).

FastChem's rainout processes the points in array order and removes the condensed elements from all later points, so
the layers must go from the bottom of the atmosphere (highest pressure) to the top; chatak passes them in this order
whatever the order of the model pressures. The results are compared with direct pyfastchem calls made bottom-up.
Every check prints [ok] or [FAIL]; the script exits with status 1 if any check fails.

    python Check_condensation.py

Needs FastChem's input/ folder (FASTCHEM_INPUT_PATH, default ~/FastChem/input) and pRT's correlated-k opacities of
H2O, CO, CO2, CH4, and SiO. The outputs are written to Analysis/Check_condensation/.
"""
import os
import sys
import shutil
import warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'Analysis', 'Check_condensation')
LOGZ, CTOO = 1.0, 0.55
SPECIES = ['H2O', 'CO', 'CH4', 'SiO', 'TiO']
FAILURES = []


def check(label, condition, detail=''):
    print(f'  [{"ok" if condition else "FAIL"}] {label}' + ( f': {detail}' if detail else '' ))
    if not condition:
        FAILURES.append(label)


def reference(temperatures, pressures, condensation, input_path):
    ## Independent pyfastchem calculation, with the points passed from the bottom (highest pressure) up.
    import pyfastchem
    fc = pyfastchem.FastChem(os.path.join(input_path, 'element_abundances/asplund_2009.dat'),
                             os.path.join(input_path, 'logK/logK.dat'),
                             os.path.join(input_path, 'logK/logK_condensates.dat'), 0)
    abundances = np.array(fc.getElementAbundances())
    for i in range(fc.getElementNumber()):
        if fc.getElementSymbol(i) not in ('H', 'He', 'e-'):
            abundances[i] *= 10**LOGZ
    abundances[fc.getElementIndex('O')] = abundances[fc.getElementIndex('C')] / CTOO
    fc.setElementAbundances(abundances)
    order = np.argsort(-pressures)
    inp, out = pyfastchem.FastChemInput(), pyfastchem.FastChemOutput()
    inp.temperature, inp.pressure = temperatures[order], pressures[order]
    if condensation == 'rainout':
        inp.rainout_condensation = True
    elif condensation == 'equilibrium':
        inp.equilibrium_condensation = True
    fc.calcDensities(inp, out)
    densities = np.asarray(out.number_densities)
    vmr = densities / densities.sum(axis=1)[:, None]
    result = { sp: np.empty_like(pressures) for sp in SPECIES }
    for sp in SPECIES:
        result[sp][order] = vmr[:, fc.getGasSpeciesIndex(fc.convertToHillNotation(sp))]
    return result


def solver_vmr(condensation, temperatures, pressures):
    from chatak import chemistry as chem
    backend = chem.FastChemChemistry(chem.normalize_settings('fastchem', {'condensation': condensation}))
    backend.add_species(SPECIES)
    vmr, _, _ = backend.solver.solve(temperatures, pressures, LOGZ, CTOO)
    return { sp: vmr[:, i] for i, sp in enumerate(SPECIES) }


def max_dex(a, b):
    return max(np.max(np.abs(np.log10(np.maximum(a[sp], 1e-300) / np.maximum(b[sp], 1e-300)))) for sp in SPECIES)


def check_solver(input_path):
    print('== FastChem solver: layer order')
    pressures = np.logspace(-8, 2, 100)                                       # pRT order: top (low pressure) first
    profiles = {'hot deep / cool top': np.interp(np.log10(pressures), [-8, 2], [800., 2200.]),
                'isothermal 1375 K': np.full(100, 1375.)}
    rng = np.random.default_rng(1)
    shuffle = rng.permutation(100)
    for name, temperatures in profiles.items():
        ref = reference(temperatures, pressures, 'rainout', input_path)
        new = solver_vmr('rainout', temperatures, pressures)
        check(f'rainout, {name}: chatak (pRT order) = bottom-up FastChem', max_dex(new, ref) < 1e-8,
              f'max |dlog VMR| = {max_dex(new, ref):.1e}; SiO at 1 mbar: {new["SiO"][np.argmin(abs(np.log10(pressures) + 3))]:.2e}')
        flipped = { sp: x[::-1] for sp, x in solver_vmr('rainout', temperatures[::-1], pressures[::-1]).items() }
        shuffled = solver_vmr('rainout', temperatures[shuffle], pressures[shuffle])
        unshuffled = { sp: np.empty_like(x) for sp, x in shuffled.items() }
        for sp in SPECIES:
            unshuffled[sp][shuffle] = shuffled[sp]
        check(f'rainout, {name}: same result for any input order',
              max_dex(flipped, new) < 1e-8 and max_dex(unshuffled, new) < 1e-8,
              f'reversed {max_dex(flipped, new):.1e}, shuffled {max_dex(unshuffled, new):.1e} dex')
        eq = solver_vmr('equilibrium', temperatures, pressures)
        eq_flipped = { sp: x[::-1] for sp, x in solver_vmr('equilibrium', temperatures[::-1], pressures[::-1]).items() }
        check(f'equilibrium condensation, {name}: independent of the order and = FastChem',
              max_dex(eq, eq_flipped) < 1e-6 and max_dex(eq, reference(temperatures, pressures, 'equilibrium', input_path)) < 1e-6)

    ## Rainout depletes the gas above the condensation layers: SiO above a deep, cold-enough layer is far below
    ## equilibrium condensation (where it re-evaporates in warmer layers higher up).
    temperatures = np.interp(np.log10(pressures), [-8, -2, 2], [1600., 1300., 1500.])    # cold layer at ~10 mbar
    rain, eq = solver_vmr('rainout', temperatures, pressures), solver_vmr('equilibrium', temperatures, pressures)
    i = np.argmin(abs(np.log10(pressures) + 6))
    check('rainout removes SiO above a cold layer (equilibrium condensation does not)', rain['SiO'][i] < 1e-3 * eq['SiO'][i],
          f'SiO at 1 microbar: rainout {rain["SiO"][i]:.1e}, equilibrium {eq["SiO"][i]:.1e}')


def check_settings():
    from chatak import chemistry as chem
    print('== Settings')
    try:
        chem.normalize_settings('fastchem', {'mode': 'grid', 'condensation': 'rainout'})
        check('grid mode with rainout is rejected', False, 'no error')
    except ValueError as error:
        check('grid mode with rainout is rejected', 'direct mode' in str(error), str(error)[:120])
    ok = chem.normalize_settings('fastchem', {'mode': 'grid', 'condensation': 'equilibrium'})
    check('grid mode with equilibrium condensation is allowed', ok['condensation'] == 'equilibrium')


def check_forward_model(input_path):
    ## End-to-end: the abundances of a chatak forward model with rainout match bottom-up FastChem.
    from chatak import load, utils
    print('== Forward model with rainout (isothermal 1375 K)')
    pars = {'isotemp': 1375., 'rprs': 0.0146, 'mp': 3.55, 'refP': 1e-3, 'rst': 1.258, 'logZ': LOGZ, 'CtoO': CTOO}
    spectra = {}
    for condensation in ('rainout', None):
        tag = condensation or 'gas'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            data = load(priors=utils.generate_priors(list(pars), ['fixed'] * len(pars), list(pars.values())),
                        pout=os.path.join(OUT, tag), mode='forward-transmission', pressure_range=[-8, 2],
                        rayleigh_species=['H2', 'He'], cia=['H2--H2', 'H2--He'], wavelength_range=[2.4, 5.2],
                        resolution='c-k', line_species=['H2O', 'CO', 'CO2', 'CH4', 'SiO'], chemistry='fastchem',
                        chemistry_settings={'condensation': condensation})
            _, spectra[tag] = data.generate_forward_models(save=True)
    path = os.path.join(OUT, 'rainout', 'forward_abundances.txt')
    header = open(path).readline().split()[1:]
    profiles = np.loadtxt(path)
    pressures, temperatures = profiles[:, 0], profiles[:, 1]
    ref = reference(temperatures, pressures, 'rainout', input_path)
    worst = max(np.max(np.abs(np.log10(profiles[:, header.index('VMR_' + sp)] / ref[sp]))) for sp in ('H2O', 'CO', 'CH4', 'SiO'))
    check('forward-model abundances = bottom-up FastChem', worst < 1e-6, f'max |dlog VMR| = {worst:.1e}')
    check('rainout changes the spectrum', np.max(np.abs(np.asarray(spectra['rainout']) - spectra['gas'])) > 1.,
          f'max |rainout - gas only| = {np.max(np.abs(np.asarray(spectra["rainout"]) - spectra["gas"])):.1f} ppm')


def main():
    input_path = os.environ.setdefault('FASTCHEM_INPUT_PATH', os.path.expanduser('~/FastChem/input'))
    shutil.rmtree(OUT, ignore_errors=True)
    check_solver(input_path)
    check_settings()
    check_forward_model(input_path)
    print(f'\n{len(FAILURES)} failed check(s)' + ( ': ' + '; '.join(FAILURES) if FAILURES else '' ))
    sys.exit(1 if FAILURES else 0)


if __name__ == '__main__':
    main()
