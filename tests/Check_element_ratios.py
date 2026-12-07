"""Checks of the element ratio priors (XtoY, e.g., NtoO, SitoO) of FastChem equilibrium chemistry.

Only forward models and single likelihood evaluations are computed (no sampling; it takes about a minute). Every check
prints [ok] or [FAIL]; the script exits with status 1 if any check fails.

    python Check_element_ratios.py

Needs FastChem's input/ folder (FASTCHEM_INPUT_PATH, default ~/FastChem/input) and pRT's correlated-k opacities of
H2O, CO, CO2, CH4, NH3, HCN, H2S, and SiO. The outputs are written to Analysis/Check_element_ratios/.
"""
import os
import sys
import time
import pickle
import shutil
import warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'Analysis', 'Check_element_ratios')
LINE_SPECIES = ['H2O', 'CO', 'CO2', 'CH4', 'NH3', 'HCN', 'H2S', 'SiO']
BASE = {'isotemp': 1375., 'rprs': 0.0146, 'mp': 3.55, 'refP': 1e-3, 'rst': 1.258, 'logZ': 1.0, 'CtoO': 0.55}
FAILURES = []


def check(label, condition, detail=''):
    print(f'  [{"ok" if condition else "FAIL"}] {label}' + ( f': {detail}' if detail else '' ))
    if not condition:
        FAILURES.append(label)


def expect_error(label, func, contains):
    ## func must raise an error whose message contains the given text.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            func()
    except Exception as error:
        check(label, contains in str(error), f'{type(error).__name__}: {str(error)[:160]}')
        return
    check(label, False, 'no error raised')


## [X/H] in the forward_abundances.txt footer has 4 decimals: comparisons use a 1e-4 dex tolerance.
def forward(tag, extra=None, chemistry='fastchem', settings=None, line_species=LINE_SPECIES, dists=None):
    ## Forward transmission model (2.4-5.2 micron); returns the spectrum, the VMR profiles, and the element footer.
    from chatak import load, utils
    pars = dict(BASE)
    pars.update(extra or {})
    priors = utils.generate_priors(list(pars), [(dists or {}).get(p, 'fixed') for p in pars], list(pars.values()))
    data = load(priors=priors, pout=os.path.join(OUT, tag), mode='forward-transmission', pressure_range=[-8, 2],
                rayleigh_species=['H2', 'He'], cia=['H2--H2', 'H2--He'], wavelength_range=[2.4, 5.2], resolution='c-k',
                line_species=line_species, chemistry=chemistry, chemistry_settings=settings or {})
    _, spectrum = data.generate_forward_models(save=True)
    path = os.path.join(OUT, tag, 'forward_abundances.txt')
    header = open(path).readline().split()[1:]
    profiles = np.loadtxt(path)
    vmr = { h[4:]: profiles[:, i] for i, h in enumerate(header) if h.startswith('VMR_') }
    elements = {}
    for line in open(path):
        if 'X/H =' in line:
            words = line[1:].split()
            elements[words[0]] = float(words[-1])     # [X/H] in dex
    return np.asarray(spectrum), vmr, elements


def check_ordering():
    from chatak import chemistry as chem
    print('== Element ratio names and ordering rules')
    check('names are parsed', [chem.element_ratio(n) for n in ('SitoO', 'TitoO', 'CotoO', 'isotemp', 'refP', 'logZ')] ==
          [('Si', 'O'), ('Ti', 'O'), ('Co', 'O'), None, None, None])
    order = chem.order_element_ratios(['MgtoSi', 'CtoO', 'SitoO', 'NtoO'])
    check('chains are ordered', order.index('CtoO') < order.index('SitoO') < order.index('MgtoSi'), str(order))
    expect_error('an element set twice', lambda: chem.order_element_ratios(['CtoO', 'OtoH']), 'both set O')
    expect_error('a loop', lambda: chem.order_element_ratios(['NtoS', 'StoN']), 'loop')
    expect_error('H cannot be set', lambda: chem.order_element_ratios(['HtoO']), 'cannot be set')
    expect_error('He cannot be set', lambda: chem.order_element_ratios(['HetoH']), 'cannot be set')
    expect_error('an element relative to itself', lambda: chem.order_element_ratios(['CtoC']), 'itself')


def solar_ratios():
    ## Solar ratios after the CtoO step: X/O = (X_sun / C_sun) * CtoO; Mg/Si = Mg_sun / Si_sun.
    from chatak import chemistry as chem
    network = chem.FastChemChemistry(chem.normalize_settings('fastchem', {})).network
    sun = lambda el: network.solar[network.element_index(el)]
    return {'NtoO': sun('N') / sun('C') * BASE['CtoO'], 'StoO': sun('S') / sun('C') * BASE['CtoO'],
            'SitoO': sun('Si') / sun('C') * BASE['CtoO'], 'MgtoSi': sun('Mg') / sun('Si')}


def check_forward_models():
    print('== Forward models')
    solar = solar_ratios()
    s0, v0, e0 = forward('base')
    check('C and O abundances are listed', set(e0) == {'C', 'O'} and abs(e0['C'] - BASE['logZ']) < 1e-4, str(e0))

    s1, v1, e1 = forward('solar_ratios', extra=solar)
    dspec = np.max(np.abs(s1 - s0))
    dvmr = max(np.max(np.abs(np.log10(v1[sp] / v0[sp]))) for sp in v0)
    check('ratios at their solar values reproduce the spectrum', dspec < 1e-6, f'max |dspectrum| = {dspec:.2e} ppm')
    check('... and the abundances', dvmr < 1e-10, f'max |dlog VMR| = {dvmr:.2e}')
    check('... and give [X/H] = logZ', all(abs(e1[el] - BASE['logZ']) < 1e-4 for el in ('N', 'S', 'Si', 'Mg')), str(e1))

    layer = np.argmin(np.abs(np.logspace(-8, 2, len(v0['H2O'])) - 1e-2))      # 10 mbar
    expected = {'NtoO': ['NH3', 'HCN'], 'StoO': ['H2S'], 'SitoO': ['SiO']}
    for name, species in expected.items():
        s, v, e = forward(f'{name}_x10', extra={name: 10 * solar[name]})
        element = name.split('to')[0]
        factors = { sp: v[sp][layer] / v0[sp][layer] for sp in species + ['H2O'] }
        check(f'{name} x10 raises {", ".join(species)}', all(factors[sp] > 2 for sp in species),
              ', '.join(f'{sp} x{f:.3g}' for sp, f in factors.items()) + f'; max |dspectrum| = {np.max(np.abs(s - s0)):.1f} ppm')
        check(f'{name} x10 gives [{element}/H] = logZ + 1', abs(e[element] - BASE['logZ'] - 1) < 1e-4, f'{e[element]:+.4f}')

    _, _, e = forward('chain', extra={'SitoO': 3 * solar['SitoO'], 'MgtoSi': 2 * solar['MgtoSi']})
    check('chain SitoO x3, MgtoSi x2', abs(e['Si'] - BASE['logZ'] - np.log10(3)) < 1e-4 and
          abs(e['Mg'] - BASE['logZ'] - np.log10(6)) < 1e-4, f'[Si/H] = {e["Si"]:+.4f}, [Mg/H] = {e["Mg"]:+.4f}')

    _, _, e = forward('reduced_network_S', {'StoO': 10 * solar['StoO']}, settings={'elements': ['H', 'He', 'C', 'N', 'O', 'S']},
                      line_species=['H2O', 'CO', 'CO2', 'CH4', 'NH3', 'HCN', 'H2S'])
    check('reduced network with S and StoO', abs(e['S'] - BASE['logZ'] - 1) < 1e-4, f'[S/H] = {e["S"]:+.4f}')


def check_errors():
    print('== Errors and warnings')
    expect_error('easychem with NtoO', lambda: forward('e1', {'NtoO': 0.1}, chemistry='easychem'), "chemistry='fastchem'")
    expect_error('FastChem grid mode with NtoO', lambda: forward('e2', {'NtoO': 0.1}, settings={'mode': 'grid'}), 'direct mode')
    expect_error('free chemistry with NtoO', lambda: forward('e3', {'NtoO': 0.1}, chemistry='free', line_species=[]),
                 "chemistry='fastchem'")
    expect_error('OtoH with CtoO', lambda: forward('e4', {'OtoH': 1e-3}), 'both set O')
    expect_error('NtoS and StoN', lambda: forward('e5', {'NtoS': 3., 'StoN': 0.3}), 'loop')
    expect_error('HtoO', lambda: forward('e6', {'HtoO': 1e3}), 'cannot be set')
    expect_error('StoO with a reduced network without S',
                 lambda: forward('e7', {'StoO': 0.03}, settings={'elements': ['H', 'He', 'C', 'N', 'O']},
                                 line_species=['H2O', 'CO', 'CO2', 'CH4']), "chemistry_settings['elements']")
    expect_error('a prior allowing NtoO = 0', lambda: forward('e8', {'NtoO': [0., 1.]}, dists={'NtoO': 'uniform'}),
                 'positive')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        forward('w1', {'AltoO': 1e-3})
    check('warning for AltoO (no modelled species with Al)', any('AltoO' in str(w.message) for w in caught))


def check_retrieval_model():
    print('== Retrieval-mode model (M1 data, 4 instruments): pickling, pin, per-instrument ratios')
    sys.path.insert(0, HERE)
    import Retrieval_eq_injection as R
    from chatak import load, model, utils
    wav, err, wav_band, res_func = R.load_observations()

    def build(ratio_priors, tag):
        names = ['logZ', 'CtoO', 'isotemp', 'refP', 'rprs', 'mp', 'rst']
        dists = ['uniform', 'uniform', 'uniform', 'loguniform', 'fixed', 'fixed', 'fixed']
        hypers = [[-1, 3], [0.1, 1.5], [800, 2500], [1e-5, 1e-1], 0.0146, 3.55, 1.258]
        for name, hyper in ratio_priors.items():
            names.append(name); dists.append('loguniform'); hypers.append(hyper)
        for ins in R.INSTRUMENTS:
            names += ['offset_' + ins, 'sigma_w_' + ins]; dists += ['fixed', 'fixed']; hypers += [0., 0.]
        pout = os.path.join(OUT, tag)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            data = load(wavelength=wav, depth={i: np.full_like(wav[i], 300.) for i in wav}, depth_err=err,
                        wav_band=wav_band, res_func=res_func, priors=utils.generate_priors(names, dists, hypers), pout=pout,
                        mode='transmission', pressure_range=[-6, 2], rayleigh_species=['H2', 'He'],
                        cia=['H2--H2', 'H2--He'], resolution='c-k', chemistry='fastchem',
                        line_species=['H2O', 'CO', 'CO2', 'CH4', 'NH3', 'H2S'])
        return model(data), pout

    def loglike(m, params):
        m.generate_forward_models(params, rebin=True)
        return m.get_loglikelihood(params) if m.modelOK else None

    params = {'logZ': 1.0, 'CtoO': 0.55, 'isotemp': 1375., 'refP': 1e-3, 'rprs': 0.0146, 'mp': 3.55, 'rst': 1.258,
              'NtoO': 0.2, 'StoO': 0.05}
    for ins in R.INSTRUMENTS:
        params['offset_' + ins] = 0.; params['sigma_w_' + ins] = 0.

    m, pout = build({'NtoO': [1e-3, 1.], 'StoO': [1e-4, 1.]}, 'retrieval')
    ll = loglike(m, params)
    ll_pickled = loglike(pickle.loads(pickle.dumps(m)), params)
    ll_pin = loglike(model(load(pin=pout)), params)
    check('pickled model gives the same log-likelihood', ll == ll_pickled, f'{ll:.6f} vs {ll_pickled:.6f}')
    check('pin gives the same log-likelihood', ll == ll_pin, f'{ll:.6f} vs {ll_pin:.6f}')
    p2 = dict(params); p2['NtoO'] = 2 * params['NtoO']
    ll2 = loglike(m, p2)
    check('NtoO changes the log-likelihood', ll2 != ll, f'{ll:.3f} -> {ll2:.3f}')

    times = []
    for k in range(6):
        p = dict(params); p['logZ'] = 1.0 + 0.01 * k        # new chemistry at every call (no cache hit)
        t0 = time.perf_counter(); loglike(m, p); times.append(time.perf_counter() - t0)
    print(f'  likelihood time with NtoO and StoO: median {1e3 * np.median(times[1:]):.0f} ms')

    m, _ = build({'NtoO_F444W': [1e-3, 1.]}, 'retrieval_per_instrument')
    p = {k: v for k, v in params.items() if k not in ('NtoO', 'StoO')}
    p['NtoO_F444W'] = 1.0
    loglike(m, p)
    passed = { ins: m.models[ins].model_parameters['chatak_chemistry_parameters']['ratios'] for ins in R.INSTRUMENTS }
    check('a per-instrument ratio (NtoO_F444W) only reaches its instrument',
          passed == {ins: ({'NtoO': 1.0} if ins == 'F444W' else None) for ins in R.INSTRUMENTS}, str(passed))


def main():
    os.environ.setdefault('FASTCHEM_INPUT_PATH', os.path.expanduser('~/FastChem/input'))
    shutil.rmtree(OUT, ignore_errors=True)
    t0 = time.time()
    check_ordering()
    check_forward_models()
    check_errors()
    check_retrieval_model()
    print(f'\n{len(FAILURES)} failed check(s) ({time.time() - t0:.0f} s)' + ( ': ' + '; '.join(FAILURES) if FAILURES else '' ))
    sys.exit(1 if FAILURES else 0)


## The guard is needed on macOS: multiprocessing workers re-import this script.
if __name__ == '__main__':
    main()
