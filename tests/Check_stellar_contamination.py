"""Checks of the stellar contamination (transit light source effect) of transmission spectra by spots and faculae.

Only forward models and single model evaluations are computed (no sampling; it takes about a minute). Every check
prints [ok] or [FAIL]; the script exits with status 1 if any check fails.

    python Check_stellar_contamination.py

Needs pRT's correlated-k opacities of H2O and CO2 and pRT's PHOENIX star table. The outputs are written to
Analysis/Check_stellar_contamination/.
"""
import os
import sys
import shutil
import warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'Analysis', 'Check_stellar_contamination')
BASE = {'line-logH2O': -3., 'line-logCO2': -4., 'isotemp': 900., 'rprs': 0.05, 'mp': 10., 'refP': 1e-2, 'rst': 0.4}
TEFF = 3500.
SETUP = dict(pressure_range=[-6, 2], pressure_points=60, filling_species={'H2': 37, 'He': 12},
             rayleigh_species=['H2', 'He'], cia=[])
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


def priors_from(pars, dists=None):
    from chatak import utils
    return utils.generate_priors(list(pars), [(dists or {}).get(p, 'fixed') for p in pars], list(pars.values()))


def rackham_epsilon(wavelength, T_phot, spots=None, faculae=None):
    ## Contamination factor computed directly with pRT (independently of chatak's bin edges code).
    from petitRADTRANS.stellar_spectra.stellar_spot_correction import rackham_stellar_spot_correction as rk
    w = np.asarray(wavelength, dtype=float)
    edges = np.concatenate([[w[0] - 0.5 * (w[1] - w[0])], 0.5 * (w[1:] + w[:-1]), [w[-1] + 0.5 * (w[-1] - w[-2])]])
    denominator = np.ones(len(w))
    for het in (spots, faculae):
        if het is not None:
            denominator += rk(edges * 1e-4, T_phot, het[1], het[0]) - 1.
    return 1. / denominator


def forward(tag, extra=None, dists=None, star_effective_temperature=TEFF, save=False):
    from chatak import load
    pars = dict(BASE)
    pars.update(extra or {})
    data = load(priors=priors_from(pars, dists), pout=os.path.join(OUT, tag), mode='forward-transmission',
                wavelength_range=[0.6, 5.2], resolution='c-k', star_effective_temperature=star_effective_temperature,
                **SETUP)
    wavelength, spectrum = data.generate_forward_models(save=save)
    return np.asarray(wavelength), np.asarray(spectrum)


def check_forward():
    print('== Forward models')
    wav, base = forward('base')
    check('native grid is ascending', np.all(np.diff(wav) > 0))

    _, spotted = forward('spots', {'fspot': 0.05, 'Tspot': 2800.}, save=True)
    eps = rackham_epsilon(wav, TEFF, spots=(0.05, 2800.))
    ratio = spotted / base
    check('spots: D_obs / D = epsilon (pRT)', np.allclose(ratio, eps, rtol=1e-10), f'max |diff| = {np.max(np.abs(ratio - eps)):.2e}')
    check('cool spots increase the depths', np.all(eps > 1), f'epsilon in [{eps.min():.4f}, {eps.max():.4f}]')
    saved = np.loadtxt(os.path.join(OUT, 'spots', 'forward_stellar_contamination.txt'))
    check('epsilon is saved for forward models', np.allclose(saved[:, 1], eps, rtol=1e-10) and np.allclose(saved[:, 0], wav))

    _, fac = forward('faculae', {'ffac': 0.1, 'Tfac': 3700.})
    eps = rackham_epsilon(wav, TEFF, faculae=(0.1, 3700.))
    check('faculae: D_obs / D = epsilon (pRT)', np.allclose(fac / base, eps, rtol=1e-10))
    check('hot faculae decrease the depths', np.all(eps < 1), f'epsilon in [{eps.min():.4f}, {eps.max():.4f}]')

    _, both = forward('both', {'fspot': 0.05, 'Tspot': 2800., 'ffac': 0.1, 'Tfac': 3700.})
    eps = rackham_epsilon(wav, TEFF, spots=(0.05, 2800.), faculae=(0.1, 3700.))
    check('spots + faculae: D_obs / D = epsilon (Rackham+18 Eq. 3)', np.allclose(both / base, eps, rtol=1e-10))

    _, zero = forward('zero', {'fspot': 0., 'Tspot': 2800.})
    check('fspot = 0 changes nothing', np.allclose(zero, base, rtol=1e-12))

    _, tphot = forward('tphot', {'fspot': 0.05, 'Tspot': 2800., 'Tphot': TEFF}, star_effective_temperature=None)
    check('Tphot prior = star_effective_temperature', np.allclose(tphot, spotted, rtol=1e-12))
    _, tphot2 = forward('tphot2', {'fspot': 0.05, 'Tspot': 2800., 'Tphot': 3300.})
    eps = rackham_epsilon(wav, 3300., spots=(0.05, 2800.))
    check('Tphot prior overrides star_effective_temperature', np.allclose(tphot2 / base, eps, rtol=1e-10))


def check_errors():
    print('== Prior validation')
    expect_error('fspot needs Tspot', lambda: forward('e1', {'fspot': 0.05}), 'needs both fspot and Tspot')
    expect_error('Tfac needs ffac', lambda: forward('e2', {'Tfac': 3700.}), 'needs both ffac and Tfac')
    expect_error('Tphot alone', lambda: forward('e3', {'Tphot': 3500.}), 'only used with spots')
    expect_error('no photosphere temperature', lambda: forward('e4', {'fspot': 0.05, 'Tspot': 2800.},
                                                               star_effective_temperature=None), 'Tphot prior')
    expect_error('Tspot prior below the PHOENIX table', lambda: forward('e5', {'fspot': 0.05, 'Tspot': [1500., 3000.]},
                                                                        dists={'Tspot': 'uniform'}), 'PHOENIX')
    expect_error('unbounded fspot prior', lambda: forward('e6', {'fspot': [0.05, 0.01], 'Tspot': 2800.},
                                                          dists={'fspot': 'normal'}), 'between 0 and 1')
    expect_error('fspot above 1', lambda: forward('e7', {'fspot': 1.2, 'Tspot': 2800.}), 'between 0 and 1')
    expect_error('star_effective_temperature outside PHOENIX', lambda: forward('e8', {'fspot': 0.05, 'Tspot': 2800.},
                                                                               star_effective_temperature=1500.), 'PHOENIX')


def fake_data():
    ## Three instruments: NRS (transmission, pRT rebinning), BAND (transmission with a response function, band
    ## integration), and MIRI (occultations).
    wavelength = {'NRS': np.linspace(2.5, 5.0, 60), 'BAND': np.linspace(3.0, 4.0, 10), 'MIRI': np.linspace(5.0, 6.0, 15)}
    depth = { ins: np.full(len(w), 2500.) for ins, w in wavelength.items() }
    depth['MIRI'] = np.full(len(wavelength['MIRI']), 100.)
    depth_err = { ins: np.full(len(w), 50.) for ins, w in wavelength.items() }
    mode = {'NRS': 'transmission', 'BAND': 'transmission', 'MIRI': 'occultations'}
    wb = np.linspace(2.8, 4.2, 400)
    wav_band, res_func = {'BAND': wb}, {'BAND': np.where((wb > 2.9) & (wb < 4.1), 1., 0.)}
    return wavelength, depth, depth_err, mode, wav_band, res_func


def retrieval_model(tag, extra=None, dists=None):
    from chatak import load
    from chatak.chatak import model
    wavelength, depth, depth_err, mode, wav_band, res_func = fake_data()
    pars = dict(BASE)
    pars.update(extra or {})
    data = load(wavelength=wavelength, depth=depth, depth_err=depth_err, wav_band=wav_band, res_func=res_func,
                priors=priors_from(pars, dists), pout=os.path.join(OUT, tag), mode=mode, resolution='c-k',
                star_effective_temperature=TEFF, **SETUP)
    return data, model(data), { k: v['hyperparameters'] for k, v in data.priors.items() }


def check_retrieval_models():
    print('== Models of data (pRT rebinning, band integration, occultations)')
    _, m0, p0 = retrieval_model('r_base')
    m0.generate_forward_models(p0, rebin=True)
    base = { ins: np.copy(m0.model_spec[ins]['spectrum']) for ins in m0.instruments }

    spots = {'fspot': 0.05, 'Tspot': 2800.}
    data, m1, p1 = retrieval_model('r_spots', spots)
    m1.generate_forward_models(p1, rebin=True)
    check('flags: transmission instruments only', [data.data_dict[i]['stellar_contamination'] for i in ('BAND', 'MIRI', 'NRS')]
          == [True, False, True])

    ## pRT rebinning: the factor is computed on the data bins.
    eps = rackham_epsilon(data.wavelength['NRS'], TEFF, spots=(0.05, 2800.))
    check('pRT rebinning: D_obs / D = epsilon on the data bins',
          np.allclose(m1.model_spec['NRS']['spectrum'] / base['NRS'], eps, rtol=1e-10))

    ## Band integration: the factor is applied on the native grid, before the integration.
    m0.generate_forward_models(p0, rebin=False)
    native = m0.model_spec['BAND']
    eps_native = rackham_epsilon(native['wavelength'], TEFF, spots=(0.05, 2800.))
    kernel = m1.get_band_kernel('BAND', native['wavelength'])['normalised']
    expected = kernel @ ( native['spectrum'] * eps_native )
    check('band integration of epsilon * D (native grid)', np.allclose(m1.model_spec['BAND']['spectrum'], expected, rtol=1e-10))
    check('epsilon is stored on the native grid', np.allclose(m1.model_spec['BAND']['stellar_contamination']['epsilon'], eps_native))

    check('occultation instrument is unchanged', np.allclose(m1.model_spec['MIRI']['spectrum'], base['MIRI'], rtol=1e-12))

    ## Per-instrument priors: spots only on NRS.
    _, m2, p2 = retrieval_model('r_nrs', {'fspot_NRS': 0.05, 'Tspot_NRS': 2800.})
    m2.generate_forward_models(p2, rebin=True)
    check('fspot_NRS: NRS contaminated', np.allclose(m2.model_spec['NRS']['spectrum'], m1.model_spec['NRS']['spectrum'], rtol=1e-12))
    check('fspot_NRS: BAND unchanged', np.allclose(m2.model_spec['BAND']['spectrum'], base['BAND'], rtol=1e-12))

    expect_error('instrument-specific prior on an occultation instrument',
                 lambda: retrieval_model('r_err', {'fspot_MIRI': 0.05, 'Tspot_MIRI': 2800.}), 'only apply to transmission')

    ## Unbounded (normal) priors: invalid values are rejected for each model.
    _, m3, p3 = retrieval_model('r_normal', {'fspot': [0.05, 0.01, 0., 1.], 'Tspot': [2800., 300.], 'ffac': [0.1, 0.05], 'Tfac': 3700.},
                                dists={'fspot': 'truncatednormal', 'Tspot': 'normal', 'ffac': 'uniform'})
    for label, values, reason in (('Tspot below the PHOENIX table', {'fspot': 0.05, 'Tspot': 1500., 'ffac': 0.1}, 'PHOENIX'),
                                  ('fspot + ffac > 1', {'fspot': 0.6, 'Tspot': 2800., 'ffac': 0.5}, 'must not exceed 1')):
        p = dict(p3)
        p.update(values)
        m3.generate_forward_models(p, rebin=True)
        check(f'invalid model: {label}', not m3.modelOK and reason in (m3.invalid_reason or ''), m3.invalid_reason)
    p = dict(p3)
    p.update({'fspot': 0.05, 'Tspot': 2800., 'ffac': 0.1})
    m3.generate_forward_models(p, rebin=True)
    check('valid model after invalid ones', m3.modelOK)


if __name__ == '__main__':
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    check_forward()
    check_errors()
    check_retrieval_models()
    print(f'\n{len(FAILURES)} check(s) failed' + ( ': ' + ', '.join(FAILURES) if FAILURES else '.' ))
    sys.exit(1 if FAILURES else 0)
