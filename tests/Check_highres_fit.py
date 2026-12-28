"""Check of the likelihood of a joint fit of real size: the IGRINS night of WASP-77 A b (it comes with BeAR; see
Check_highres_model.py) together with a simulated low-resolution eclipse spectrum. No retrieval: single likelihoods only.

    1. set-up of the fit, and restoring it from its folder; 2. profile of the joint likelihood over each parameter;
    3. time per likelihood.

Run with:  BEAR_PATH=<BeAR folder> python tests/Check_highres_fit.py [--code petit|bear]
The results are in Analysis/HighResFit/summary_<code>.txt.
"""
import argparse
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..'), HERE]
from Check_highres_model import KP, TEFF, VALUES, stellar_grid

FREE = {'line-logH2O': [-7., -1.5], 'line-logCO': [-7., -1.5], 'Teq': [1200., 2300.], 'Kp': [142., 242.], 'dv': [-30., 30.], 'vrot': [0., 12.]}
WAVE, ERROR = np.linspace(1.7, 2.6, 90), 40.


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--code', choices=['petit', 'bear'], default='petit')
    args = parser.parse_args()
    from chatak import HighResData, load, model
    out = os.path.join(HERE, 'Analysis', 'HighResFit')
    os.makedirs(out, exist_ok=True)
    path = os.path.join(os.path.expanduser(os.environ['BEAR_PATH']), 'WASP-77Ab_highres')
    night = HighResData.from_bear_file(os.path.join(path, 'WASP-77Ab_IGRINS_em.dat'), mode='occultations', name='IGRINS')
    night.mask(min_transmission=0.3, edges=20, outliers=10).filter(n_components=4)

    settings, cia = {}, ['H2--H2', 'H2--He']
    if args.code == 'bear':
        from Retrieval_bear_injection import opacity_settings
        opacities, with_cia = opacity_settings()
        star = stellar_grid(os.path.join(out, 'star'), os.path.join(path, 'PHOENIX_5605_4.33_bear.dat'))
        settings, cia = dict(bear_settings=dict(opacities, stellar_grid=star, star_logg=4.33, star_metallicity=0.)), cia if with_cia else []
    settings.update(code=args.code, petit_vmr=True, star_effective_temperature=TEFF, pressure_range=[-6, 2],
                    filling_species={'H2': 0.85, 'He': 0.15}, cia=cia)
    priors = { name: {'distribution': 'fixed', 'hyperparameters': value} for name, value in VALUES.items() }
    priors.update({ name: {'distribution': 'uniform', 'hyperparameters': limits} for name, limits in FREE.items() })
    truth = {**VALUES, 'dv': -6., 'linescale_IGRINS': 0.6}

    def setup(name, depth, highres):
        return load(wavelength={'LR': WAVE}, depth={'LR': depth}, depth_err={'LR': np.full(WAVE.size, ERROR)}, mode='occultations',
                    priors=priors, pout=os.path.join(out, args.code, name), highres=highres, **settings)

    def loglike(m, p):
        p = dict(p)
        m.generate(p, True)
        return m.get_loglikelihood(p)

    ## The simulated spectrum has no noise (its likelihood is highest at the parameters of the simulation)
    low = model(setup('low', np.zeros(WAVE.size), None))
    low.generate(dict(truth), True)
    depth = np.copy(low.model_spec['LR']['spectrum'])
    low = model(setup('low', depth, None))
    t0 = time.time()
    data = setup('joint', depth, {'IGRINS': night})
    t1 = time.time()
    m = model(data)
    total, single = loglike(m, truth), loglike(low, truth)
    lines = [f'{args.code}: resolution {data.resolution}; high-resolution model {data.data_dict["IGRINS"]["wav_min"]:.4f}-'
             f'{data.data_dict["IGRINS"]["wav_max"]:.4f} micron; set-up {t1 - t0:.1f} s, '
             f'{os.path.getsize(os.path.join(data.pout, "highres_IGRINS.npz")) / 1e6:.0f} MB saved']
    parts = m.highres_loglikelihood(truth)
    lines.append(f'1. lnL: joint {total:.4f} = {single:.4f} (low resolution, separate run) + {parts["IGRINS"]:.4f}; difference '
                 f'{total - single - parts["IGRINS"]:.1e}')
    t0 = time.time()
    restored = model(load(pin=data.pout))
    lines.append(f'   restored in {time.time() - t0:.1f} s: difference {loglike(restored, truth) - total:.1e}')

    for name, step in (('line-logH2O', 0.5), ('line-logCO', 0.5), ('Teq', 100.), ('Kp', 10.), ('dv', 3.), ('vrot', 2.), ('linescale_IGRINS', 0.1)):
        values, row = truth[name] + step * np.arange(-2, 3), []
        for value in values:
            both = loglike(m, {**truth, name: value})
            high = m.highres_loglikelihood({**truth, name: value})['IGRINS']
            row.append(( both - total, high - parts['IGRINS'] ))
        lines.append(f'2. {name:17s}' + '  '.join(f'{v:7.4g}: {a:+8.1f} ({b:+7.1f})' for v, (a, b) in zip(values, row)))
    lines.append('   (change of the joint lnL, and of its high-resolution part)')

    def seconds(function, n=8):
        times = []
        for i in range(n):
            t0 = time.time()
            function({**truth, 'Teq': 1750. + i, 'Kp': KP + 0.1 * i})
            times.append(time.time() - t0)
        return np.median(times)
    joint, alone = seconds(lambda p: loglike(m, p)), seconds(lambda p: loglike(low, p))
    p = dict(truth)
    m.generate(p, True)
    spectrum, hr = m._highres_spectrum('IGRINS', p), data.highres_models['IGRINS']
    cross = seconds(lambda q: hr.loglike(*spectrum[:2], star_flux=spectrum[2], Kp=q['Kp'], dv=-6., vrot=4.5))
    lines.append(f'3. time per likelihood: joint {joint:.2f} s = low resolution {alone:.2f} s + high-resolution spectrum '
                 f'{joint - alone - cross:.2f} s + its likelihood {cross:.2f} s')
    print('\n'.join(lines))
    with open(os.path.join(out, f'summary_{args.code}.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
