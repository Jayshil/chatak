"""Check of the likelihood of a joint fit of real size: the IGRINS night of WASP-77 A b (it comes with BeAR; see
Check_highres_model.py) together with a simulated low-resolution eclipse spectrum. No retrieval: single likelihoods only.

    1. set-up of the fit, and restoring it from its folder; 2. profile of the joint likelihood over each parameter;
    3. time per likelihood.

Run with:  BEAR_PATH=<BeAR folder> python tests/Check_highres_fit.py [--code petit|bear|bear-native]
           with --code bear-native also [--likelihood chatak|bear]; [--gpu]; [--bear-filter]: the high-resolution data are filtered as
           in BeAR's likelihood (needed to compare the two likelihood options of bear-native with each other).
The results are in Analysis/HighResFit/summary_<run>.txt; --compare prints the likelihoods of all runs with --bear-filter next to
each other (they differ by the noise-like differences of the model grids, and because BeAR does not shift the star).
"""
import argparse
import os
import pathlib
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..'), HERE]
from Check_highres_model import KP, TEFF, VALUES, stellar_grid

FREE = {'line-logH2O': [-7., -1.5], 'line-logCO': [-7., -1.5], 'Teq': [1200., 2300.], 'Kp': [142., 242.], 'dv': [-30., 30.], 'vrot': [0., 12.]}
WAVE, ERROR = np.linspace(1.7, 2.6, 90), 40.


def compare(out):
    ## High-resolution part of the likelihood in all runs with --bear-filter
    runs = { path.stem[4:-11]: np.load(path) for path in sorted(pathlib.Path(out).glob('lnl_*_bearfilter.npz')) }
    print('High-resolution lnL (first row), and its change'.ljust(48) + ''.join(f'{name:>26s}' for name in runs))
    for i, name in enumerate(next(iter(runs.values()))['names']):
        values = [r['highres'][i] - ( r['highres'][0] if i else 0. ) for r in runs.values()]
        print(f'{name:48s}' + ''.join(f'{v:26.2f}' for v in values))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--code', choices=['petit', 'bear', 'bear-native'], default='petit')
    parser.add_argument('--likelihood', choices=['chatak', 'bear'], default='chatak')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--bear-filter', action='store_true')
    parser.add_argument('--compare', action='store_true')
    args = parser.parse_args()
    out = os.path.join(HERE, 'Analysis', 'HighResFit')
    os.makedirs(out, exist_ok=True)
    if args.compare:
        return compare(out)
    from chatak import HighResData, load, model
    bear_likelihood = args.code == 'bear-native' and args.likelihood == 'bear'
    run = args.code + ( f'_{args.likelihood}' if args.code == 'bear-native' else '' ) + ( '_gpu' if args.gpu else '' ) + \
          ( '_bearfilter' if args.bear_filter else '' )
    path = os.path.join(os.path.expanduser(os.environ['BEAR_PATH']), 'WASP-77Ab_highres')
    night = HighResData.from_bear_file(os.path.join(path, 'WASP-77Ab_IGRINS_em.dat'), mode='occultations', name='IGRINS')
    night.mask(min_transmission=0.3, edges=20, outliers=10).filter(
        n_components=4, **( dict(row_degree=2, remove_level=False) if args.bear_filter else {} ))

    settings, cia = {}, ['H2--H2', 'H2--He']
    if args.code != 'petit':
        from Retrieval_bear_injection import opacity_settings
        opacities, with_cia = opacity_settings()
        star = stellar_grid(os.path.join(out, 'star'), os.path.join(path, 'PHOENIX_5605_4.33_bear.dat'))
        if args.code == 'bear-native':
            opacities['likelihood'] = args.likelihood
        settings, cia = dict(bear_settings=dict(opacities, stellar_grid=star, star_logg=4.33, star_metallicity=0.,
                                           use_gpu=args.gpu)), cia if with_cia else []
    settings.update(code=args.code, petit_vmr=True, star_effective_temperature=TEFF, pressure_range=[-6, 2],
                    filling_species={'H2': 0.5, 'He': 0.085114}, cia=cia)
    priors = { name: {'distribution': 'fixed', 'hyperparameters': value} for name, value in VALUES.items() }
    priors.update({ name: {'distribution': 'uniform', 'hyperparameters': limits} for name, limits in FREE.items() })
    truth = {**VALUES, 'dv': -6., 'linescale_IGRINS': 0.6}

    def setup(name, depth, highres):
        low = {} if depth is None else dict(wavelength={'LR': WAVE}, depth={'LR': depth}, depth_err={'LR': np.full(WAVE.size, ERROR)})
        ## Sharp stellar lines and the phase function with all codes, to compare them (not the defaults of BeAR's likelihood, which warns)
        same = dict(highres_settings={'star_smoothing': 0., 'phase_function': 'dayside'}) if highres else {}
        return load(**low, mode='occultations', priors=priors, pout=os.path.join(out, run, name), highres=highres, **same, **settings)

    def loglike(m, p):
        p = dict(p)
        if m.native_likelihood:
            return m.native_loglike(p)
        m.generate(p, True)
        return m.get_loglikelihood(p)

    def highres(p, both):
        ## The high-resolution part of the joint likelihood both, of the last model of m
        return both - loglike(low, p) if bear_likelihood else m.highres_loglikelihood(p)['IGRINS']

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
    lines = [f'{run}: resolution {data.resolution}; high-resolution model {data.data_dict["IGRINS"]["wav_min"]:.4f}-'
             f'{data.data_dict["IGRINS"]["wav_max"]:.4f} micron; set-up {t1 - t0:.1f} s, '
             f'{os.path.getsize(os.path.join(data.pout, "highres_IGRINS.npz")) / 1e6:.0f} MB saved']
    part = highres(truth, total)
    lines.append(f'1. lnL: joint {total:.4f} = {single:.4f} (low resolution, separate run) + {part:.4f}; difference '
                 f'{total - single - part:.1e}')
    if bear_likelihood:
        lines.append(f"   (the high-resolution part is the difference of the two; chatak's likelihood of BeAR's spectrum: "
                     f"{m.generate_highres_models(truth)['IGRINS']['loglike']:.4f})")
        alone = loglike(model(setup('highres', None, {'IGRINS': night})), truth)
        lines.append(f'   high-resolution data alone: {alone:.4f}')
    saved = [('truth', total, part)]
    t0 = time.time()
    restored = model(load(pin=data.pout))
    lines.append(f'   restored in {time.time() - t0:.1f} s: difference {loglike(restored, truth) - total:.1e}')

    for name, step in (('line-logH2O', 0.5), ('line-logCO', 0.5), ('Teq', 100.), ('Kp', 10.), ('dv', 3.), ('vrot', 2.), ('linescale_IGRINS', 0.1)):
        values, row = truth[name] + step * np.arange(-2, 3), []
        for value in values:
            both = loglike(m, {**truth, name: value})
            high = highres({**truth, name: value}, both)
            row.append(( both - total, high - part ))
            saved.append((f'{name} = {value:.4g}', both, high))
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
    if bear_likelihood:
        lines.append(f'3. time per likelihood: joint {joint:.3f} s, low resolution alone {alone:.3f} s')
    else:
        p = dict(truth)
        m.generate(p, True)
        spectrum, hr = m._highres_spectrum('IGRINS', p), data.highres_models['IGRINS']
        cross = seconds(lambda q: hr.loglike(*spectrum[:2], star_flux=spectrum[2], Kp=q['Kp'], dv=-6., vrot=4.5))
        lines.append(f'3. time per likelihood: joint {joint:.3f} s, of which the high-resolution likelihood {cross:.3f} s; low resolution alone {alone:.3f} s')
    np.savez(os.path.join(out, f'lnl_{run}.npz'), names=[s[0] for s in saved], joint=[s[1] for s in saved], highres=[s[2] for s in saved])
    print('\n'.join(lines))
    with open(os.path.join(out, f'summary_{run}.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
