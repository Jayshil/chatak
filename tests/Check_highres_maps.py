"""Velocity maps, trails, dependence on the time patterns, and noise test of high-resolution data (stage 7; chatak/highres_maps.py and
RetrievalPlots) with the WASP-77 A b IGRINS night that comes with BeAR. No retrieval: the planet model has values close to the
published ones (TRUTHS of Retrieval_highres.py), and small random numbers around them take the place of posterior samples.

    1. detection of the planet, and its velocities; also with H2O alone and CO alone
    2. the sum of the trail along the track of the planet is the detection of the map (up to the time filter)
    3. dependence on the number of time patterns
    4. noise test with the real night, and with white noise of the same size (must be 1)

Run with:  python Check_highres_maps.py      (2-3 minutes; environment: see Retrieval_highres.py)
Results: Analysis/HighResMaps/ (figures in retrieval/)
"""
import argparse
import copy
import os
import pickle
import time
import numpy as np

from Retrieval_highres import FIXED, HERE, KP_REF, TRUTHS, noise_level, observed_night, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--nthreads', type=int, default=4)
    parser.add_argument('--resolution', type=int, default=250000)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    from chatak import RetrievalPlots, highres_maps
    from chatak.highres_model import HighResModel
    out = os.path.join(HERE, 'Analysis', 'HighResMaps')
    settings = argparse.Namespace(data='wasp77', species=['H2O', 'CO'], gpu=args.gpu,
                                  star_smoothing=0., phase_function='dayside', noise_factor=1., transit=False, joint=False)
    night, t0 = observed_night().filter(n_components=4), time.time()
    data = setup(settings, night, os.path.join(out, 'retrieval'), args.resolution, 'chatak')

    ## 'Posterior samples'
    rng = np.random.default_rng(1)
    values = {**TRUTHS, 'Kp': KP_REF, 'dv': -6.6, 'linescale_IGRINS': 1.}
    samples = { name: values[name] + rng.normal(0., 1e-3, 50) for name in values if data.priors[name]['distribution'] != 'fixed' }
    with open(os.path.join(data.pout, '_dynesty_NS_posteriors.pkl'), 'wb') as f:
        pickle.dump({'posterior_samples': {**samples, 'loglike': np.zeros(50)}, 'lnZ': 0., 'lnZerr': 0.}, f)
    figures = RetrievalPlots(data.fit(sampler='dynesty'))
    lines = [repr(night)]

    for species in (None, 'H2O', 'CO'):
        t0 = time.time()
        wide = {} if species is None else dict(Kp=KP_REF + np.arange(-90., 91., 10.), dv=-6.6 + np.arange(-90., 91., 3.))     # (faster)
        _, _, m = figures.velocity_map(species=species, nthreads=args.nthreads, save=True, **wide)
        i, j = np.unravel_index(np.argmax(m['detection']), m['detection'].shape)
        lines.append(f'1. {species or "all lines"}: detection {m["detection"][i, j]:.1f} at Kp = {m["Kp"][i]:.0f}, dv = {m["dv"][j]:.1f} km/s; best line scale '
                     f'{m["scale"][i, j]:.2f} +- {m["scale_error"][i, j]:.2f}; map of {m["detection"].size} points in {time.time() - t0:.0f} s (with the model)')
    _, _, trail = figures.trail(save=True)
    hr, spectrum, kwargs, q = figures.highres_inputs()
    X, Y = highres_maps._statistics(hr, *hr.sums(*spectrum, q['Kp'], q['dv'], **kwargs))
    along = sum(np.interp(v, trail['velocity'], x) for v, x in zip(q['Kp'] * np.sin(2. * np.pi * night.phase) + q['dv'], trail['X']))
    lines.append(f'2. detection {X / np.sqrt(Y):.2f}; sum of f G {X:.1f}, along the trail {along:.1f}; largest sum in the planet frame '
                 f'{np.nanmax(highres_maps.coadd(trail, q["Kp"], q["dv"] + np.arange(-50., 51.))):.1f}')
    t0 = time.time()
    _, _, c = figures.components(save=True)
    lines.append('3. time patterns: detection (expected), line scale: ' + ', '.join(f'{n}: {z:.1f} ({e:.1f}), {s:.2f}' for n, z, e, s in
                 zip(c['n_components'], c['detection'], c['expected'], c['scale'])) + f'  ({time.time() - t0:.0f} s)')
    t0 = time.time()
    _, _, test = figures.noise_test(nthreads=args.nthreads, save=True)
    white = copy.copy(night)
    white.flux = np.where(night.good[:, None, :], night.background + rng.normal(size=night.flux.shape) * noise_level(night), night.flux)
    model = HighResModel(white.filter(n_components=4))
    other = highres_maps.noise_test(model, *spectrum, q['Kp'], q['dv'], linescale=0., nthreads=args.nthreads, **kwargs)
    ## Is it only noise? Without the velocities close to those of the planet in any exposure, and other random velocities
    apart = np.min(np.abs(np.outer(test['Kp'] - q['Kp'], np.sin(2. * np.pi * night.phase)) + ( test['dv'] - q['dv'] )[:, None]), axis=1) > 20.
    far = { key: value[apart] if np.shape(value) == apart.shape else value for key, value in test.items() }
    far['factor'] = np.sqrt(np.mean(far['detection']**2))
    far['factor_error'] = far['factor'] / np.sqrt(2. * np.sum(apart))
    again = highres_maps.noise_test(hr, *spectrum, q['Kp'], q['dv'], seed=1, nthreads=args.nthreads, **kwargs)
    for name, r in (('real night', test), ('real night, > 20 km/s from the planet', far), ('real night, other velocities', again), ('white noise', other)):
        lines.append(f'4. {name}: scatter without a planet {r["factor"]:.2f} +- {r["factor_error"]:.2f}, mean {r["mean"]:.2f}, largest {np.max(np.abs(r["detection"])):.1f}; '
                     f'correlation of pixels 1, 2, 3 apart {", ".join(f"{x:.3f}" for x in r["correlation"][:3])}')
    lines[-1] += f'  ({time.time() - t0:.0f} s)'
    print('\n'.join(lines))
    with open(os.path.join(out, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
