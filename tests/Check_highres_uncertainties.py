"""Are the uncertainties from the high-resolution likelihood right for real noise? No retrievals: many injections with a linearised model.

The simulated planet of Retrieval_highres.py is injected into the IGRINS night of WASP-77 A b at 50 pairs of velocities, all away from the
real planet and from the tellurics. For each, the time patterns are calculated again, and the shift of the maximum of the likelihood from
the injected values is calculated to first order, from the derivatives of the filtered model at these values (score and Fisher matrix):
    shift = C s,  s = sum of N / chi^2 (f - G) dG/dtheta,  C^-1 = sum of N / chi^2 (dG/dtheta)(dG/dtheta)^T
The rms of shift / sqrt(C_ii) is 1 if the uncertainties are right, and 2 if they are too small by a factor of 2. The same is done with white noise
of the same size (Retrieval_highres.noise_level). 'predicted': the scatter expected from the correlation of the noise in neighbouring pixels. Parameters: H2O, CO, two of the temperature profile, the line scale, Kp, dv; and CO/H2O.

Run with:  python Check_highres_uncertainties.py [--components 4 8] [--processes 7]     (a few minutes; environment: see Retrieval_highres.py)
Results: Analysis/HighResUncertainties/summary.txt
"""
import argparse
import copy
import multiprocessing
import os
import time
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '1')                # one thread per process
import numpy as np

from Retrieval_highres import FIXED, HERE, TRUTHS, noise_level, observed_night, setup

TRACKS = [ (Kp, dv) for Kp in (-250., -220., -190., -160., -130.) for dv in (-100., -80., -60., -40., -20., 0., 20.) ] + \
         [ (Kp, dv) for Kp in (130., 160., 190., 220., 250.) for dv in (70., 90., 110.) ]
STEPS = {'line-logH2O': 0.05, 'line-logCO': 0.05, 'Tref': 20., 'a1': 0.005}
NAMES = list(STEPS) + ['linescale', 'Kp', 'dv']
LAGS = 10                       # pixels
SHARED = {}


def spectra(night, out):
    """The spectrum of the planet and its derivatives: {name: spectrum}, with the wavelengths and the star."""
    from chatak import model
    args = argparse.Namespace(data='injection', track=(0., 0.), species=['H2O', 'CO'], gpu=False,
                                  star_smoothing=0., phase_function='dayside', noise_factor=1., transit=False, joint=False)
    truth = {**TRUTHS, **FIXED, 'Kp': 0., 'dv': 0., 'linescale_IGRINS': 1.}
    wide = { name: {'distribution': 'uniform', 'hyperparameters': [-limit, limit]} for name, limit in (('Kp', 260.), ('dv', 120.)) }
    m = model(setup(args, night, os.path.join(out, 'model'), 250000, 'chatak', truth=truth, priors=wide))
    def run(**changes):
        p = {**truth, **changes}
        m.generate(p, True)
        return [ np.copy(x) for x in m._highres_spectrum('IGRINS', p) ]
    wavelength, spectrum, star = run()
    result = {'planet': spectrum}
    for name, step in STEPS.items():
        result[name] = ( run(**{name: truth[name] + step})[1] - run(**{name: truth[name] - step})[1] ) / ( 2. * step )
    return wavelength, star, result


def start_worker(shared):
    SHARED.update(shared)


def one_track(task):
    ## Shifts and the covariance matrix of one injection
    from chatak.highres_model import HighResModel
    (Kp, dv), noise, components, seed = task
    night, (wavelength, star, models) = SHARED['night'], SHARED['spectra']
    hr = HighResModel(night)
    signal = lambda spectrum, Kp=Kp, dv=dv: hr.planet(wavelength, spectrum, Kp=Kp, dv=dv, vrot=FIXED['vrot'], star_flux=star)
    planet = signal(models['planet'])
    data = copy.deepcopy(night)
    if noise == 'real':
        data.flux = night.flux * ( 1. + planet )
    else:
        data.flux = night.background * ( 1. + planet ) + np.random.default_rng(seed).normal(size=night.flux.shape) * SHARED['noise']
    data.flux = np.where(night.good[:, None, :], data.flux, night.flux)
    data.filter(n_components=components)
    G = data.process(planet)
    derivatives = [ data.process(signal(models[name])) for name in STEPS ] + [G]
    derivatives.append(data.process(( signal(models['planet'], Kp=Kp + 0.5) - signal(models['planet'], Kp=Kp - 0.5) )))
    derivatives.append(data.process(( signal(models['planet'], dv=dv + 0.25) - signal(models['planet'], dv=dv - 0.25) ) / 0.5))
    residual = data.filtered - G
    weight = np.zeros(residual.shape[:2])
    n = np.sum(night.good, axis=1)
    weight[data.orders] = n[data.orders, None] / np.sum(residual[data.orders]**2, axis=2)
    J = np.array(derivatives)
    fisher = np.einsum('akji,bkji,kj->ab', J, J, weight, optimize=True)
    score = np.einsum('akji,kji,kj->a', J, residual, weight, optimize=True)
    C = np.linalg.inv(fisher)
    ## Correlation of pixels lag apart (pairs of unmasked pixels; mean of all rows), and the covariance matrix that follows from it:
    ## C B C, with B the covariance of the score for noise with this correlation
    correlation, B = [], np.copy(fisher)
    for lag in range(1, LAGS + 1):
        pairs = ( night.good[:, lag:] & night.good[:, :-lag] )[:, None, :]
        x, y = residual[:, :, lag:] * pairs, residual[:, :, :-lag] * pairs
        correlation.append(np.einsum('kj,kji,kji->', weight, x, y) / np.einsum('kj,kji,kji->', weight, x, x))
        overlap = np.einsum('akji,bkji,kj->ab', J[:, :, :, lag:], J[:, :, :, :-lag], weight, optimize=True)
        B += correlation[-1] * ( overlap + overlap.T )
    return C.dot(score), C, correlation, C.dot(B).dot(C), 0.5 * np.sum(weight[:, :, None] * ( data.filtered**2 - residual**2 ))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--components', type=int, nargs='+', default=[4])
    parser.add_argument('--processes', type=int, default=7)
    parser.add_argument('--tracks', type=int, default=len(TRACKS), help='only the first ones (to test the script)')
    args = parser.parse_args()
    out = os.path.join(HERE, 'Analysis', 'HighResUncertainties')
    os.makedirs(out, exist_ok=True)
    night = observed_night().filter(n_components=4)
    SHARED.update(night=night, noise=noise_level(night), spectra=spectra(night, out))
    extra = np.zeros(len(NAMES))
    extra[NAMES.index('line-logCO')], extra[NAMES.index('line-logH2O')] = 1., -1.
    combinations = np.vstack([np.eye(len(NAMES)), extra])
    lines = [f'{args.tracks} injections into {night!r}', 'pull = (best fit - injected) / uncertainty; the error of an rms from 50 injections is 10%']
    saved = {}
    for components in args.components:
        for noise in ('real', 'white'):
            t0 = time.time()
            ## (not 'fork': BeAR has started threads in this process)
            with multiprocessing.get_context('spawn').Pool(args.processes, initializer=start_worker, initargs=(SHARED,)) as pool:
                results = pool.map(one_track, [ (track, noise, components, i) for i, track in enumerate(TRACKS[:args.tracks]) ], chunksize=1)
            shifts = np.array([ combinations.dot(r[0]) for r in results ])
            errors = np.array([ np.sqrt(np.diag(combinations.dot(r[1]).dot(combinations.T))) for r in results ])
            pulls = shifts / errors
            predicted = np.median([ np.sqrt(np.diag(combinations.dot(r[3]).dot(combinations.T))) for r in results ] / errors, axis=0)
            saved.update({ f'{noise}_{components}_{key}': value for key, value in (('shifts', shifts), ('errors', errors)) })
            lines.append(f'\n{noise} noise, {components} components: lnL gain of the planet {np.median([ r[4] for r in results ]):.0f} (median); correlation of pixels '
                         f'1, 2, 3, 5, 10 apart: {", ".join(f"{c:.3f}" for c in np.mean([ r[2] for r in results ], axis=0)[[0, 1, 2, 4, 9]])}  ({time.time() - t0:.0f} s)')
            lines.append(f'    {"parameter":<14s} {"uncertainty":>12s} {"mean pull":>10s} {"rms pull":>9s} {"scatter":>8s} {"largest":>8s} {"predicted":>10s}')
            for i, name in enumerate(NAMES + ['log(CO/H2O)']):
                lines.append(f'    {name:<14s} {np.median(errors[:, i]):12.3g} {np.mean(pulls[:, i]):10.2f} {np.sqrt(np.mean(pulls[:, i]**2)):9.2f} '
                             f'{np.std(pulls[:, i], ddof=1):8.2f} {np.max(np.abs(pulls[:, i])):8.1f} {predicted[i]:10.2f}')
            scatter = np.std(pulls[:, :len(NAMES)], axis=0, ddof=1)
            lines.append(f'    all parameters: scatter {np.sqrt(np.mean(scatter**2)):.2f}')
    np.savez(os.path.join(out, 'pulls.npz'), tracks=TRACKS[:args.tracks], names=NAMES + ['log(CO/H2O)'], **saved)
    print('\n'.join(lines))
    with open(os.path.join(out, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
