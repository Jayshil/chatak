"""Retrievals of high-resolution emission spectra with code='bear-native' (stage 6 of
chatak/Notes/high_resolution_retrieval_notes.md). They are meant to run on a cluster with a GPU: see
cluster/submit_highres_retrievals_gpu.lsf.

--data:
    wasp77      the real IGRINS night of WASP-77 A b that comes with BeAR (Line et al. 2021)
    injection   the same night with a simulated planet at other velocities (--track Kp dv): the observed fluxes are multiplied by
                1 + (planet signal), and the time patterns are calculated again. The noise, the tellurics and the star are real; the
                real planet stays in the data, far away in velocity.
    white       star and tellurics as reconstructed from the night, with the simulated planet and white noise of the same size:
                the ideal case
--joint (injection, white) adds a simulated low-resolution eclipse spectrum of the same planet (1.5-2.4 micron, 40 ppm per bin).
The simulated planet is computed at --truth-resolution, and retrieved at --resolution.

--transit (injection, white): a transit instead of an eclipse. The exposures of the night get phases around 0 (79 exposures in 4.8 hours, with a
transit of 3 hours in the middle, trapezoidal), and the simulated planet is like HD 209458 b (TRANSIT_FIXED, TRANSIT_TRUTHS): isothermal, H2O and
CO, a grey cloud deck at 10 mbar, and its whole transit depth, lines and level. The noise, the tellurics, and the star are those of WASP-77 A (its
planet is still in the data of 'injection', as weak emission lines at other velocities). Free parameters (9): the four species, the temperature,
the pressure of the cloud top, Kp, dv, and the line scale; with --joint (the transit depths at 1.5-2.4 micron) also Rp/Rs. Only chatak's
likelihood: BeAR's is wrong for nights with exposures out of transit.

--likelihood chatak: chatak's likelihood of BeAR's spectra; bear: BeAR's own (it keeps the star at rest, always subtracts a
quadratic from the filtered spectra, and leaves the level of the planet signal in the model). Because BeAR's stellar lines are not at the
velocity of the star, they must be smoothed out, as in BeAR's example (--star-smoothing, default 240 km/s with bear): with sharp lines,
very hot planets (3000 to 60,000 K) had the highest likelihoods.

--phase-function dayside: the planet signal grows towards the eclipse as [(1 - cos 2 pi phase) / 2]^2; none: the same in all exposures (then
the line scale is relative to the average brightness in the night). Default: dayside with chatak's likelihood, none with BeAR's: because it
leaves the level of the planet signal in the model, it is wrong if this level changes in time (too hot planets, too large line scales).
The simulated planets always have the dayside phase function.

Free parameters (13): H2O, CO, CO2, CH4; the six of the Madhusudhan & Seager (2009) temperature profile (Tref is the temperature at the
top of the atmosphere, as T0 in the papers); Kp, dv, and the line scale. The priors are those of the BeAR paper (arXiv:2611.08489), which
also has 13CO, H2S, NH3 and HCN; these can be added with --species (if there are opacities: 13CO is 13C16O).

Expected results:
    - wasp77: the published values (--compare prints them), with differences of about their uncertainties. The pressures and slopes of the
      temperature profile have wide posteriors; compare the temperatures at 0.01, 0.1 and 1 bar.
    - 'bear' and 'chatak' agree within their uncertainties; so do 4 and 8 components, and R = 125,000 and 250,000.
    - white: the injected values within ~2 sigma. injection: larger deviations, because the noise of the real data is correlated
      (the BeAR paper finds an rms of 1.5-2.2 sigma; see also Check_highres_uncertainties.py).
    - --slices 40: the same posteriors and lnZ as without it. If lnZ is lower and the uncertainties are larger, the sampler takes too few
      steps (as in the 'regressors' fit of Retrieval_crosscorr_injection.py), and the other retrievals need --slices as well.
    - --transit: the same as for the eclipses. Kp has large uncertainties (the velocity of the planet changes by only ~30 km/s in the transit) and is
      correlated with dv; temperature, line scale, cloud top, and abundances are correlated without low-resolution data.
    - joint: smaller uncertainties of the line scale, the temperatures, and the abundances.

Other modes:
    --check      no retrieval: a few likelihoods and their time
    --plots      velocity maps, trail, dependence on the time patterns, noise test, and calibrated uncertainties of a finished retrieval
                 (give the options of the retrieval, --gpu included; a few minutes on a CPU); results in the folder plots/. Retrievals
                 make them at their end, in retrieval/
    --compare    table of the results of all finished retrievals (Analysis/HighRes_*/)

Examples:
    python Retrieval_highres.py --data wasp77 --gpu
    python Retrieval_highres.py --data injection --track -200 -20 --joint --gpu
    python Retrieval_highres.py --transit --data white --gpu
    python Retrieval_highres.py --data wasp77 --gpu --plots
    python Retrieval_highres.py --compare

Environment: BEAR_PATH, BEAR_MOLECULE_PATH, BEAR_CIA_PATH, BEAR_OPACITY_FOLDERS (see cluster/bear_env.sh).
"""
import argparse
import copy
import gc
import json
import os
import shutil
import sys
import time
from glob import glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..'), HERE]

from chatak.highres_model import BEAR_STAR_SMOOTHING
from Check_highres_model import TEFF, stellar_grid
from Retrieval_bear_injection import opacity_settings

KP_REF = 192.06                                     # published orbital velocity, km/s
REAL_PLANET = (191.6, -6.7)                         # Kp and dv of the real planet, km/s (it is also in the data of --data injection)
FIXED = {'surfgrav': 10.**3.474, 'rprs': 0.130202, 'rst': 0.91, 'refP': 0.1, 'log10Pset': -6., 'vrot': 4.52}
## The injected planet: about the published atmosphere (T = 1685, 1845, and 2040 K at 0.01, 0.1 and 1 bar)
TRUTHS = {'line-logH2O': -3.7, 'line-logCO': -3.7, 'Tref': 1400., 'log10P1': 0., 'log10P2': -2., 'log10P3': 1., 'a1': 0.545, 'a2': 0.7}
## --transit: phases of the exposures (period 3.52 days: 4.8 hours), contacts of the transit, and the planet
TRANSIT_PHASES, TRANSIT_HALF, TRANSIT_INGRESS = (-0.0285, 0.0285), 0.0178, 0.005
TRANSIT_FIXED = {'surfgrav': 933., 'rprs': 0.1209, 'rst': 1.16, 'refP': 0.01, 'vrot': 2.}
TRANSIT_TRUTHS = {'line-logH2O': -3.3, 'line-logCO': -3.3, 'isotemp': 1400., 'ctp': 1e-2}
TRACKS = {False: (-200., -20.), True: (145., -20.)} # default velocities of the simulated planet (eclipse, transit), km/s
ABSENT = -12.                                       # log10 mixing ratio of the species that are not injected
PRESSURES = (0.01, 0.1, 1.)                         # bar, for the temperatures in the tables
LR_WAVE, LR_ERROR = np.linspace(1.5, 2.4, 90), 40.  # micron, ppm
SOLAR_C, SOLAR_O = 10.**-3.57, 10.**-3.31           # per H, Asplund et al. (2009)
## Medians and uncertainties of the retrievals of the same night; dv is dVsys, and Kp = 192.06 + dKp
PUBLISHED = {
    'published: Wang et al. 2026 (BeAR)': {'line-logH2O': (-3.74, 0.15, 0.12), 'line-logCO': (-3.65, 0.22, 0.20), 'T(0.01 bar)': (1686., 93., 137.),
        'T(0.1 bar)': (1816., 86., 71.), 'T(1 bar)': (1943., 221., 146.), 'Kp': (191.61, 0.90, 0.92), 'dv': (-6.60, 0.60, 0.57),
        'log10(linescale)': (0.25, 0.74, 0.38), 'C/O': (0.57, 0.07, 0.07), '[(C+O)/H]': (-0.29, 0.17, 0.15)},
    'published: Smith et al. 2024a': {'line-logH2O': (-3.97, 0.11, 0.10), 'line-logCO': (-3.81, 0.19, 0.17), 'Kp': (190.80, 0.85, 0.85),
        'dv': (-5.27, 0.51, 0.53), 'log10(linescale)': (0.15, 0.52, 0.53), 'C/O': (0.59, 0.07, 0.07), '[(C+O)/H]': (-0.53, 0.16, 0.13)},
    'published: Line et al. 2021': {'C/O': (0.59, 0.08, 0.08), '[(C+O)/H]': (-0.48, 0.14, 0.14)}}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', choices=['wasp77', 'injection', 'white'], default='wasp77')
    parser.add_argument('--transit', action='store_true', help='simulated transit (with --data injection or white)')
    parser.add_argument('--track', type=float, nargs=2, default=None, metavar=('KP', 'DV'), help='velocities of the simulated planet, km/s '
                        '(default: -200 -20; with --transit 145 -20)')
    parser.add_argument('--joint', action='store_true', help='with a simulated low-resolution spectrum')
    parser.add_argument('--likelihood', choices=['chatak', 'bear'], default='chatak')
    parser.add_argument('--star-smoothing', type=float, default=None, help='extra smoothing (sigma, km/s) of the stellar spectrum; '
                        'default: 0 with chatak, 240 with bear (as in its example)')
    parser.add_argument('--phase-function', choices=['dayside', 'none'], default=None, help='brightness of the planet in the model as a '
                        'function of phase; default: dayside with chatak, none (constant) with bear')
    parser.add_argument('--noise-factor', type=float, default=1., help='the log-likelihood of the high-resolution data is divided by this '
                        'number, for correlated noise (default 1: independent pixels; about 2 for this night)')
    parser.add_argument('--components', type=int, default=4, help='number of time patterns removed from each order')
    parser.add_argument('--species', nargs='+', default=['H2O', 'CO', 'CO2', 'CH4'])
    parser.add_argument('--gpu', action='store_true', help='BeAR on the GPU (with nthreads > 1: needs MPS)')
    parser.add_argument('--resolution', type=int, default=250000, help='model resolution of the retrieval')
    parser.add_argument('--truth-resolution', type=int, default=500000, help='model resolution of the simulated planet')
    parser.add_argument('--sampler', default='dynesty')
    parser.add_argument('--nlive', type=int, default=500)
    parser.add_argument('--slices', type=int, default=None, help="steps of the sampler for each new point (dynesty's slices; "
                        'default: 3 + number of parameters). More steps: slower, but safer for curved degeneracies')
    parser.add_argument('--maxiter', type=int, default=None, help='stop after this many iterations (to test the script)')
    parser.add_argument('--nthreads', type=int, default=int(os.environ.get('LSB_DJOB_NUMPROC', 1)))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', default=None, help='output folder (default: Analysis/HighRes_<configuration>)')
    parser.add_argument('--restart', action='store_true', help='ignore an existing checkpoint')
    parser.add_argument('--check', action='store_true', help='a few likelihoods; no retrieval')
    parser.add_argument('--plots', action='store_true', help='figures of the high-resolution data for a finished retrieval')
    parser.add_argument('--compare', action='store_true', help='table of the finished retrievals')
    args = parser.parse_args()
    if args.transit and ( args.data == 'wasp77' or args.likelihood == 'bear' or args.phase_function or args.star_smoothing ):
        parser.error("--transit needs --data injection or white, and --likelihood chatak; it has no phase function and no stellar spectrum.")
    args.track = list(args.track or TRACKS[args.transit])
    if args.star_smoothing is None:
        args.star_smoothing = BEAR_STAR_SMOOTHING if args.likelihood == 'bear' else 0.
    if args.phase_function is None:
        args.phase_function = 'none' if args.likelihood == 'bear' else 'dayside'
    if args.joint and args.data == 'wasp77':
        parser.error('--joint uses a simulated low-resolution spectrum: use it with --data injection or white.')
    if not {'H2O', 'CO'} <= set(args.species):
        parser.error('--species must contain H2O and CO.')
    return args


def tag(args):
    name = ( 'transit_' if args.transit else '' ) + args.data
    if args.data != 'wasp77':
        name += f'_Kp{args.track[0]:g}_dv{args.track[1]:g}' + ( '_joint' if args.joint else '' )
    return ( f'{name}_{args.likelihood}_n{args.components}_R{args.resolution}' + ( '_gpu' if args.gpu else '' )
             + ( '' if args.star_smoothing == 0. else f'_star{args.star_smoothing:g}' )
             + ( '' if args.phase_function == 'dayside' else '_nophase' )
             + ( '' if args.noise_factor == 1. else f'_f{args.noise_factor:g}' )
             + ( '' if args.slices is None else f'_slices{args.slices}' )
             + ( '' if args.species == ['H2O', 'CO', 'CO2', 'CH4'] else '_' + '-'.join(args.species) ) )


def data_folder():
    return os.path.join(os.path.expanduser(os.environ['BEAR_PATH']), 'WASP-77Ab_highres')


def observed_night(transit=False):
    from chatak import HighResData
    settings = dict(mode='occultations')
    if transit:
        phase = np.linspace(*TRANSIT_PHASES, 79)
        settings = dict(mode='transmission', phase=phase, transit_weight=np.clip(( TRANSIT_HALF - np.abs(phase) ) / TRANSIT_INGRESS, 0., 1.))
    night = HighResData.from_bear_file(os.path.join(data_folder(), 'WASP-77Ab_IGRINS_em.dat'), name='IGRINS', **settings)
    return night.mask(min_transmission=0.3, edges=20, outliers=10)


def filter_night(night, args):
    ## BeAR's likelihood always subtracts a quadratic, and does not remove the level of the planet signal
    return night.filter(n_components=args.components, **( dict(row_degree=2, remove_level=False) if args.likelihood == 'bear' else {} ))


def setup(args, night, pout, resolution, likelihood, depth=None, truth=None, priors=None):
    """chatak.load of the retrieval, or (truth: parameter values) with fixed parameters, except those in priors."""
    from chatak import load
    def prior(distribution, value):
        return {'distribution': distribution, 'hyperparameters': value}
    if truth is not None:
        priors = {**{ name: prior('fixed', value) for name, value in truth.items() }, **( priors or {} )}
    else:
        Kp, dv = ( KP_REF, 0. ) if args.data == 'wasp77' else args.track
        priors = { 'line-log' + species: prior('uniform', [-12., -0.3]) for species in args.species }
        if args.transit:
            priors.update({'isotemp': prior('uniform', [500., 2500.]), 'ctp': prior('loguniform', [1e-6, 1e2])})
        else:
            priors.update({'Tref': prior('uniform', [500., 2500.]), 'log10P1': prior('uniform', [-5.5, 2.5]), 'log10P2': prior('uniform', [-5.5, 2.5]),
                           'log10P3': prior('uniform', [-2., 2.]), 'a1': prior('uniform', [0.02, 2.]), 'a2': prior('uniform', [0.02, 2.])})
        width = 60. if args.transit else 20.
        priors.update({'Kp': prior('uniform', [Kp - width, Kp + width]), 'dv': prior('uniform', [dv - 20., dv + 20.]),
                       'linescale_IGRINS': prior('loguniform', [0.01, 100.])})
        priors.update({ name: prior('fixed', value) for name, value in ( TRANSIT_FIXED if args.transit else FIXED ).items() })
        if args.transit and args.joint:
            priors['rprs'] = prior('uniform', [0.9 * TRANSIT_FIXED['rprs'], 1.1 * TRANSIT_FIXED['rprs']])
    ## The simulated planet always has the sharp stellar lines and the phase function
    smoothing = args.star_smoothing if truth is None else 0.
    phase_function = 'dayside' if truth is not None or args.phase_function == 'dayside' else None
    opacities, has_cia = opacity_settings()
    bear = dict(opacities, use_gpu=args.gpu, likelihood=likelihood)
    if args.transit:
        special = dict(highres_settings={'noise_factor': args.noise_factor})
    else:
        star = stellar_grid(os.path.join(HERE, 'Analysis', 'HighResStar'), os.path.join(data_folder(), 'PHOENIX_5605_4.33_bear.dat'))
        bear.update(stellar_grid=star, star_logg=4.33, star_metallicity=0.)
        special = dict(star_effective_temperature=TEFF, highres_settings={'star_smoothing': smoothing, 'phase_function': phase_function,
                                                                          'noise_factor': args.noise_factor})
    if likelihood == 'bear' and depth is not None:
        resolution = {'LR': 100000, 'IGRINS': resolution}
    low = {} if depth is None else dict(wavelength={'LR': LR_WAVE}, depth={'LR': depth}, depth_err={'LR': np.full(LR_WAVE.size, LR_ERROR)})
    return load(**low, mode='transmission' if args.transit else 'occultations', priors=priors, pout=pout, highres={'IGRINS': night},
                code='bear-native', resolution=resolution, bear_settings=bear, **special,
                pressure_range=[-6, 2.6], petit_vmr=True, filling_species={'H2': 0.5, 'He': 0.085114}, cia=['H2--H2', 'H2--He'] if has_cia else [])


def truth_values(args):
    values = { 'line-log' + species: ABSENT for species in args.species }
    planet = {**TRANSIT_TRUTHS, **TRANSIT_FIXED} if args.transit else {**TRUTHS, **FIXED}
    return {**values, **planet, 'Kp': args.track[0], 'dv': args.track[1], 'linescale_IGRINS': 1.}


def make_night(args, out):
    """The high-resolution data (filtered) and the low-resolution depths (None if there are none) of this configuration. Simulated data
    are saved in simulated.npz, which is used again if the job is resumed."""
    from chatak import model
    night = observed_night(args.transit)
    if args.data == 'wasp77':
        return filter_night(night, args), None
    path = os.path.join(out, 'simulated.npz')
    ## The simulation does not depend on the retrieval's settings (all configurations use the same data)
    settings = json.dumps([args.data, list(args.track), args.truth_resolution, args.seed, args.joint, truth_values(args)])
    if os.path.exists(path):
        with np.load(path) as f:
            if str(f['settings']) != settings:
                raise RuntimeError(f'{path} belongs to other settings; delete it, or give another --out.')
            night.flux, depth = f['flux'].astype(float), f['depth']
        return filter_night(night, args), depth if args.joint else None

    night.filter(n_components=4)
    data = setup(args, night, os.path.join(out, 'truth_model'), args.truth_resolution, 'chatak', np.zeros(LR_WAVE.size) if args.joint else None,
                 truth_values(args))
    m, p = model(data), truth_values(args)
    m.generate(dict(p), True)
    if not m.modelOK:
        raise RuntimeError(f'The simulated planet is invalid: {m.invalid_reason}')
    wavelength, spectrum, star = m._highres_spectrum('IGRINS', p)
    planet = data.highres_models['IGRINS'].planet(wavelength, spectrum, Kp=p['Kp'], dv=p['dv'], vrot=p['vrot'], star_flux=star)
    rng, simulated = np.random.default_rng(args.seed), copy.deepcopy(night)
    if args.data == 'injection':
        simulated.flux = night.flux * ( 1. + planet )
    else:
        simulated.flux = night.background * ( 1. + planet ) + rng.normal(size=night.flux.shape) * noise_level(night)
    simulated.flux = np.where(night.good[:, None, :], simulated.flux, night.flux)
    depth = np.zeros(0)
    if args.joint:
        clean = np.array(m.model_spec['LR']['spectrum'])
        depth = clean + rng.normal(0., LR_ERROR, clean.size)
        np.savetxt(os.path.join(out, 'simulated_LR.txt'), np.column_stack([LR_WAVE, depth, np.full(depth.size, LR_ERROR), clean]),
                   header='wavelength_micron depth_ppm depth_err_ppm noiseless_model_ppm')
    np.savez_compressed(path, settings=settings, flux=simulated.flux, depth=depth)
    del m, data
    gc.collect()                    # frees BeAR's (GPU) memory before the retrieval
    simulated._remove_filter()
    return filter_night(simulated, args), depth if args.joint else None


def noise_level(night):
    """Noise of each pixel and exposure from the scatter of the filtered data: (rms of the pixel) x (rms of the exposure) / (rms of the
    order), corrected for the noise that the filter removes."""
    out = np.zeros(night.flux.shape)
    for k in night.orders:
        use, f = night.good[k], night.filtered[k][:, night.good[k]]
        lost = night._left[k].shape[1] / night.n_exposures
        out[k][:, use] = np.sqrt(np.mean(f**2, axis=1))[:, None] * np.sqrt(np.mean(f**2, axis=0)) / np.sqrt(np.mean(f**2) * ( 1. - lost ))
    return out


def loglike(m, p):
    p = dict(p)
    if m.native_likelihood:
        value = m.native_loglike(p)
        return -np.inf if value is None else value
    m.generate(p, True)
    return m.get_loglikelihood(p) if m.modelOK else -np.inf


def check(args, out):
    ## Likelihoods at the values of the simulation (or close to the published ones), next to them, and of random draws from the priors
    from chatak import model
    t0 = time.time()
    night, depth = make_night(args, out)
    t1 = time.time()
    m = model(setup(args, night, os.path.join(out, 'check'), args.resolution, args.likelihood, depth))
    lines = [f'{tag(args)}: {night!r}', f'set-up: data {t1 - t0:.1f} s, model {time.time() - t1:.1f} s']
    p = truth_values(args)
    if args.data == 'wasp77':
        p.update({'Kp': KP_REF, 'dv': -6.})
    best = loglike(m, p)
    lines.append(f'lnL {best:.2f}; changes:')
    profile = (('isotemp', 200.), ('ctp', 0.005)) if args.transit else (('Tref', 200.), ('a1', 0.1))
    for name, step in (('line-logH2O', 0.3), ('line-logCO', 0.3), *profile, ('Kp', 5.), ('dv', 3.), ('linescale_IGRINS', 0.2)):
        lines.append(f'    {name:17s} -{step:g}: {loglike(m, {**p, name: p[name] - step}) - best:8.1f}    +{step:g}: '
                     f'{loglike(m, {**p, name: p[name] + step}) - best:8.1f}')
    rng, times, values = np.random.default_rng(0), [], []
    for _ in range(12):
        q = { **p, **{ 'line-log' + s: rng.uniform(-12., -0.3) for s in args.species } }
        if args.transit:
            q.update({'isotemp': rng.uniform(500., 2500.), 'ctp': 10.**rng.uniform(-6., 2.)})
        else:
            q.update({'Tref': rng.uniform(500., 2500.), 'log10P1': rng.uniform(-5.5, 2.5), 'log10P2': rng.uniform(-5.5, 2.5),
                      'log10P3': rng.uniform(-2., 2.), 'a1': rng.uniform(0.02, 2.), 'a2': rng.uniform(0.02, 2.)})
        t0 = time.time()
        values.append(loglike(m, q))
        times.append(time.time() - t0)
    values = np.array(values)
    ok = values > -1e50
    lines.append(f'random draws: {np.sum(ok)} of {ok.size} valid; time per likelihood {np.median(np.array(times)[ok]):.3f} s (one process)')
    print('\n'.join(lines))
    with open(os.path.join(out, 'check_summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


def derived(samples, species):
    """The parameters of the tables, from samples or single values of the retrieved parameters."""
    from chatak.bear_utils import madhu_seager_2009
    get = lambda name: np.atleast_1d(np.asarray(samples[name], dtype=float))
    out = { 'line-log' + s: get('line-log' + s) for s in species }
    if 'isotemp' in samples:                # --transit (rprs is only free in joint fits)
        out.update({'isotemp': get('isotemp'), 'log10(ctp)': np.log10(get('ctp'))}, **( {'rprs': get('rprs')} if 'rprs' in samples else {} ))
    else:
        out.update({ name: get(name) for name in ('Tref', 'log10P1', 'log10P2', 'log10P3', 'a1', 'a2') })
        pressures = np.logspace(-6, 2.6, 173)
        columns = [ out[name] for name in ('log10P1', 'log10P2', 'log10P3', 'Tref', 'a1', 'a2') ]
        T = np.array([ madhu_seager_2009(pressures, [-6., p1, p2, p3, -6.], t, [a1, a2], [0.5, 0.5]) for p1, p2, p3, t, a1, a2 in zip(*columns) ])
        for pressure in PRESSURES:
            out[f'T({pressure:g} bar)'] = np.array([ np.interp(np.log10(pressure), np.log10(pressures), t) for t in T ])
    out.update({'Kp': get('Kp'), 'dv': get('dv'), 'log10(linescale)': np.log10(get('linescale_IGRINS'))})
    x = { s: 10.**out['line-log' + s] for s in species }
    zero = np.zeros_like(out['Kp'])
    C = sum(( x.get(s, zero) for s in ('CO', 'CO2', 'CH4', 'HCN', '13C16O') ), zero)
    O = sum(( x.get(s, zero) for s in ('H2O', 'CO', 'CO2', 'CO2', '13C16O') ), zero)
    ## H: in H2 (0.5 of 0.585 of the rest), H2O, and CH4
    H = 2. * ( 1. - sum(x.values(), zero) ) * 0.5 / 0.585114 + 2. * x['H2O'] + 4. * x.get('CH4', zero)
    out['C/O'], out['[(C+O)/H]'] = C / O, np.log10(np.maximum(( C + O ) / H, 1e-30) / ( SOLAR_C + SOLAR_O ))
    return out


def summarize(res, args, out, injected_loglike=None):
    samples = derived(res.posteriors['posterior_samples'], args.species)
    truth = None if args.data == 'wasp77' else derived(truth_values(args), args.species)
    lines = [f'# {"parameter":<16s} {"injected":>10s} {"median":>10s} {"+1sigma":>10s} {"-1sigma":>10s} {"(med-inj)/sigma":>16s} {"99.7% below":>12s}']
    for name, values in samples.items():
        q16, q50, q84, q997 = np.percentile(values, [16, 50, 84, 99.7])
        injected, bias = 'nan', 'nan'
        if truth is not None and truth[name][0] != ABSENT:
            injected, bias = f'{truth[name][0]:.5g}', f'{( q50 - truth[name][0] ) / ( 0.5 * ( q84 - q16 ) ):.2f}'
        lines.append(f'{name.replace(" ", "_"):<18s} {injected:>10s} {q50:10.5g} {q84 - q50:10.3g} {q50 - q16:10.3g} {bias:>16s} {q997:12.5g}')
    lines.append(f'# lnZ = {res.posteriors.get("lnZ", np.nan):.3f}; {len(samples["Kp"])} samples')
    values = np.asarray(res.posteriors['posterior_samples'].get('loglike', np.nan), dtype=float)
    lines.append(f'# lnL: highest {np.max(values):.1f}, median {np.median(values):.1f}' + ( '' if injected_loglike is None else
                 f', injected values {injected_loglike:.1f}' ))
    print('\n'.join(lines))
    with open(os.path.join(out, 'recovery_summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


def plots(res, args):
    ## A problem here must not hide the finished retrieval
    try:
        import matplotlib
        matplotlib.use('Agg')
        from chatak import RetrievalPlots
        figures = RetrievalPlots(res, nsamples=100)
        figures.corner(save=True)
        if args.joint:
            figures.full_model(save=True)
        highres_plots(figures, args)
    except Exception as e:
        print(f'Plots not made: {e!r}')


def highres_plots(figures, args):
    """Velocity maps, trail, dependence on the time patterns, and noise test (chatak/highres_maps.py), and calibrated_errors.txt: the
    uncertainties of the retrieval, and multiplied by the factor of the noise test (the part that --noise-factor does not include)."""
    threads, q = max(args.nthreads, 4), figures.data.highres_parameters('IGRINS', figures.median_parameters)
    figures.velocity_map(nthreads=threads, save=True)
    for species in ('H2O', 'CO'):
        figures.velocity_map(species=species, Kp=q['Kp'] + np.arange(-96., 97., 8.), dv=q['dv'] + np.arange(-99., 100., 3.), nthreads=threads, save=True)
    figures.trail(save=True)
    figures.components(save=True)
    _, _, test = figures.noise_test(nthreads=threads, save=True, planets=[REAL_PLANET] if args.data == 'injection' and not args.transit else ())
    lines = [f'# scatter of the detections without a planet: {test["factor"]:.2f} +- {test["factor_error"]:.2f} (1 for independent pixels)'
             + ( '' if args.noise_factor == 1. else f'; {test["remaining"]:.2f} after the noise factor of the fit, {args.noise_factor:g}' ),
             f'# {"parameter":<16s} {"median":>10s} {"+1sigma":>10s} {"-1sigma":>10s} {"+calibrated":>12s} {"-calibrated":>12s}']
    if args.joint:
        lines.insert(1, '# (joint fit: the factor only applies to what the high-resolution data determine)')
    for name, values in derived(figures.posterior, args.species).items():
        q16, q50, q84 = np.percentile(values, [16, 50, 84])
        lines.append(f'{name.replace(" ", "_"):<18s} {q50:10.5g} {q84 - q50:10.3g} {q50 - q16:10.3g} {test["remaining"] * ( q84 - q50 ):12.3g} {test["remaining"] * ( q50 - q16 ):12.3g}')
    print('\n'.join(lines))
    with open(os.path.join(figures.pout, 'calibrated_errors.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


def plots_only(args, out, prefix):
    ## --plots: from the saved posterior samples, in the folder plots (the results of the retrieval are not changed)
    import matplotlib
    matplotlib.use('Agg')
    from chatak import RetrievalPlots
    posteriors, folder = os.path.join(out, 'retrieval', prefix + 'posteriors.pkl'), os.path.join(out, 'plots')
    if not os.path.exists(posteriors):
        sys.exit(f'No finished retrieval: {posteriors} does not exist.')
    if args.data != 'wasp77' and not os.path.exists(os.path.join(out, 'simulated.npz')):
        sys.exit(f'{out} has no simulated.npz (the simulated data of the retrieval).')
    args.gpu = False                # (only a few spectra)
    night, depth = make_night(args, out)
    data = setup(args, night, folder, args.resolution, args.likelihood, depth)
    shutil.copy(posteriors, folder)
    highres_plots(RetrievalPlots(data.fit(sampler=args.sampler), cache=False), args)


def compare():
    files = sorted(glob(os.path.join(HERE, 'Analysis', 'HighRes_*', 'recovery_summary.txt')))
    if not files:
        sys.exit('No finished retrievals (Analysis/HighRes_*/recovery_summary.txt).')
    table = { os.path.basename(os.path.dirname(path))[len('HighRes_'):]:
              { row[0].replace('_bar)', ' bar)'): row for row in ( line.split() for line in open(path) if not line.startswith('#') ) } for path in files }
    for name in dict.fromkeys(name for rows in table.values() for name in rows):
        print(f'\n{name}')
        for config, values in PUBLISHED.items():
            if name in values and any(config.startswith('wasp77') for config in table):
                print(f'  {config:<60s} {values[name][0]:10.5g} +{values[name][1]:g} -{values[name][2]:g}')
        for config, rows in table.items():
            if name in rows:
                _, injected, median, up, down, bias, limit = rows[name]
                print(f'  {config:<60s} {median:>10s} +{up} -{down}' + ( f'   (injected {injected}: {bias} sigma)' if injected != 'nan' else
                      f'   (99.7% below {limit})' if name.startswith('line-log') else '' ))


def main():
    args = parse_args()
    if args.compare:
        return compare()
    out = args.out or os.path.join(HERE, 'Analysis', ( 'HighResCheck_' if args.check else 'HighRes_' ) + tag(args))
    if args.plots and not os.path.isdir(out):
        sys.exit(f'No retrieval in {out}.')
    os.makedirs(out, exist_ok=True)
    if args.check:
        return check(args, out)
    prefix = {'dynamic_dynesty': '_dynesty_DNS_', 'dynesty': '_dynesty_NS_'}.get(args.sampler, args.sampler + '_')
    if args.plots:
        return plots_only(args, out, prefix)
    resume = os.path.exists(os.path.join(out, 'retrieval', prefix + '_checkpoint.pkl')) and not args.restart
    print(f'Configuration: {tag(args)}; output: {out}; nthreads: {args.nthreads}; resume: {resume}', flush=True)
    night, depth = make_night(args, out)
    print(night, flush=True)
    data = setup(args, night, os.path.join(out, 'retrieval'), args.resolution, args.likelihood, depth)
    t0 = time.time()
    res = data.fit(sampler=args.sampler, n_live_points=args.nlive, nthreads=args.nthreads if args.nthreads > 1 else None,
                   dynesty_save_states=True, checkpoint_every=10 * 60, dynesty_resume=resume, resume=resume,
                   **{ name: value for name, value in (('slices', args.slices), ('maxiter', args.maxiter)) if value is not None })
    print(f'Retrieval finished ({( time.time() - t0 ) / 3600.:.2f} h).')
    injected = None
    if args.data != 'wasp77':
        try:
            from chatak import model
            injected = loglike(model(data), truth_values(args))
        except Exception as e:
            print(f'Likelihood of the injected values not computed: {e!r}')
    summarize(res, args, out, injected)
    plots(res, args)


## The guard is required: multiprocessing workers re-import this script.
if __name__ == '__main__':
    main()
