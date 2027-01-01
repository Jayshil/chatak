"""Diagnostics of high-resolution data with a given planet spectrum (stage 7 of Notes/high_resolution_retrieval_notes.md): is the
planet there, at the right velocity, and is the noise as the likelihood assumes? No fits. All functions take a HighResModel (hr) and
the spectrum of the planet as HighResModel.loglike does; the figures are in plots.py (plot_velocity_map, plot_trail,
plot_components, plot_noise_test, and the RetrievalPlots methods that use them).

With the filtered data f, the processed model G and q = N / chi2(0) of each spectrum (order, exposure), the likelihood of a line
scale alpha is close to  lnL = alpha X - alpha^2 Y / 2,   X = sum q f G / sigma^2,   Y = sum q G^2 / sigma^2.  Therefore
    best line scale   X / Y  +-  Y^-1/2
    detection         X / sqrt(Y): the best line scale in units of its uncertainty (its sign included). Its square is twice the
                      highest lnL. Without a planet, it is 0 +- 1 IF the noise of the pixels is independent.
The detections and uncertainties here are always for independent pixels (without highres_settings['noise_factor'], which only changes lnL).
"""
import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .highres_model import HighResModel


def _statistics(hr, cross, power):
    ## (X, Y) of the module docstring, from the sums of each spectrum
    q = hr.n_pixels[:, None] / hr.chi2_null
    return float(np.sum(q * cross)), float(np.sum(q * power))


def _detection(X, Y):
    return np.divide(X, np.sqrt(Y), out=np.zeros(np.shape(X)), where=np.asarray(Y) > 0)


def _tracks(hr, wavelength, spectrum, Kp, dv, vrot, sigwind, star_flux, nthreads, wf=None):
    ## HighResModel.sums at many pairs (Kp, dv), with one broadening of the spectrum. wf: other data (sum of wf * G)
    hr.check_wavelength(wavelength, Kp=(np.min(Kp), np.max(Kp)), dv=(np.min(dv), np.max(dv)), vrot=vrot, sigwind=sigwind)
    broadened = hr._prepare(wavelength, spectrum, Kp[0], dv[0], vrot, sigwind, star_flux)[:3]
    one = lambda i: hr._sums_at(*broadened, hr._shift(hr.data.velocity(Kp[i], dv[i])), wf=wf)
    with ThreadPoolExecutor(max(int(nthreads), 1)) as pool:
        return list(pool.map(one, range(len(Kp))))


def velocity_map(hr, wavelength, spectrum, Kp, dv, vrot=0., sigwind=0., linescale=1., star_flux=None, nthreads=4):
    """Detection of the planet at all pairs of the velocities Kp and dv (arrays, km/s). Each point is processed like a likelihood
    in a fit, so the signal that the filter removes is taken into account.

    Returns a dict: Kp, dv; and arrays (Kp, dv): detection (see the module docstring), scale and scale_error (best line scale),
    loglike (log-likelihood with the given linescale)."""
    if hr.backend == 'numpy':
        raise ImportError('Maps need the numba package (they are thousands of likelihoods).')
    Kp, dv = np.atleast_1d(np.asarray(Kp, dtype=float)), np.atleast_1d(np.asarray(dv, dtype=float))
    a, b = ( x.ravel() for x in np.meshgrid(Kp, dv, indexing='ij') )
    sums = _tracks(hr, wavelength, spectrum, a, b, vrot, sigwind, star_flux, nthreads)
    shape = ( Kp.size, dv.size )
    X, Y = ( np.array(x).reshape(shape) for x in zip(*( _statistics(hr, *s) for s in sums )) )
    return {'Kp': Kp, 'dv': dv, 'detection': _detection(X, Y), 'scale': X / Y, 'scale_error': Y**-0.5,
            'loglike': np.array([ np.sum(hr.loglike_from_sums(*s, linescale)) for s in sums ]).reshape(shape)}


def peak(result):
    """(Kp, dv, detection) of the highest point of a velocity_map."""
    i, j = np.unravel_index(np.argmax(result['detection']), result['detection'].shape)
    return float(result['Kp'][i]), float(result['dv'][j]), float(result['detection'][i, j])


def trail(hr, wavelength, spectrum, velocity, vrot=0., sigwind=0., star_flux=None):
    """Cross-correlation of each exposure with the planet spectrum at the velocities (array, km/s) relative to the star, i.e.,
    without v_sys and v_bary: the planet is at Kp sin(2 pi phase) + dv.

    Returns a dict: velocity, phase; detection (exposures, velocities): each exposure in units of its noise; X and Y: the sums of the module
    docstring for each exposure. Along the track of a planet, the sum of X over the exposures is nearly the X of velocity_map (within
    ~1%: exactly for exposures with equal noise and weights). Y is that before the time filter, which acts on all exposures together
    and removes a part of the planet: the detection in the sum of the exposures (coadd) is therefore lower than in the map."""
    if hr.backend == 'numpy':
        raise ImportError('Trails need the numba package.')
    velocity = np.asarray(velocity, dtype=float)
    hr.check_wavelength(wavelength, Kp=0., dv=(velocity.min(), velocity.max()), vrot=vrot, sigwind=sigwind)
    broadened = hr._prepare(wavelength, spectrum, 0., velocity[0], vrot, sigwind, star_flux)[:3]
    q = hr.n_pixels[:, None] / hr.chi2_null
    X, Y = np.empty(( hr.data.n_exposures, velocity.size )), np.empty(( hr.data.n_exposures, velocity.size ))
    for i, v in enumerate(velocity):
        cross, power = hr._sums_at(*broadened, hr._shift(hr.data.velocity(0., v)), time_filter=False)
        X[:, i], Y[:, i] = np.sum(q * cross, axis=0), np.sum(q * power, axis=0)
    return {'velocity': velocity, 'phase': np.copy(hr.data.phase), 'detection': _detection(X, Y), 'X': X, 'Y': Y}


def coadd(result, Kp, velocity):
    """Sum of the exposures of a trail in the rest frame of a planet with this Kp: detection at the velocities (km/s) relative to
    Kp sin(2 pi phase), so that the planet is at dv. NaN where the trail does not cover all exposures."""
    shift = Kp * np.sin(2. * np.pi * result['phase'])
    X, Y = ( np.sum([ np.interp(velocity + s, result['velocity'], row, left=np.nan, right=np.nan) for s, row in zip(shift, result[key]) ], axis=0)
             for key in ('X', 'Y') )
    return X / np.sqrt(Y)


def component_scan(night, wavelength, spectrum, Kp, dv=0., n_components=range(1, 13), vrot=0., sigwind=0., linescale=1., star_flux=None,
                   **settings):
    """The planet for different numbers of time patterns removed by the filter (night: HighResData after filter(); its other filter
    settings are kept, and it is not changed). settings: those of HighResModel.

    Returns a dict of arrays: n_components; detection; expected: the detection that the model with this linescale would give on
    average; both for the noise before the filter, which removes 1 / (number of exposures) of it with each pattern (the likelihood and
    velocity_map do not correct for this: a few per cent); scale, scale_error; loglike (with this linescale; not comparable between numbers of components, because the data differ).

    Choose the number with 'expected' (or with injected planets), not with the highest detection: this would select favourable noise."""
    night._need_filter()
    filters = dict(night.filter_settings)
    if filters['method'] == 'basis':
        raise ValueError("The number of components cannot be changed for a filter with given patterns (method='basis').")
    rows = []
    for n in n_components:
        data = copy.copy(night)
        data.filter(**{**filters, 'n_components': int(n)})
        hr = HighResModel(data, **settings)
        sums = hr.sums(wavelength, spectrum, Kp, dv, vrot, sigwind, star_flux)
        ## The noise that the filter removed: without this, each pattern would seem to improve the data by a fraction 1 / (2 exposures)
        kept = np.array([ 1. - np.sum(left * right.T, axis=1) for left, right in zip(data._left, data._right) ])
        q = hr.n_pixels[:, None] * kept / hr.chi2_null
        X, Y = np.sum(q * sums[0]), np.sum(q * sums[1])
        rows.append(( int(n), X / np.sqrt(Y), linescale * np.sqrt(Y), X / Y, Y**-0.5, np.sum(hr.loglike_from_sums(*sums, linescale)) ))
    return dict(zip(( 'n_components', 'detection', 'expected', 'scale', 'scale_error', 'loglike' ), map(np.array, zip(*rows))))


def noise_tracks(hr, Kp, n=200, dv_range=100., avoid=20., seed=0, planets=()):
    """n random velocity pairs (Kp, dv) of planets similar to the one with this Kp (0.7 to 1.3 times it, both signs), whose
    velocities stay at least `avoid` km/s away from those of the star and the tellurics in all exposures; also from those of
    other planet signals in the data: planets, a list of (Kp, dv), e.g. the real planet if a simulated one was added."""
    rng, out = np.random.default_rng(seed), []
    phase, star = np.sin(2. * np.pi * hr.data.phase), hr.data.v_sys + hr.data.v_bary
    for _ in range(1000 * n):
        a, b = rng.choice([-1., 1.]) * rng.uniform(0.7, 1.3) * Kp, rng.uniform(-dv_range, dv_range)
        v = a * phase + b
        others = [ np.min(np.abs(v - k * phase - d)) for k, d in planets ]
        if min([np.min(np.abs(v)), np.min(np.abs(v + star))] + others) >= avoid:
            out.append(( a, b ))
            if len(out) == n:
                break
    if len(out) < n:
        raise ValueError(f'Only {len(out)} of {n} velocity pairs are {avoid:g} km/s away from the star and the tellurics: use a smaller '
                         '`avoid`, or a larger `dv_range`.')
    return tuple(np.array(out).T)


def noise_test(hr, wavelength, spectrum, Kp, dv=0., vrot=0., sigwind=0., linescale=None, star_flux=None, tracks=None, nthreads=4, **kwargs):
    """How much larger is the noise than the likelihood assumes? The planet (Kp, dv, linescale; None: its best line scale) is subtracted
    from the filtered data, and the same spectrum is searched at velocities without a planet (tracks: (Kp, dv) arrays; default:
    noise_tracks(hr, Kp, **kwargs)).

    Returns a dict: factor: the scatter of the detections there. It is 1 if the pixels are independent; correlated noise and
    residuals of the star and the tellurics make it larger, and the uncertainties of a fit with noise_factor = 1 are too small by about this factor;
    remaining: factor / sqrt(noise_factor of hr), the same for the fit with hr's settings;
    factor_error; mean; detections and tracks; correlation: of the residuals of neighbouring pixels (1, 2, ... pixels apart)."""
    if hr.backend == 'numpy':
        raise ImportError('The noise test needs the numba package.')
    if tracks is None:
        tracks = noise_tracks(hr, Kp, **kwargs)
    G = hr.data.process(hr.planet(wavelength, spectrum, Kp, dv, vrot, sigwind, star_flux))
    if linescale is None:
        X, Y = _statistics(hr, *hr.sums(wavelength, spectrum, Kp, dv, vrot, sigwind, star_flux))
        linescale = X / Y
    residuals = hr.data.filtered - linescale * G
    packed = hr._pack(residuals)
    sums = _tracks(hr, wavelength, spectrum, *tracks, vrot, sigwind, star_flux, nthreads, wf=hr._w * packed if hr._weighted else packed)
    detection = _detection(*map(np.array, zip(*( _statistics(hr, *s) for s in sums ))))

    ## Correlation of the pixels, each spectrum with the same weight
    correlation, z = [], np.zeros(residuals.shape)
    for k, good in enumerate(hr.data.good):
        if np.any(good):
            r = residuals[k][:, good] if hr.data.flux_err is None else residuals[k][:, good] / hr.data.flux_err[k][:, good]
            z[k][:, good] = r / np.sqrt(np.mean(r**2, axis=1))[:, None]
    for lag in range(1, 11):
        pairs = hr.data.good[:, lag:] & hr.data.good[:, :-lag]
        correlation.append(np.sum(z[:, :, lag:] * z[:, :, :-lag] * pairs[:, None]) / ( np.sum(pairs) * hr.data.n_exposures ))
    factor = float(np.sqrt(np.mean(detection**2)))
    return {'factor': factor, 'remaining': factor / np.sqrt(hr.settings['noise_factor']), 'factor_error': factor / np.sqrt(2. * detection.size), 'mean': float(np.mean(detection)), 'detection': detection,
            'Kp': tracks[0], 'dv': tracks[1], 'correlation': np.array(correlation), 'linescale': float(linescale)}
