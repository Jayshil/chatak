"""Model and cross-correlation likelihood of ground-based high-resolution data (stage 3 of
Notes/high_resolution_retrieval_notes.md; the data container is highres.HighResData).

From a planet spectrum on the model's wavelengths to the likelihood of one night:

1. Broadening, in velocity: the rotation profile (Gray 2005; vrot) and a Gaussian with sigma^2 = sigma_inst^2 + sigwind^2,
   sigma_inst = c / (2 sqrt(2 ln 2) R).
2. Doppler shift: exposure j sees the spectrum at the wavelengths lambda / (1 + v_j / c), with
   v_j = Kp sin(2 pi phase_j) + v_sys + v_bary_j + dv.
3. Relative planet signal in the observatory frame:
       transmission   p_ji = -W_j depth(lambda_i / (1 + v_j / c)),                          W_j: transit weight
       occultations   p_ji = A_j Fp(lambda_i / (1 + v_j / c)) / Fs(lambda_i / (1 + v_star,j / c)),   A_j: phase function,
   where the stellar flux Fs has the instrument's resolution and the star's velocity, v_star,j = v_sys + v_bary_j.
4. The same processing as the data: G = HighResData.process(p). It also removes the level of p in each spectrum, so only the
   lines count.
5. The likelihood of each spectrum (order, exposure) of N pixels, with the noise scale eliminated and the line scale alpha:
       lnL = -N/2 ln[ chi2(alpha) / chi2(0) ],     chi2(alpha) = sum_i (f_i - alpha G_i)^2 / sigma_i^2
   (Gibson et al. 2020). Without uncertainties (sigma_i = 1) this is the likelihood of Brogi & Line (2019). The spectra add
   up; lnL = 0 for a planet without lines.

HighResModel has two implementations of these steps: 'numpy' (short, the reference) and 'numba' (fast, the default).
"""
import warnings

import numpy as np

from . import crosscorr

try:
    import numba
except ImportError:
    numba = None

C_KMS = 299792.458
FWHM_TO_SIGMA = 1. / ( 2. * np.sqrt(2. * np.log(2.)) )

## Broadening kernel: extent (standard deviations of the Gaussian) and step of its table
TRUNCATE = 5.
_TABLE_STEP = 0.01
## Step of the uniform velocity grid of the broadened spectrum (in sigma_inst), interpolated with cubic polynomials
_GRID_STEP = 0.25

## Model resolving power below which chatak warns, relative to that of the instrument
MIN_OVERSAMPLING = 4.

HIGHRES_DEFAULTS = {
    'phase_function': 'default',    # occultations: A_j; 'dayside', None (1), a function of phase, or one value per exposure.
                                    # 'default': 'dayside', or None with BeAR's likelihood (code='bear-native')
    'limb_darkening': 0.,           # linear limb darkening coefficient of the rotation profile
    'star_smoothing': None,         # occultations: extra Gaussian smoothing (sigma, km/s) of the stellar flux; None: 0, or
                                    # BEAR_STAR_SMOOTHING with BeAR's likelihood
    'noise_factor': 1.,             # f: lnL is divided by it, so the uncertainties are about sqrt(f) times larger. For noise that
                                    # is correlated between pixels, which the likelihood takes as independent (1: independent)
}

## Default star_smoothing (km/s) of occultations with BeAR's likelihood (code='bear-native'), which does not shift the stellar lines to
## the velocity of the star. Sharp lines at the wrong velocity leave a signal that favours much too hot planets (see
## Notes/high_resolution_retrieval_notes.md, 8f). The value is that of BeAR's example: 200 grid points at R = 250,000.
BEAR_STAR_SMOOTHING = 240.

## BeAR's likelihood leaves the level of the planet signal in the model. The time filter removes it only if the weights of the exposures
## (phase function, transit weight) are constant: larger relative changes than this are an error (transits) or give a warning (eclipses).
BEAR_MAX_WEIGHT_CHANGE = 1e-3

## Priors of the high-resolution model with their defaults (None: needed). Each can have instrument suffixes (dv_IGRINS).
PARAMETERS = {'Kp': None, 'dv': 0., 'vrot': 0., 'sigwind': 0., crosscorr.LINE_SCALE: 1.}


def dayside_phase_function(phase):
    """Relative dayside flux [ (1 - cos 2 pi phase) / 2 ]^2: 1 at the eclipse, 1/4 at quadrature (Herman et al. 2022;
    Pelletier et al. 2025; the one BeAR uses)."""
    return ( 0.5 * ( 1. - np.cos(2. * np.pi * np.asarray(phase, dtype=float)) ) )**2


# ---------------------------------------------------------------------------------------------------- settings and priors
def _check_settings(settings, where):
    unknown = set(settings) - set(HIGHRES_DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown highres_settings {sorted(unknown)}{where}; available: {sorted(HIGHRES_DEFAULTS)}.')
    out = {**HIGHRES_DEFAULTS, **settings}
    if not 0. <= out['limb_darkening'] <= 1.:
        raise ValueError(f"highres_settings['limb_darkening'] must be between 0 and 1, not {out['limb_darkening']}{where}.")
    if out['star_smoothing'] is not None and not out['star_smoothing'] >= 0.:
        raise ValueError(f"highres_settings['star_smoothing'] must be >= 0 (km/s) or None{where}.")
    factor = out['noise_factor']
    if isinstance(factor, (bool, str)) or not np.isscalar(factor) or not ( np.isfinite(factor) and factor > 0. ):
        raise ValueError(f"highres_settings['noise_factor'] must be a positive number, not {factor!r}{where}.")
    out['noise_factor'] = float(factor)
    if isinstance(out['phase_function'], str) and out['phase_function'] not in ('default', 'dayside'):
        raise ValueError(f"highres_settings['phase_function'] must be 'dayside', None, a function, or one value per exposure, "
                         f"not {out['phase_function']!r}{where}.")
    return out


def normalize_settings(settings, instruments):
    """{ins: settings} with the defaults filled in, from one dict of settings for all instruments, or {ins: dict}."""
    settings = {} if settings is None else settings
    if not isinstance(settings, dict):
        raise TypeError('highres_settings must be a dict of settings, or {instrument: dict of settings}.')
    if settings and all(isinstance(value, dict) for value in settings.values()):
        unknown = set(settings) - set(instruments)
        if unknown:
            raise ValueError(f'highres_settings has unknown instrument keys: {", ".join(sorted(map(str, unknown)))}.')
        return { ins: _check_settings(settings.get(ins, {}), f' (instrument {ins})') for ins in instruments }
    return { ins: _check_settings(settings, '') for ins in instruments }


def parameter_names(priors, instruments):
    """{ins: {parameter: name of its prior}} for the parameters of the high-resolution model that have a prior."""
    names = { ins: {} for ins in instruments }
    for pri in priors:
        base, *suffix = pri.split('_')
        if base not in PARAMETERS:
            continue
        for ins in instruments:
            if not suffix or ins in suffix:
                if base in names[ins]:
                    raise ValueError(f'Both {names[ins][base]} and {pri} apply to the high-resolution data {ins}.')
                names[ins][base] = pri
    for ins in instruments:
        missing = [name for name, default in PARAMETERS.items() if default is None and name not in names[ins]]
        if missing:
            raise ValueError(f'The high-resolution data {ins} need the prior(s) {", ".join(missing)}.')
    return names


# ---------------------------------------------------------------------------------------------------- broadening
def broadening_kernel(sigma, vrot=0., limb_darkening=0.):
    """Broadening profile (not normalised) at the velocities step * (0, 1, 2, ...), up to TRUNCATE sigma beyond vrot; it is
    symmetric. The rotation profile 2 (1 - e) sqrt(1 - x^2) + pi e (1 - x^2) / 2, x = v / vrot (Gray 2005, Eq. 18.14),
    convolved with a Gaussian. Returns (values, step)."""
    vrot = abs(float(vrot))
    step = _TABLE_STEP * sigma
    v = step * np.arange(int(np.ceil(( vrot + TRUNCATE * sigma ) / step)) + 2)
    if vrot == 0.:
        return np.exp(-0.5 * ( v / sigma )**2), step
    ## x = sin(angle) makes the integrand smooth and zero at both ends: the midpoint rule converges very fast
    n = 32 + int(8. * vrot / sigma)
    angle = ( np.arange(n) + 0.5 ) * np.pi / n - 0.5 * np.pi
    cosine = np.cos(angle)
    weights = ( 2. * ( 1. - limb_darkening ) * cosine + 0.5 * np.pi * limb_darkening * cosine**2 ) * cosine
    return np.exp(-0.5 * ( ( v[:, None] - vrot * np.sin(angle) ) / sigma )**2).dot(weights) / np.sum(weights), step


def _trapezoid(x):
    weights = np.zeros(x.size)
    weights[:-1] += 0.5 * np.diff(x)
    weights[1:] += 0.5 * np.diff(x)
    return weights


def _convolve_numpy(x, weights, spectrum, start, step, n, kernel, kernel_step):
    out, reach = np.empty(n), ( kernel.size - 2 ) * kernel_step
    for first in range(0, n, 20000):
        centres = start + step * np.arange(first, min(first + 20000, n))
        lo, hi = np.searchsorted(x, centres - reach, side='right'), np.searchsorted(x, centres + reach, side='left')
        number = hi - lo
        ends = np.cumsum(number)
        j = np.arange(ends[-1]) - np.repeat(ends - number - lo, number)
        k = np.interp(np.abs(x[j] - np.repeat(centres, number)), kernel_step * np.arange(kernel.size), kernel) * weights[j]
        out[first:first + centres.size] = np.add.reduceat(k * spectrum[j], ends - number) / np.add.reduceat(k, ends - number)
    return out


def _interpolate_numpy(x, start, step, spectrum):
    ## Cubic (4-point Lagrange) interpolation on the uniform grid
    u = ( x - start ) / step
    i = np.floor(u).astype(int)
    t = u - i
    return ( -t * ( t - 1. ) * ( t - 2. ) / 6. * spectrum[i - 1] + ( t + 1. ) * ( t - 1. ) * ( t - 2. ) / 2. * spectrum[i]
             - ( t + 1. ) * t * ( t - 2. ) / 2. * spectrum[i + 1] + ( t + 1. ) * t * ( t - 1. ) / 6. * spectrum[i + 2] )


def _convolve_loop(x, weights, spectrum, start, step, n, kernel, kernel_step):
    ## The same as _convolve_numpy
    out, reach, inverse = np.empty(n), ( kernel.size - 2 ) * kernel_step, 1. / kernel_step
    lo = 0
    for i in range(n):
        centre = start + step * i
        while x[lo] <= centre - reach:
            lo += 1
        total, norm, j = 0., 0., lo
        while j < x.size and x[j] < centre + reach:
            u = abs(x[j] - centre) * inverse
            k = int(u)
            value = ( kernel[k] + ( u - k ) * ( kernel[k + 1] - kernel[k] ) ) * weights[j]
            total += value * spectrum[j]
            norm += value
            j += 1
        out[i] = total / norm
    return out


def _sums_loop(spectrum, start, step, shifts, x, offsets, template, background, level_norm, wf, w, weighted, left,
               right, ncomp, poly, inverse):
    ## For each order and exposure: sum(w f G) and sum(w G^2), with G the model after the processing of the data (the numpy
    ## version is HighResModel._sums_numpy). X = template * shifted spectrum; X -= its level (level_norm: 1 / sum(background^2),
    ## or 0 to keep it); X -= left (right X); and the polynomial of each row is removed through the sums:
    ## sum(w G^2) = sum(w X^2) - r^T inverse r, r = sum(w X poly); f has no such polynomial.
    norders, nexp, npoly, inv = offsets.size - 1, shifts.size, poly.shape[1], 1. / step
    cross, power, r = np.zeros((norders, nexp)), np.zeros((norders, nexp)), np.empty(npoly)
    ## Cubic (4-point Lagrange) interpolation: polynomial coefficients for each cell of the grid
    cubic = np.zeros((spectrum.size, 4))
    for i in range(1, spectrum.size - 2):
        a, b, c, d = spectrum[i - 1], spectrum[i], spectrum[i + 1], spectrum[i + 2]
        cubic[i, 0], cubic[i, 1] = b, c - a / 3. - 0.5 * b - d / 6.
        cubic[i, 2], cubic[i, 3] = 0.5 * ( a + c ) - b, ( d - a ) / 6. + 0.5 * ( b - c )
    for k in range(norders):
        first, last = offsets[k], offsets[k + 1]
        n, nq = last - first, ncomp[k]
        if n == 0:
            continue
        X, xk, polynomials = np.empty((nexp, n)), x[first:last], poly[first:last]
        for j in range(nexp):
            origin, row, out = start + shifts[j], template[j, first:last], X[j]
            for i in range(n):
                u = ( xk[i] - origin ) * inv
                m = np.uintp(u)
                t = u - np.float64(m)
                out[i] = row[i] * ( cubic[m, 0] + t * ( cubic[m, 1] + t * ( cubic[m, 2] + t * cubic[m, 3] ) ) )
            if level_norm[k, j] > 0.:
                S, level = background[j, first:last], 0.
                for i in range(n):
                    level += S[i] * out[i]
                level *= level_norm[k, j]
                for i in range(n):
                    out[i] -= level * S[i]
        coefficients = np.dot(np.ascontiguousarray(right[k, :nq]), X)
        X -= np.dot(np.ascontiguousarray(left[k, :, :nq]), coefficients)
        for j in range(nexp):
            row, data, fg, gg = X[j], wf[j, first:last], 0., 0.
            r[:] = 0.
            if weighted:
                weights = w[j, first:last]
                for i in range(n):
                    fg += data[i] * row[i]
                    gg += weights[i] * row[i]**2
                for q in range(npoly):
                    value = 0.
                    for i in range(n):
                        value += weights[i] * row[i] * polynomials[i, q]
                    r[q] = value
            else:
                for i in range(n):
                    fg += data[i] * row[i]
                    gg += row[i]**2
                for q in range(npoly):
                    value = 0.
                    for i in range(n):
                        value += row[i] * polynomials[i, q]
                    r[q] = value
            for q in range(npoly):
                for p in range(npoly):
                    gg -= r[q] * inverse[k, j, q, p] * r[p]
            cross[k, j], power[k, j] = fg, max(gg, 0.)
    return cross, power


if numba is not None:
    _jit = numba.njit(cache=True, nogil=True, fastmath={'reassoc', 'contract', 'nsz', 'arcp'})
    _convolve_loop, _sums_loop = _jit(_convolve_loop), _jit(_sums_loop)


# ---------------------------------------------------------------------------------------------------- the model of one night
class HighResModel(object):
    """Model and likelihood of one HighResData object, after its filter() (see the module docstring).

    data        HighResData with a filter; it is not changed, and has to stay as it is
    backend     'numba' (default, if installed) or 'numpy'
    settings    phase_function, limb_darkening, star_smoothing, noise_factor: see HIGHRES_DEFAULTS

    The planet spectrum is given as wavelength (micron, vacuum, ascending; any spacing) and spectrum (ppm, not convolved): the
    transit depth, or Fp/Fs with star_flux, the stellar flux at the same wavelengths (any unit)."""

    def __init__(self, data, backend=None, name='', **settings):
        data._need_filter()
        self.data, self.name = data, name or data.name
        self.settings = _check_settings(settings, f' (instrument {self.name})' if self.name else '')
        if backend not in (None, 'numba', 'numpy'):
            raise ValueError(f"backend must be 'numba' or 'numpy', not {backend!r}.")
        if backend != 'numpy' and numba is None:
            if backend == 'numba':
                raise ImportError("backend='numba' needs the numba package.")
            warnings.warn('numba is not installed: the high-resolution likelihood uses numpy, which is several times slower.')
        self.backend = backend or ( 'numpy' if numba is None else 'numba' )
        self.sigma_inst = C_KMS / data.resolving_power * FWHM_TO_SIGMA
        self.transmission = data.mode == 'transmission'
        if isinstance(self.settings['phase_function'], str):
            self.settings['phase_function'] = 'dayside'
        self.weight = data.transit_weight if self.transmission else self._phase_weight(self.settings['phase_function'])

        ## The used pixels of all orders, one after the other
        nexp, norders = data.n_exposures, data.n_orders
        self._good = [np.where(good)[0] for good in data.good]
        self._offsets = np.concatenate([[0], np.cumsum([i.size for i in self._good])]).astype(np.int64)
        ## (C order: the fast loops run over the pixels of one exposure)
        pack = self._pack
        self._x = C_KMS * np.log(pack(data.wavelength))
        self._background, f = pack(data.background), pack(data.filtered)
        self._weighted = data.flux_err is not None
        self._w = pack(data.flux_err)**-2 if self._weighted else np.ones((1, 1))
        self._wf = self._w * f if self._weighted else f
        self.n_pixels = np.diff(self._offsets)                          # used pixels of each order
        first = self._offsets[:-1]
        self._used = self.n_pixels > 0
        self.chi2_null = np.ones(( norders, nexp ))
        self.chi2_null[self._used] = np.add.reduceat(self._wf * f, first[self._used], axis=1).T
        if np.any(self.chi2_null <= 0):
            raise ValueError('Some filtered spectra are zero: use fewer components, or leave out these exposures.')

        ## The time filter and the polynomials of the rows
        degree = data.filter_settings['row_degree']
        self._ncomp = np.array([u.shape[1] for u in data._left], dtype=np.int64)
        self._left = np.zeros(( norders, nexp, self._ncomp.max() ))
        self._right = np.zeros(( norders, self._ncomp.max(), nexp ))
        self._poly = np.empty(( self._x.size, degree + 1 ))
        self._inverse = np.zeros(( norders, nexp, degree + 1, degree + 1 ))
        for k, good in enumerate(self._good):
            self._left[k, :, :self._ncomp[k]], self._right[k, :self._ncomp[k]] = data._left[k], data._right[k]
            if good.size:
                part = slice(self._offsets[k], self._offsets[k + 1])
                B = np.polynomial.legendre.legvander(np.linspace(-1., 1., data.good.shape[1]), degree)[good]
                self._poly[part] = B
                w = self._w[:, part] if self._weighted else np.ones(( nexp, good.size ))
                self._inverse[k] = np.linalg.inv(np.einsum('jp,pa,pb->jab', w, B, B, optimize=True))
        self._level_norm = np.zeros(( norders, nexp ))
        if data.filter_settings.get('remove_level', True):
            self._level_norm[self._used] = 1. / np.add.reduceat(self._background**2, first[self._used], axis=1).T
        self._template = None if not self.transmission else -1e-6 * self.weight[:, None] * self._background
        self._star = None
        self._checked_size = None

    def _pack(self, values):
        ## The used pixels of all orders of an array (orders, ..., pixels), one after the other
        return np.ascontiguousarray(np.concatenate([values[k][..., i] for k, i in enumerate(self._good)], axis=-1))

    def _phase_weight(self, function):
        phase = self.data.phase
        if function is None:
            return np.ones(phase.size)
        if isinstance(function, str):
            return dayside_phase_function(phase)
        weight = np.asarray(function(phase) if callable(function) else function, dtype=float)
        if weight.shape != phase.shape or not np.all(np.isfinite(weight)):
            raise ValueError(f"highres_settings['phase_function'] must give one finite value for each of the {phase.size} "
                             'exposures.')
        return weight

    # ------------------------------------------------------------------------------------------------ wavelengths
    def wavelength_range(self, Kp, dv=0., vrot=0., sigwind=0.):
        """Wavelengths (min, max; micron) that the planet spectrum must cover. The arguments can be ranges, e.g. of priors:
        Kp=(100, 250)."""
        phase = np.sin(2. * np.pi * self.data.phase)
        star = self.data.v_sys + self.data.v_bary
        v = np.concatenate([a * phase + star + b for a in np.atleast_1d(Kp) for b in np.atleast_1d(dv)] + [star])
        sigma = np.hypot(self.sigma_inst, np.max(np.abs(sigwind)))
        ## The star is smoothed more than the planet with star_smoothing, but that kernel may be cut at the edges
        margin = TRUNCATE * sigma + np.max(np.abs(vrot)) + 4. * _GRID_STEP * self.sigma_inst
        return ( np.exp(( self._x.min() - C_KMS * np.log1p(v.max() / C_KMS) - margin ) / C_KMS),
                 np.exp(( self._x.max() - C_KMS * np.log1p(v.min() / C_KMS) + margin ) / C_KMS) )

    def check_wavelength(self, wavelength, **parameters):
        """Raises an error if the wavelengths of a model do not cover the data; warns if its resolving power is too low."""
        lo, hi = self.wavelength_range(**parameters)
        if wavelength[0] > lo * ( 1. + 1e-9 ) or wavelength[-1] < hi * ( 1. - 1e-9 ):
            raise ValueError(f'The model spectrum covers {wavelength[0]:.5f}-{wavelength[-1]:.5f} micron, but the '
                             f'high-resolution data {self.name} need {lo:.5f}-{hi:.5f} micron (with the Doppler shifts and '
                             'the broadening).')
        if self._checked_size == wavelength.size:
            return                          # (only once for each model grid)
        self._checked_size = wavelength.size
        inside = ( wavelength >= lo ) & ( wavelength <= hi )
        resolution = 1. / np.median(np.diff(np.log(wavelength[inside])))
        if resolution < MIN_OVERSAMPLING * self.data.resolving_power * 0.99:
            warnings.warn(f'The model spectrum has R = {resolution:.0f}, which is less than {MIN_OVERSAMPLING:g} times that of '
                          f'the high-resolution data {self.name} ({self.data.resolving_power:g}): its lines are not '
                          'well sampled. Use a higher resolution.')

    # ------------------------------------------------------------------------------------------------ spectra
    def _uniform(self, wavelength, spectrum, sigma, vrot=0.):
        ## Broadened spectrum on a uniform velocity grid: (values, start, step), velocities x = c ln(wavelength)
        x = C_KMS * np.log(np.asarray(wavelength, dtype=float))
        step = _GRID_STEP * self.sigma_inst
        n = int(( x[-1] - x[0] ) / step) + 1
        kernel = broadening_kernel(sigma, vrot, self.settings['limb_darkening'])
        convolve = _convolve_loop if self.backend == 'numba' else _convolve_numpy
        return convolve(x, _trapezoid(x), np.ascontiguousarray(spectrum, dtype=float), x[0], step, n, *kernel), x[0], step

    def broaden(self, wavelength, spectrum, vrot=0., sigwind=0., star_flux=None):
        """Planet spectrum (ppm) broadened by the instrument, the rotation, and the winds, in the planet's rest frame.
        Returns (wavelength, spectrum) on a uniform grid in velocity. Fp/Fs is the ratio of the two broadened fluxes."""
        sigma = np.hypot(self.sigma_inst, sigwind)
        flux = 1. if star_flux is None else np.asarray(star_flux, dtype=float)
        out, start, step = self._uniform(wavelength, np.asarray(spectrum, dtype=float) * flux, sigma, vrot)
        if star_flux is not None:
            out = out / self._uniform(wavelength, flux, self.sigma_inst)[0]
        return np.exp(( start + step * np.arange(out.size) ) / C_KMS), out

    def _shift(self, v):
        return C_KMS * np.log1p(np.asarray(v) / C_KMS)

    def _set_star(self, wavelength, star_flux):
        ## Occultations: stellar flux at the pixels of each exposure, at the velocity of the star; kept while it is the same
        star_flux = np.asarray(star_flux, dtype=float)
        if self._star is not None and np.array_equal(self._star[1], star_flux) and np.array_equal(self._star[0], wavelength):
            return
        sigma = np.hypot(self.sigma_inst, self.settings['star_smoothing'] or 0.)
        flux, start, step = self._uniform(wavelength, star_flux, sigma)
        star = np.array([_interpolate_numpy(self._x - shift, start, step, flux)
                         for shift in self._shift(self.data.v_sys + self.data.v_bary)])
        self._star = ( np.copy(wavelength), np.copy(star_flux), star )
        self._template = np.ascontiguousarray(1e-6 * self.weight[:, None] * self._background / star)

    def _prepare(self, wavelength, spectrum, Kp, dv, vrot, sigwind, star_flux):
        ## (broadened planet spectrum (times the stellar flux), start, step, shifts), and sets the template
        if self.transmission == ( star_flux is not None ):
            raise ValueError('star_flux is needed for occultations, and is not used for transmission.')
        self.check_wavelength(wavelength, Kp=Kp, dv=dv, vrot=vrot, sigwind=sigwind)
        spectrum = np.asarray(spectrum, dtype=float)
        if not self.transmission:
            self._set_star(wavelength, star_flux)
            spectrum = spectrum * star_flux
        flux, start, step = self._uniform(wavelength, spectrum, np.hypot(self.sigma_inst, sigwind), vrot)
        return flux, start, step, self._shift(self.data.velocity(Kp, dv))

    def planet(self, wavelength, spectrum, Kp, dv=0., vrot=0., sigwind=0., star_flux=None):
        """Relative planet signal p (orders, exposures, pixels) in the observatory frame; 0 at pixels that are not used."""
        flux, start, step, shifts = self._prepare(wavelength, spectrum, Kp, dv, vrot, sigwind, star_flux)
        scale = -1e-6 * self.weight[:, None] if self.transmission else 1e-6 * self.weight[:, None] / self._star[2]
        packed = scale * np.array([_interpolate_numpy(self._x - shift, start, step, flux) for shift in shifts])
        out = np.zeros(self.data.flux.shape)
        for k, good in enumerate(self._good):
            out[k][:, good] = packed[:, self._offsets[k]:self._offsets[k + 1]]
        return out

    # ------------------------------------------------------------------------------------------------ likelihood
    def _sums_numpy(self, *args, **kwargs):
        G = self.data.process(self.planet(*args, **kwargs))
        w = 1. if self.data.flux_err is None else np.where(self.data.good[:, None, :], self.data.flux_err, 1.)**-2
        return np.sum(w * self.data.filtered * G, axis=2), np.sum(w * G**2, axis=2)

    def sums(self, wavelength, spectrum, Kp, dv=0., vrot=0., sigwind=0., star_flux=None):
        """sum(f G / sigma^2) and sum(G^2 / sigma^2) of each spectrum, (orders, exposures), with the filtered data f and the
        processed model G: chi2(alpha) = chi2_null - 2 alpha sum(f G / sigma^2) + alpha^2 sum(G^2 / sigma^2)."""
        if self.backend == 'numpy':
            return self._sums_numpy(wavelength, spectrum, Kp, dv, vrot, sigwind, star_flux)
        return self._sums_at(*self._prepare(wavelength, spectrum, Kp, dv, vrot, sigwind, star_flux))

    def _sums_at(self, flux, start, step, shifts, wf=None, time_filter=True):
        ## sums() (numba) from the result of _prepare. wf: other data / sigma^2 (packed pixels); time_filter=False: the time patterns
        ## are not removed from the model
        return _sums_loop(flux, start, step, shifts, self._x, self._offsets, self._template, self._background, self._level_norm,
                          self._wf if wf is None else wf, self._w, self._weighted, self._left, self._right,
                          self._ncomp if time_filter else np.zeros_like(self._ncomp), self._poly, self._inverse)

    def loglike_from_sums(self, cross, power, linescale=1.):
        """lnL of each spectrum (orders, exposures), divided by the noise_factor of the settings. linescale=None: the line scale that maximises the likelihood of each
        spectrum (Zucker 2003; it does not depend on the depths of the lines, nor on their sign)."""
        if linescale is None:
            change = -np.divide(cross**2, power, out=np.zeros(power.shape), where=power > 0)
        else:
            change = linescale**2 * power - 2. * linescale * cross
        return -0.5 / self.settings['noise_factor'] * self.n_pixels[:, None] * np.log1p(change / self.chi2_null)

    def loglike(self, wavelength, spectrum, Kp, dv=0., vrot=0., sigwind=0., linescale=1., star_flux=None):
        """Log-likelihood of the night (0: a planet without lines)."""
        sums = self.sums(wavelength, spectrum, Kp, dv, vrot, sigwind, star_flux)
        return float(np.sum(self.loglike_from_sums(*sums, linescale)))

    def generate(self, wavelength, spectrum, Kp, dv=0., vrot=0., sigwind=0., linescale=1., star_flux=None):
        """All steps of the model, as a dict:
        wavelength, spectrum   planet spectrum (ppm) after the broadening, in its rest frame
        velocity               velocity of the planet's lines in each exposure (km/s)
        planet                 relative planet signal p (orders, exposures, pixels), with the line scale
        timeseries             background * (1 + p): the spectra of the star, the tellurics, and the planet
        filtered               G, to compare with data.filtered
        loglike                log-likelihood of the night
        The last three are 0 at pixels that are not used."""
        grid, broadened = self.broaden(wavelength, spectrum, vrot, sigwind, star_flux)
        planet = linescale * self.planet(wavelength, spectrum, Kp, dv, vrot, sigwind, star_flux)
        return {'wavelength': grid, 'spectrum': broadened, 'velocity': self.data.velocity(Kp, dv), 'planet': planet,
                'timeseries': self.data.background * ( 1. + planet ), 'filtered': self.data.process(planet),
                'loglike': self.loglike(wavelength, spectrum, Kp, dv, vrot, sigwind, linescale, star_flux)}
