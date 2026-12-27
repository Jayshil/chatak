"""Ground-based high-resolution data: container, masking, and filtering (stage 2 of Notes/high_resolution_retrieval_notes.md).

One HighResData object holds the time series of spectra of one night (or instrument):

    night = chatak.HighResData(wavelength, flux, flux_err, phase=phase, v_sys=1.68, barycentric_correction=berv,
                               resolving_power=45000, mode='occultations')
    night.mask(min_transmission=0.3)
    night.filter(method='pca', n_components=4)

The data D (exposures x pixels, for each spectral order) are the star seen through Earth's atmosphere, S, times (1 + p),
where p is the planet's small relative signal. S varies slowly in time and hardly moves in wavelength, so every pixel's time
series is fitted with a few time patterns, the columns of U (including a constant), and the fit is subtracted:

    P = U (U^T L^2 U)^-1 U^T L^2,     S_hat = P D,     filtered data = (I - P) D = D - S_hat,

with L = diag(1 / mean uncertainty of each exposure). A polynomial in pixel (default: a constant) is then subtracted from
each row (exposure). A model p must go through the same steps before it is compared with the filtered data (Gibson et al.
2022; the multiplication with S_hat is the 're-injection' of Line et al. 2021):

    G = (I - P) [ S_hat * (p - level) ],  minus the polynomial of each row:     HighResData.process(p).

The level of p in each spectrum (the depth itself, without lines) is a common factor of all its pixels, like the throughput:
the normalisation and the time patterns of the data contain it, so it is removed from the model as well.

The data stay on the detector's wavelengths, in the observatory frame: velocities are applied to the model. The planet's
lines in exposure j are shifted by

    v_j = Kp sin(2 pi phase_j) + v_sys + v_bary_j + dv.
"""
import json
import os
import warnings

import numpy as np
from scipy.ndimage import median_filter

METHODS = ('pca', 'sysrem', 'basis')
MODES = ('transmission', 'occultations')

## Time patterns that are combinations of the previous ones to this precision are left out
_RANK_TOLERANCE = 1e-10

## Warn if the time patterns remove more than this fraction of the (independent) signal and noise of a single exposure
LEVERAGE_WARNING = 0.8


def _refractivity(sigma2):
    ## Refractive index of standard dry air minus 1, for sigma2 = (1 / vacuum wavelength [micron])^2 (Ciddor 1996)
    return 5.792105e-2 / ( 238.0185 - sigma2 ) + 1.67917e-3 / ( 57.362 - sigma2 )


def vacuum_to_air(wavelength):
    """Wavelengths in standard dry air from vacuum wavelengths (micron; Ciddor 1996)."""
    wavelength = np.asarray(wavelength, dtype=float)
    return wavelength / ( 1. + _refractivity(wavelength**-2) )


def air_to_vacuum(wavelength):
    """Vacuum wavelengths from wavelengths in standard dry air (micron; the inverse of vacuum_to_air)."""
    air = np.asarray(wavelength, dtype=float)
    vacuum = air
    for _ in range(5):
        vacuum = air * ( 1. + _refractivity(vacuum**-2) )
    return vacuum


def _polynomials(n, degree):
    ## Legendre polynomials in the pixel index (n x degree + 1)
    return np.polynomial.legendre.legvander(np.linspace(-1., 1., n), degree)


class HighResData(object):
    """Time series of high-resolution spectra of one night or instrument.

    wavelength        micron: (orders, pixels), or a list with one array per order (orders of different lengths). Vacuum
                      wavelengths in the observatory frame, or wavelength_medium='air' (converted to vacuum)
    flux              (orders, exposures, pixels), or a list of (exposures, pixels) arrays: extracted spectra with the star,
                      the tellurics and the throughput still in; not corrected for tellurics, not shifted or resampled to
                      another frame, orders not merged
    flux_err          uncertainties, like flux (optional)
    phase             orbital phases of the exposures (0: mid-transit, 0.5: secondary eclipse), or instead time, T0 and
                      period (same units; T0: mid-transit time)
    v_sys             radial velocity of the star (km/s)
    v_bary            contribution of the observatory's motion to the observed velocities (km/s; a number or one per
                      exposure): an object at rest is observed at +v_bary. OR
    barycentric_correction
                      the correction that pipelines and astropy (SkyCoord.radial_velocity_correction) give, which is ADDED to
                      measured velocities to correct them (BERV): v_bary = -barycentric_correction. One of the two is needed;
                      v_bary=0 if the wavelengths are already corrected
    resolving_power   of the instrument
    mode              'transmission' or 'occultations' (dayside emission)
    transit_weight    transmission: fraction of the full transit signal in each exposure (0 out of transit, 1 in full
                      transit), e.g. (1 - white light curve) / (Rp/R*)^2
    exposure_time     (s; optional)
    normalise         divide each spectrum by its median (default)

    Attributes: wavelength, flux (normalised), flux_err; good: pixels that are used, (orders, pixels). Orders of different
    lengths are padded with NaN wavelengths and unused pixels. After filter(): basis (list of U), background (S_hat) and
    filtered, all zero at unused pixels."""

    def __init__(self, wavelength, flux, flux_err=None, phase=None, time=None, T0=None, period=None, v_sys=None, v_bary=None,
                 barycentric_correction=None, resolving_power=None, mode=None, transit_weight=None, exposure_time=None,
                 wavelength_medium='vacuum', normalise=True, name=''):
        self.name = str(name)
        self._read_spectra(wavelength, flux, flux_err, wavelength_medium)
        nexp = self.n_exposures

        if mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}, not {mode!r}.')
        self.mode = mode
        if resolving_power is None or not np.isfinite(resolving_power) or resolving_power <= 0:
            raise ValueError(f'resolving_power must be a positive number, not {resolving_power!r}.')
        self.resolving_power = float(resolving_power)
        if v_sys is None:
            raise ValueError('v_sys (radial velocity of the star, km/s) is needed.')
        self.v_sys = float(v_sys)

        if ( v_bary is None ) == ( barycentric_correction is None ):
            raise ValueError('Give either v_bary or barycentric_correction (= -v_bary: what is added to measured velocities '
                             'to correct them, as given by pipelines and astropy); v_bary=0 if the wavelengths are '
                             'already corrected.')
        self.v_bary = self._per_exposure('v_bary', v_bary) if barycentric_correction is None else \
                      -self._per_exposure('barycentric_correction', barycentric_correction)

        self.period = None if period is None else float(period)
        if ( phase is None ) == ( time is None ):
            raise ValueError('Give either phase, or time with T0 and period.')
        if phase is None:
            if T0 is None or period is None:
                raise ValueError('time needs T0 (mid-transit time) and period.')
            phase = ( np.asarray(time, dtype=float) - T0 ) / period
            ## around 0 (transit) or 0.5 (eclipse)
            phase = phase - np.floor(phase) if mode == 'occultations' else phase - np.round(phase)
        self.phase = self._per_exposure('phase', phase, single=False)

        if mode == 'transmission':
            if transit_weight is None:
                raise ValueError("mode='transmission' needs transit_weight: the fraction of the full transit signal in each "
                                 'exposure (0 out of transit, 1 in full transit).')
            self.transit_weight = self._per_exposure('transit_weight', transit_weight, single=False)
        elif transit_weight is not None:
            raise ValueError("transit_weight is only for mode='transmission'.")
        else:
            self.transit_weight = None
        self.exposure_time = None if exposure_time is None else self._per_exposure('exposure_time', exposure_time)

        ## Pixels that can be used: finite wavelength, flux, and (positive) uncertainty in all exposures
        self.valid = np.isfinite(self.wavelength) & np.all(np.isfinite(self.flux), axis=1)
        if self.flux_err is not None:
            self.valid &= np.all(np.isfinite(self.flux_err) & ( self.flux_err > 0 ), axis=1)
        lost = [k for k in range(self.n_orders) if not np.any(self.valid[k])]
        if lost:
            raise ValueError(f'Orders {lost} have no pixel with finite fluxes (and positive uncertainties) in all '
                             f'{nexp} exposures: leave out these orders, or the exposures without data.')

        self.normalised = bool(normalise)
        self.scale = np.ones(( self.n_orders, nexp ))
        if self.normalised:
            for k in range(self.n_orders):
                self.scale[k] = np.median(self.flux[k][:, self.valid[k]], axis=1)
            if np.any(self.scale <= 0):
                raise ValueError(f'Orders {sorted(set(np.where(self.scale <= 0)[0].tolist()))} have spectra with a median '
                                 'flux <= 0 and cannot be normalised: leave out these orders.')
            self.flux = self.flux / self.scale[:, :, None]
            if self.flux_err is not None:
                self.flux_err = self.flux_err / self.scale[:, :, None]
        self.reset_mask()

    # ------------------------------------------------------------------------------------------------ input
    def _read_spectra(self, wavelength, flux, flux_err, medium):
        if medium not in ('vacuum', 'air'):
            raise ValueError(f"wavelength_medium must be 'vacuum' or 'air', not {medium!r}.")
        waves = [np.asarray(w, dtype=float) for w in wavelength]
        fluxes = [np.asarray(f, dtype=float) for f in flux]
        errors = None if flux_err is None else [np.asarray(e, dtype=float) for e in flux_err]
        if not waves or any(w.ndim != 1 for w in waves) or any(f.ndim != 2 for f in fluxes):
            raise ValueError('wavelength must be (orders, pixels) and flux (orders, exposures, pixels), or lists with one '
                             'array per order (for a single order: wavelength[None], flux[None]).')
        if len(fluxes) != len(waves) or ( errors is not None and len(errors) != len(waves) ):
            raise ValueError('wavelength, flux, and flux_err must have the same number of orders.')
        nexp, npix = fluxes[0].shape[0], max(w.size for w in waves)
        self.wavelength = np.full(( len(waves), npix ), np.nan)
        self.flux = np.full(( len(waves), nexp, npix ), np.nan)
        self.flux_err = None if errors is None else np.full(self.flux.shape, np.nan)
        self.n_pixels = np.array([w.size for w in waves])
        for k, (w, f) in enumerate(zip(waves, fluxes)):
            if f.shape != ( nexp, w.size ):
                raise ValueError(f'The flux of order {k} has shape {f.shape}, not (exposures, pixels) = ({nexp}, {w.size}).')
            if errors is not None and errors[k].shape != f.shape:
                raise ValueError(f'The flux_err of order {k} has shape {errors[k].shape}, not {f.shape}.')
            finite = w[np.isfinite(w)]
            step = np.diff(finite)
            if finite.size < 2 or not ( np.all(step > 0) or np.all(step < 0) ) or finite.min() <= 0:
                raise ValueError(f'The wavelengths of order {k} must be positive and strictly monotonic.')
            order = slice(None) if step[0] > 0 else slice(None, None, -1)           # ascending
            self.wavelength[k, :w.size] = w[order]
            self.flux[k, :, :w.size] = f[:, order]
            if errors is not None:
                self.flux_err[k, :, :w.size] = errors[k][:, order]
        lo, hi = np.nanmin(self.wavelength), np.nanmax(self.wavelength)
        if lo < 0.2 or hi > 30.:
            raise ValueError(f'The wavelengths span {lo:g} to {hi:g}: they must be in micron.')
        if medium == 'air':
            self.wavelength = air_to_vacuum(self.wavelength)

    def _per_exposure(self, name, value, single=True):
        ## One finite value per exposure (from one number for all, if single)
        value = np.asarray(value, dtype=float)
        if value.ndim == 0 and single:
            value = np.full(self.n_exposures, float(value))
        if value.shape != ( self.n_exposures, ) or not np.all(np.isfinite(value)):
            raise ValueError(f'{name} must have one finite value for each of the {self.n_exposures} exposures.')
        return value

    @classmethod
    def from_bear_file(cls, path, **kwargs):
        """Reads a high-resolution data file in BeAR's format (e.g., WASP-77Ab_IGRINS_em.dat; wavelengths in nm). kwargs:
        arguments of HighResData that are not in the file (mode, transit_weight) or replace it. v_sys is the file's
        vsys_ref; v_bary is 0 if the file has none (as in BeAR). The file's time patterns are in file_basis, and its
        reference Kp in kp_ref; they belong to its fluxes as they are, so use normalise=False with
        filter(method='basis', basis=night.file_basis)."""
        header, waves, fluxes, errors, basis = {}, [], [], [], []
        single = {'#name': str, '#resolving_power': float, '#kp_ref': float, '#vsys_ref': float, '#orbital_period': float,
                  '#nb_exposures': int}
        lists = ('#orbital_phases', '#barycentric_velocities', '#exposure_times')
        rows = lambda f, n: np.array([ np.array(next(f).split(), dtype=float) for _ in range(n) ])
        with open(path) as f:
            for line in f:
                key = line.strip()
                if key in single:
                    header[key] = single[key](next(f).strip())
                elif key in lists:
                    values = []
                    while len(values) < header['#nb_exposures']:
                        values += next(f).split()
                    header[key] = np.array(values, dtype=float)
                elif key == '#wavelengths':
                    waves.append(rows(f, 1)[0] * 1e-3)
                elif key == '#flux':
                    fluxes.append(rows(f, header['#nb_exposures']))
                elif key == '#flux_uncertainties':
                    errors.append(rows(f, header['#nb_exposures']))
                elif key == '#basis_vectors':
                    basis.append(rows(f, header['#nb_exposures']))
        settings = dict(flux_err=errors or None, phase=header.get('#orbital_phases'), v_sys=header.get('#vsys_ref'),
                        resolving_power=header.get('#resolving_power'), exposure_time=header.get('#exposure_times'),
                        period=header.get('#orbital_period'), name=header.get('#name', ''))
        if 'barycentric_correction' not in kwargs:
            settings['v_bary'] = header.get('#barycentric_velocities', 0.)
        out = cls(waves, fluxes, **{**settings, **kwargs})
        out.kp_ref, out.file_basis = header.get('#kp_ref'), basis or None
        return out

    # ------------------------------------------------------------------------------------------------ properties
    @property
    def n_orders(self):
        return self.flux.shape[0]

    @property
    def n_exposures(self):
        return self.flux.shape[1]

    @property
    def orders(self):
        """Indices of the orders that are used (with unmasked pixels)."""
        return [k for k in range(self.n_orders) if np.any(self.good[k])]

    def velocity(self, Kp, dv=0., dphi=0.):
        """Velocity of the planet's lines in each exposure, in the observatory frame (km/s)."""
        return Kp * np.sin(2. * np.pi * ( self.phase + dphi )) + self.v_sys + self.v_bary + dv

    def __repr__(self):
        lo, hi = np.nanmin(self.wavelength), np.nanmax(self.wavelength)
        text = (f'HighResData({self.name + ": " if self.name else ""}{self.mode}, {self.n_orders} orders, {self.n_exposures} '
                f'exposures, {self.flux.shape[2]} pixels, {lo:.4f}-{hi:.4f} micron, R = {self.resolving_power:g}, phases '
                f'{self.phase.min():.4f} to {self.phase.max():.4f}; {len(self.orders)} orders and '
                f'{100. * np.sum(self.good) / np.sum(self.n_pixels):.1f}% of the pixels used')
        if self.filtered is not None:
            text += f"; filter: {self.filter_settings['method']}, {self.filter_settings['n_components']} components"
        return text + ')'

    # ------------------------------------------------------------------------------------------------ masking
    def reset_mask(self):
        """Use all valid pixels again (and remove the filter)."""
        self.good = np.copy(self.valid)
        self._remove_filter()
        return self

    def _remove_filter(self):
        self.basis = self.background = self.filtered = self.filter_settings = self.variance = self._time_weights = None

    def transmission(self, order, degree=4, iterations=30):
        """Mean spectrum of an order relative to its continuum, which is a polynomial through the upper envelope of the mean
        spectrum (pixels below the fit are clipped iteratively). NaN at invalid pixels. Not reliable in orders where
        tellurics leave no continuum: mask these orders."""
        spectrum = np.full(self.wavelength.shape[1], np.nan)
        use = np.copy(self.valid[order])
        spectrum[use] = np.mean(self.flux[order][:, use], axis=0)
        n = self.n_pixels[order]
        B, y = _polynomials(n, degree), spectrum[:n]
        inside = use[:n]
        for _ in range(iterations):
            fit = B.dot(np.linalg.lstsq(B[inside], y[inside], rcond=None)[0])
            r = y - fit
            spread = 1.4826 * np.median(np.abs(r[inside] - np.median(r[inside])))
            keep = use[:n] & ( r > -0.5 * spread ) & ( r < 4. * spread )
            if np.sum(keep) < max(5 * ( degree + 1 ), 0.05 * n) or np.array_equal(keep, inside):
                break
            inside = keep
        spectrum[:n] = np.where(fit > 0, y / np.where(fit > 0, fit, 1.), np.nan)
        return spectrum

    def mask(self, min_transmission=None, edges=0, ranges=None, orders=None, pixels=None, outliers=None):
        """Leave pixels out of the filter and the likelihood, in all exposures (no flux is changed). Masks add up; see
        reset_mask. A filter computed before has to be computed again.

        min_transmission  mask pixels whose mean flux is below this fraction of the continuum (deep telluric lines)
        edges             number of pixels at both ends of each order
        ranges            list of (min, max) wavelengths (micron)
        orders            indices of whole orders
        pixels            boolean array (orders, pixels), True for masked pixels
        outliers          mask pixels that deviate in any exposure by more than this many standard deviations from the median
                          of the 5 neighbouring exposures (cosmic rays, bad pixels; e.g., 10). A single outlier can take a
                          whole time pattern of the filter, which then removes that exposure from the data (planet
                          included). The planet's lines are far below the noise and are not affected."""
        good = np.copy(self.good)
        if min_transmission is not None:
            if not 0. < min_transmission < 1.:
                raise ValueError(f'min_transmission must be between 0 and 1, not {min_transmission}.')
            for k in self.orders:
                transmission = self.transmission(k)
                good[k] &= np.isfinite(transmission) & ( np.nan_to_num(transmission) >= min_transmission )
        if outliers is not None:
            if not outliers > 0:
                raise ValueError(f'outliers must be a positive number of standard deviations, not {outliers}.')
            for k in self.orders:
                use = self.good[k]
                D = self.flux[k][:, use]
                r = np.abs(D - median_filter(D, size=(5, 1), mode='nearest'))
                spread = 1.4826 * np.median(r, axis=0)
                spread = np.maximum(spread, 0.2 * np.median(spread))
                good[k, np.where(use)[0][np.any(r > outliers * spread, axis=0)]] = False
        if edges:
            for k, n in enumerate(self.n_pixels):
                good[k, :edges] = False
                good[k, max(n - edges, 0):] = False
        for lo, hi in ranges or []:
            good &= ~( ( self.wavelength >= lo ) & ( self.wavelength <= hi ) )
        if orders is not None:
            good[np.atleast_1d(orders)] = False
        if pixels is not None:
            pixels = np.asarray(pixels)
            if pixels.dtype != bool or pixels.shape != good.shape:
                raise ValueError(f'pixels must be a boolean array of shape {good.shape}.')
            good &= ~pixels
        if not np.any(good):
            raise ValueError('This would mask all pixels.')
        self.good = good
        self._remove_filter()
        return self

    # ------------------------------------------------------------------------------------------------ filter
    def filter(self, method='pca', n_components=4, basis=None, subtract_mean=True, row_degree=0, remove_level=True):
        """Remove the star and the tellurics with a few time patterns per order (see the module docstring).

        method         'pca': principal components of the (unweighted) data; 'sysrem': the same kind of patterns found
                       iteratively with every pixel weighted by its uncertainty (Tamuz et al. 2005; needs flux_err);
                       'basis': the given patterns
        n_components   number of patterns, for all orders or a list with one number per order
        basis          for 'basis': (orders, exposures, patterns), or a list of (exposures, patterns). They must belong to
                       the spectra as they are in this object: divided by their medians, unless normalise=False
        subtract_mean  'pca': subtract each pixel's mean over time before the decomposition (a constant is always one of
                       the patterns that are removed)
        row_degree     degree of the polynomial in pixel subtracted from each filtered spectrum (BeAR: 2)
        remove_level   process(): remove the level of the planet signal in each spectrum (see the module docstring; BeAR
                       does not)"""
        if method not in METHODS:
            raise ValueError(f'method must be one of {METHODS}, not {method!r}.')
        if ( method == 'basis' ) != ( basis is not None ):
            raise ValueError("method='basis' needs basis, and the other methods do not use it.")
        if method == 'sysrem' and self.flux_err is None:
            raise ValueError("method='sysrem' weights the pixels by their uncertainties and needs flux_err; use 'pca'.")
        if isinstance(row_degree, (bool, np.bool_)) or not isinstance(row_degree, (int, np.integer)) or row_degree < 0:
            raise ValueError(f'row_degree must be an integer >= 0, not {row_degree!r}.')
        if method == 'basis':
            patterns = [np.asarray(u, dtype=float) for u in basis]
            if len(patterns) != self.n_orders or any(u.ndim != 2 or u.shape[0] != self.n_exposures for u in patterns):
                raise ValueError(f'basis must have {self.n_orders} orders of shape ({self.n_exposures} exposures, patterns).')
            numbers = [u.shape[1] for u in patterns]
        else:
            numbers = np.asarray(n_components)
            if numbers.ndim > 1 or not np.issubdtype(numbers.dtype, np.integer) or np.any(numbers < 0) or \
                    ( numbers.ndim == 1 and numbers.size != self.n_orders ):
                raise ValueError(f'n_components must be an integer >= 0, or a list of {self.n_orders} (one per order).')
            numbers = np.broadcast_to(numbers, self.n_orders).tolist()
        for k in self.orders:
            if numbers[k] + 2 > min(self.n_exposures, np.sum(self.good[k])) or np.sum(self.good[k]) < row_degree + 2:
                raise ValueError(f'Order {k}: {numbers[k]} components (row_degree {row_degree}) are too many for '
                                 f'{self.n_exposures} exposures and {np.sum(self.good[k])} unmasked pixels.')

        self.basis, self.variance = [], []
        for k in range(self.n_orders):
            use, n, variance = self.good[k], numbers[k], np.zeros(0)
            if not np.any(use):
                u = np.zeros(( self.n_exposures, 0 ))
            elif method == 'basis':
                u = patterns[k]
            else:
                D = self.flux[k][:, use]
                if method == 'pca':
                    u, s, _ = np.linalg.svd(D - np.mean(D, axis=0) if subtract_mean else D, full_matrices=False)
                    u, variance = u[:, :n], s**2 / np.sum(s**2)
                else:
                    u = _sysrem(D, self.flux_err[k][:, use], n)
            self.basis.append(np.column_stack([u, np.ones(self.n_exposures)]))
            self.variance.append(variance)
        self.filter_settings = {'method': method, 'n_components': numbers[0] if len(set(numbers)) == 1 else numbers,
                                'subtract_mean': bool(subtract_mean), 'row_degree': int(row_degree),
                                'remove_level': bool(remove_level)}
        self._apply_filter()
        lost = [f'order {k}, exposure {j}' for k in self.orders
                for j in np.where(np.sum(self._left[k] * self._right[k].T, axis=1) > LEVERAGE_WARNING)[0]]
        if lost:
            warnings.warn(f'The filter removes more than {100 * LEVERAGE_WARNING:.0f}% of the signal of single exposures (planet '
                          f'included): {"; ".join(lost[:10])}{" ..." if len(lost) > 10 else ""}. A time pattern has '
                          'probably been taken by an outlier (mask(outliers=10)) or a bad exposure.')
        return self

    def _apply_filter(self):
        ## Background, filtered data, and what process() needs, from the basis
        ## Weights of the exposures in the time fit: 1 / mean uncertainty
        self._time_weights = np.ones(( self.n_orders, self.n_exposures ))
        if self.flux_err is not None:
            for k in self.orders:
                self._time_weights[k] = 1. / np.mean(self.flux_err[k][:, self.good[k]], axis=1)
        ## P = A Q^T with Q R = L U: A = L^-1 Q, and Q^T is applied to L D
        self._left, self._right = [], []
        for k, u in enumerate(self.basis):
            w = self._time_weights[k][:, None]
            x = w * u
            x = x / np.linalg.norm(x, axis=0)
            q, s, _ = np.linalg.svd(x, full_matrices=False)
            q = q[:, s > _RANK_TOLERANCE * s[0]]
            self._left.append(q / w)
            self._right.append(( q * w ).T)
        self.background, self.filtered = np.zeros(self.flux.shape), np.zeros(self.flux.shape)
        for k in self.orders:
            use = self.good[k]
            D = self.flux[k][:, use]
            S = self._left[k].dot(self._right[k].dot(D))
            self.background[k][:, use] = S
            self.filtered[k][:, use] = self._subtract_rows(k, D - S)

    def projection(self, order):
        """The projection P (exposures x exposures) of an order."""
        self._need_filter()
        return self._left[order].dot(self._right[order])

    def _need_filter(self):
        if self.filtered is None:
            raise ValueError('Call filter() first (masking removes an earlier filter).')

    def _subtract_rows(self, k, X):
        ## Subtracts from each row of X (exposures x good pixels of order k) its best-fitting polynomial in pixel, weighted
        ## with 1 / uncertainty^2 if there are uncertainties.
        use, degree = self.good[k], self.filter_settings['row_degree']
        weights = None if self.flux_err is None else self.flux_err[k][:, use]**-2
        if degree == 0:
            mean = np.mean(X, axis=1) if weights is None else np.sum(weights * X, axis=1) / np.sum(weights, axis=1)
            return X - mean[:, None]
        B = _polynomials(use.size, degree)[use]
        if weights is None:
            q, _ = np.linalg.qr(B)
            return X - X.dot(q).dot(q.T)
        normal = np.einsum('jp,pa,pb->jab', weights, B, B, optimize=True)
        right = ( weights * X ).dot(B)
        return X - np.linalg.solve(normal, right[:, :, None])[:, :, 0].dot(B.T)

    def process(self, planet):
        """The model G that is compared with the filtered data: planet, the relative planet signal p (orders, exposures,
        pixels) in the observatory frame without its level, multiplied by the background and filtered like the data."""
        self._need_filter()
        planet = np.asarray(planet, dtype=float)
        if planet.shape != self.flux.shape:
            raise ValueError(f'The planet signal must have the shape of the data, {self.flux.shape}, not {planet.shape}.')
        out = np.zeros(self.flux.shape)
        for k in self.orders:
            use = self.good[k]
            S = self.background[k][:, use]
            X = S * planet[k][:, use]
            if self.filter_settings.get('remove_level', True):
                ## The level: the best-fitting multiple of the background
                X = X - S * ( np.sum(S * X, axis=1) / np.sum(S**2, axis=1) )[:, None]
            out[k][:, use] = self._subtract_rows(k, X - self._left[k].dot(self._right[k].dot(X)))
        return out

    # ------------------------------------------------------------------------------------------------ files
    _ARRAYS = ('wavelength', 'flux', 'flux_err', 'phase', 'v_bary', 'transit_weight', 'exposure_time', 'valid', 'good',
               'scale', 'n_pixels')
    _VALUES = ('name', 'mode', 'resolving_power', 'v_sys', 'period', 'normalised', 'filter_settings')

    def save(self, path):
        """Save the data, the mask, and the filter (.npz)."""
        arrays = { name: getattr(self, name) for name in self._ARRAYS if getattr(self, name) is not None }
        for k, (u, variance) in enumerate(zip(self.basis or [], self.variance or [])):
            arrays[f'basis_{k}'], arrays[f'variance_{k}'] = u, variance
        values = json.dumps({ name: getattr(self, name) for name in self._VALUES })
        path = os.fspath(path)
        np.savez_compressed(path if path.endswith('.npz') else path + '.npz', values=values, **arrays)

    @classmethod
    def load(cls, path):
        """Restore an object saved with save()."""
        out = cls.__new__(cls)
        with np.load(path, allow_pickle=False) as f:
            for name in cls._ARRAYS:
                setattr(out, name, f[name] if name in f.files else None)
            for name, value in json.loads(str(f['values'])).items():
                setattr(out, name, value)
            settings = out.filter_settings
            out._remove_filter()
            if settings is not None:
                out.filter_settings = settings
                out.basis = [f[f'basis_{k}'] for k in range(out.n_orders)]
                out.variance = [f[f'variance_{k}'] for k in range(out.n_orders)]
                out._apply_filter()
        return out


def _sysrem(D, error, n_components, tolerance=1e-10, max_iterations=2000):
    """Time patterns (exposures x n_components, unit norm) of SysRem (Tamuz et al. 2005): each one, a, and its spectral
    pattern c minimise sum (R_ji - a_j c_i)^2 / error_ji^2 of what the previous ones left, R (the weighted mean of each
    pixel over time is subtracted first)."""
    w = error**-2
    R = D - np.sum(w * D, axis=0) / np.sum(w, axis=0)
    out = np.zeros(( D.shape[0], n_components ))
    for b in range(n_components):
        a = np.linalg.svd(R / error, full_matrices=False)[0][:, 0] * np.mean(error, axis=1)
        a = a / np.linalg.norm(a)
        for _ in range(max_iterations):
            c = ( w * R ).T.dot(a) / w.T.dot(a**2)
            new = ( w * R ).dot(c) / w.dot(c**2)
            new = new / np.linalg.norm(new)
            change = np.linalg.norm(new - a)
            a = new
            if change < tolerance:
                break
        c = ( w * R ).T.dot(a) / w.T.dot(a**2)
        R = R - np.outer(a, c)
        out[:, b] = a
    return out
