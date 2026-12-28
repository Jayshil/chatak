"""Cross-correlation likelihood of low-resolution spectra (likelihood={'<ins>': 'crosscorr'} in chatak.load).

The cross-correlation likelihoods of ground-based high-resolution spectra (Brogi & Line 2019; Gibson et al. 2020) compare
only the line shapes of data and model: the continuum and the noise level are eliminated. Here the same is done for a
spectrum of transit or occultation depths d (uncertainties sigma_i, N points). The data are modelled as

    d = alpha g + B c + noise,        noise_i ~ Normal(0, beta^2 sigma_i^2),

with the atmospheric (binned) model g, and a smooth continuum B c: Legendre polynomials in wavelength up to `degree`, with
separate ones on each side of the `breaks`. Integrating over the n_c coefficients c (flat priors) leaves the likelihood of
the filtered spectra F d and F g, where F subtracts from a spectrum its (weighted) best-fitting continuum:

    chi2(alpha) = sum_i [ F (d - alpha g) ]_i^2 / sigma_i^2,         nu = N - n_c.

noise_scale = 'free' (default): the noise scale beta is integrated out as well (prior 1 / beta), which gives

    lnL = -nu/2 ln[ chi2(alpha) / chi2(0) ].

For equal uncertainties this is the likelihood of Brogi & Line (2019), -nu/2 ln[ 1 + (alpha^2 s_g^2 - 2 alpha C_fg) / s_f^2 ],
where C_fg is the cross-correlation of the filtered data and model (with nu instead of N: the continuum uses up n_c points).

noise_scale = 'fixed': the uncertainties are taken as they are (beta = 1):

    lnL = -1/2 [ chi2(alpha) - chi2(0) ].

This is the ordinary Gaussian likelihood with the continuum as linear regressors with very wide priors, up to a constant.

Both are normalised to lnL = 0 for a model without spectral features, so they (and lnZ) are relative to a featureless
spectrum, and cannot be compared with the lnL or lnZ of the 'gaussian' likelihood of the same data.
"""
import numpy as np

LIKELIHOODS = ('gaussian', 'crosscorr')

## Settings of the 'crosscorr' likelihood (crosscorr_settings in chatak.load)
CROSSCORR_DEFAULTS = {
    'degree': 2,                # degree of the continuum polynomials (0: only a constant)
    'breaks': None,             # wavelengths (micron) at which a new polynomial starts (e.g., detector gaps)
    'noise_scale': 'free',      # 'free' (noise scale integrated out) or 'fixed' (the uncertainties are taken as they are)
}
NOISE_SCALES = ('free', 'fixed')

## Prior of the line scale alpha: linescale (all 'crosscorr' instruments) or linescale_<ins>; 1 without a prior.
LINE_SCALE = 'linescale'


def _check_settings(settings, where):
    unknown = set(settings) - set(CROSSCORR_DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown crosscorr_settings {sorted(unknown)}{where}; available: {sorted(CROSSCORR_DEFAULTS)}.')
    out = {**CROSSCORR_DEFAULTS, **settings}
    if isinstance(out['degree'], (bool, np.bool_)) or not isinstance(out['degree'], (int, np.integer)) or out['degree'] < 0:
        raise ValueError(f"crosscorr_settings['degree'] must be an integer >= 0, not {out['degree']!r}{where}.")
    out['degree'] = int(out['degree'])
    if out['noise_scale'] not in NOISE_SCALES:
        raise ValueError(f"crosscorr_settings['noise_scale'] must be one of {NOISE_SCALES}, not {out['noise_scale']!r}{where}.")
    if out['breaks'] is not None:
        breaks = np.sort(np.atleast_1d(np.asarray(out['breaks'], dtype=float)))
        if breaks.ndim != 1 or not np.all(np.isfinite(breaks)):
            raise ValueError(f"crosscorr_settings['breaks'] must be a list of wavelengths (micron){where}.")
        out['breaks'] = [float(b) for b in breaks] or None
    return out


def normalize_likelihood(likelihood, instruments):
    """{ins: 'gaussian' or 'crosscorr'} of all instruments, from None ('gaussian'), one name for all, or a dict (instruments
    that are not in it are 'gaussian')."""
    if likelihood is None:
        likelihood = {}
    if isinstance(likelihood, str):
        likelihood = {ins: likelihood for ins in instruments}
    if not isinstance(likelihood, dict):
        raise TypeError(f'likelihood must be one of {LIKELIHOODS}, or a dict of these with instrument names as keys.')
    unknown = set(likelihood) - set(instruments)
    if unknown:
        raise ValueError(f'likelihood has unknown instrument keys: {", ".join(sorted(map(str, unknown)))}.')
    for ins, value in likelihood.items():
        if value not in LIKELIHOODS:
            raise ValueError(f'likelihood of instrument {ins} must be one of {LIKELIHOODS}, not {value!r}.')
    return {ins: likelihood.get(ins, 'gaussian') for ins in sorted(instruments)}


def normalize_settings(settings, likelihood):
    """{ins: settings} of the 'crosscorr' instruments, with the defaults filled in. settings: one dict of settings for all of
    them (e.g., {'degree': 1}), or {ins: dict}."""
    settings = {} if settings is None else settings
    if not isinstance(settings, dict):
        raise TypeError('crosscorr_settings must be a dict of settings, or {instrument: dict of settings}.')
    instruments = [ins for ins, value in likelihood.items() if value == 'crosscorr']
    if settings and not instruments:
        raise ValueError("crosscorr_settings are only used with likelihood 'crosscorr', which no instrument has.")
    if settings and all(isinstance(value, dict) for value in settings.values()):
        unknown = set(settings) - set(instruments)
        if unknown:
            raise ValueError(f"crosscorr_settings has instrument keys without the 'crosscorr' likelihood: "
                             f'{", ".join(sorted(map(str, unknown)))}.')
        return {ins: _check_settings(settings.get(ins, {}), f' (instrument {ins})') for ins in instruments}
    return {ins: _check_settings(settings, '') for ins in instruments}


def check_priors(priors, likelihood, highres=()):
    """Raises an error for priors that do not work with the likelihoods of the instruments. highres: names of high-resolution
    data, which also have a line scale."""
    crosscorr = [ins for ins, value in likelihood.items() if value == 'crosscorr']
    for pri in priors:
        vec = pri.split('_')
        if vec[0] == LINE_SCALE:
            others = [ins for ins in likelihood if ins in vec[1:] and ins not in crosscorr]
            if others or not ( crosscorr or highres ):
                raise ValueError(f"The prior {pri} (line scale) is only for instruments with the 'crosscorr' likelihood"
                                 + ( f', not {", ".join(others)}.' if others else '.' ))
        for ins in crosscorr:
            if pri == 'offset_' + ins:
                raise ValueError(f"Remove the prior {pri}: the 'crosscorr' likelihood of instrument {ins} already removes "
                                 'any offset (with the continuum).')
            if pri == 'sigma_w_' + ins:
                raise ValueError(f"Remove the prior {pri}: the 'crosscorr' likelihood of instrument {ins} eliminates the "
                                 "noise level (crosscorr_settings 'noise_scale': 'free'), or takes the uncertainties as "
                                 "they are ('fixed').")
            if vec[0] == 'GP' and ins in vec:
                raise ValueError(f"Gaussian processes ({pri}) are not available with the 'crosscorr' likelihood "
                                 f'(instrument {ins}).')


def loglike_ratio(chi2, chi2_null, n):
    """-n/2 ln(chi2 / chi2_null): Gaussian log-likelihood with the noise scale eliminated, relative to a model without signal
    (Gibson et al. 2020)."""
    return -0.5 * n * np.log(chi2 / chi2_null)


class ContinuumFilter(object):
    """Continuum filter and cross-correlation likelihood of one instrument (see the module docstring).

    wavelength (micron), depth and depth_err (ppm): the data; degree, breaks, noise_scale: see CROSSCORR_DEFAULTS."""

    def __init__(self, wavelength, depth, depth_err, degree=2, breaks=None, noise_scale='free', name=''):
        self.wavelength = np.asarray(wavelength, dtype=float)
        self.depth = np.asarray(depth, dtype=float)
        self.error = np.asarray(depth_err, dtype=float)
        self.degree, self.noise_scale = int(degree), noise_scale
        where = f' (instrument {name})' if name else ''
        if not np.all(np.isfinite(self.wavelength) & np.isfinite(self.depth)):
            raise ValueError(f"The 'crosscorr' likelihood needs finite wavelengths and depths{where}.")
        if not np.all(np.isfinite(self.error) & ( self.error > 0 )):
            raise ValueError(f"The 'crosscorr' likelihood needs positive, finite uncertainties{where}.")

        ## Segments between the breaks, each with its own polynomial, scaled to [-1, 1] over the segment's data
        self.breaks = np.array([] if breaks is None else breaks, dtype=float)
        lo, hi = np.min(self.wavelength), np.max(self.wavelength)
        outside = self.breaks[( self.breaks <= lo ) | ( self.breaks >= hi )]
        if outside.size:
            raise ValueError(f'breaks {outside.tolist()} are outside the data [{lo:.4f}, {hi:.4f}] micron{where}.')
        self.segments = []
        segment = np.searchsorted(self.breaks, self.wavelength, side='right')
        for k in range(self.breaks.size + 1):
            w = self.wavelength[segment == k]
            if np.unique(w).size < self.degree + 2:
                raise ValueError(f"The 'crosscorr' likelihood with continuum degree {self.degree} needs at least "
                                 f'{self.degree + 2} data points in each segment, but one has {np.unique(w).size}{where}.')
            self.segments.append(( np.min(w), np.max(w) ))
        self.n_continuum = len(self.segments) * ( self.degree + 1 )
        self.nu = self.wavelength.size - self.n_continuum

        ## Weighted least squares: B / sigma = Q R; the filtered, error-normalised spectrum is x / sigma - Q Q^T x / sigma
        self._basis = self.basis(self.wavelength)
        self._q, self._r = np.linalg.qr(self._basis / self.error[:, None])
        self._coefficients = np.linalg.solve(self._r, self._q.T / self.error[None, :])
        self.chi2_null = self.chi2(self.depth)
        if not self.chi2_null > 0:
            raise ValueError(f"The depths have no spectral features left after removing the continuum{where}.")

    def basis(self, wavelength):
        """Continuum functions (columns) at any wavelengths (micron)."""
        wavelength = np.asarray(wavelength, dtype=float)
        segment = np.searchsorted(self.breaks, wavelength, side='right')
        out = np.zeros(( wavelength.size, self.n_continuum ))
        n = self.degree + 1
        for k, (lo, hi) in enumerate(self.segments):
            inside = segment == k
            x = 2. * ( wavelength[inside] - lo ) / ( hi - lo ) - 1.
            out[inside, k * n:( k + 1 ) * n] = np.polynomial.legendre.legvander(x, self.degree)
        return out

    def coefficients(self, spectrum):
        """Coefficients of the best-fitting continuum of a spectrum at the data wavelengths."""
        return self._coefficients.dot(spectrum)

    def continuum(self, coefficients, wavelength=None):
        """Continuum with these coefficients at the data wavelengths, or at others (micron)."""
        return ( self._basis if wavelength is None else self.basis(wavelength) ).dot(coefficients)

    def filter(self, spectrum):
        """Spectrum (at the data wavelengths) minus its best-fitting continuum: F x."""
        return spectrum - self.continuum(self.coefficients(spectrum))

    def chi2(self, residuals):
        """Sum of the squared, error-normalised residuals after removing their best-fitting continuum."""
        x = residuals / self.error
        x = x - self._q.dot(self._q.T.dot(x))
        return float(x.dot(x))

    def loglike(self, model):
        """Log-likelihood of a model (at the data wavelengths; its continuum has no effect), relative to a featureless one."""
        chi2 = self.chi2(self.depth - model)
        if self.noise_scale == 'free':
            return loglike_ratio(chi2, self.chi2_null, self.nu)
        return -0.5 * ( chi2 - self.chi2_null )

    def degenerate_columns(self, regressors):
        """Indices of the columns of regressors (data points x columns) that are smooth continuum shapes, which the filter
        removes: their coefficients have no effect on the likelihood."""
        regressors = np.asarray(regressors, dtype=float)
        return [k for k in range(regressors.shape[1])
                if self.chi2(regressors[:, k]) <= 1e-16 * np.sum(( regressors[:, k] / self.error )**2)]
