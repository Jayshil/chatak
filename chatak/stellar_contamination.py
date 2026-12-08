"""Stellar contamination of transmission spectra (the transit light source effect) from unocculted spots and faculae.

Following Rackham et al. (2018, ApJ 853, 122; their Eqs. 2-3), the observed transit depth is

    D_obs = epsilon * D,    epsilon = 1 / [ 1 - f_spot (1 - F_spot / F_phot) - f_fac (1 - F_fac / F_phot) ],

where D is the transit depth of the planet, f_spot and f_fac are the fractions of the stellar disk covered by spots and
faculae (outside of the transit chord), and F_phot, F_spot, and F_fac are the (bin-averaged) PHOENIX spectra of the
photosphere, the spots, and the faculae.

For code='petit', the spot and faculae terms are each computed with petitRADTRANS's rackham_stellar_spot_correction,
which returns 1 - f (1 - F_het / F_phot) for one kind of heterogeneity, so that the denominator is the sum of the two
minus 1. For code='bear', the same factor is computed from a stellar grid in BeAR's format (bear_utils.StellarSpectra),
without petitRADTRANS.
"""
import numpy as np

from .utils import bin_edges_from_centres

## Prior names (instrument suffixes allowed, e.g., fspot_NIRSpec): covering fraction and temperature [K] of the spots and
## of the faculae, and the (optional) temperature of the photosphere [K] (star_effective_temperature by default).
SPOT_PRIORS = ('fspot', 'Tspot')
FACULAE_PRIORS = ('ffac', 'Tfac')
STELLAR_CONTAMINATION_PRIORS = SPOT_PRIORS + FACULAE_PRIORS + ('Tphot',)
FRACTION_PRIORS = ('fspot', 'ffac')
TEMPERATURE_PRIORS = ('Tspot', 'Tfac', 'Tphot')


def _phoenix_table():
    from petitRADTRANS.stellar_spectra.phoenix import phoenix_star_table
    if not phoenix_star_table._loaded:
        phoenix_star_table.load()
    return phoenix_star_table


def phoenix_temperature_range():
    """Effective temperatures (K) of pRT's PHOENIX table. pRT clamps (and prints a warning for) temperatures outside
    (T_min, T_max], so only temperatures in this range are valid."""
    grid = 10.**np.asarray(_phoenix_table().log10_effective_temperature_grid, dtype=float)
    return float(np.min(grid)), float(np.max(grid))


def bin_edges(wavelength):
    """Contiguous bin edges (len + 1, ascending) of an ascending grid of bin centres (midpoints between neighbours)."""
    lower, upper = bin_edges_from_centres(wavelength)
    return np.append(lower, upper[-1])


class StellarContamination(object):
    """Computes the contamination factor epsilon (D_obs / D) on a wavelength grid. PHOENIX spectra are cached by
    temperature (e.g., the photosphere spectrum is computed only once if T_phot is fixed).

    stellar_spectra: None for petitRADTRANS' PHOENIX table (code='petit'), or a bear_utils.StellarSpectra (code='bear');
    the valid temperatures are then those of its grid, [T_min, T_max]."""

    def __init__(self, max_cache=8, stellar_spectra=None):
        self.stellar_spectra = stellar_spectra
        if stellar_spectra is None:
            self.t_min, self.t_max = phoenix_temperature_range()
        else:
            self.t_min, self.t_max = stellar_spectra.teff_range
        self.max_cache = max_cache
        self._spectra = {}

    def __getstate__(self):
        ## Do not send the cached spectra to the worker processes.
        state = self.__dict__.copy()
        state['_spectra'] = {}
        return state

    def phoenix(self, temperature):
        ## PHOENIX spectrum (wavelength [cm], F_nu [erg/cm^2/s/Hz]) at temperature [K], cached.
        temperature = float(temperature)
        spectrum = self._spectra.get(temperature, None)
        if spectrum is None:
            if len(self._spectra) >= self.max_cache:
                self._spectra.clear()
            spectrum, _ = _phoenix_table().compute_spectrum(temperature)
            self._spectra[temperature] = spectrum
        return spectrum

    def check(self, T_phot, f_spot=None, T_spot=None, f_fac=None, T_fac=None):
        """Reason why the parameters are invalid, or None if they are valid."""
        fractions = { name: value for name, value in (('fspot', f_spot), ('ffac', f_fac)) if value is not None }
        for name, value in fractions.items():
            if not np.isfinite(value) or value < 0 or value > 1:
                return f'{name} = {value} must be between 0 and 1'
        if sum(fractions.values()) > 1:
            return f'fspot + ffac = {sum(fractions.values())} must not exceed 1'
        for name, value in (('Tphot', T_phot), ('Tspot', T_spot), ('Tfac', T_fac)):
            if value is None:
                continue
            if self.stellar_spectra is None and not ( np.isfinite(value) and self.t_min < value <= self.t_max ):
                return f'{name} = {value} K is outside the PHOENIX temperature range ({self.t_min:.0f}, {self.t_max:.0f}] K'
            if self.stellar_spectra is not None and not ( np.isfinite(value) and self.t_min <= value <= self.t_max ):
                return f'{name} = {value} K is outside the stellar grid range [{self.t_min:.0f}, {self.t_max:.0f}] K'
        return None

    def factor(self, wavelength, T_phot, f_spot=None, T_spot=None, f_fac=None, T_fac=None):
        """Contamination factor epsilon = D_obs / D at the given wavelengths [micron], which are the centres of
        contiguous bins (the edges are the midpoints between neighbouring wavelengths). The stellar spectra are
        averaged over each bin. Spots (f_spot, T_spot) and/or faculae (f_fac, T_fac) are included when given."""
        if self.stellar_spectra is not None:
            from .bear_utils import contamination_factor
            return contamination_factor(self.stellar_spectra, wavelength, T_phot, f_spot=f_spot, T_spot=T_spot,
                                        f_fac=f_fac, T_fac=T_fac)
        from petitRADTRANS.stellar_spectra.stellar_spot_correction import rackham_stellar_spot_correction

        wavelength = np.asarray(wavelength, dtype=float)
        order = np.argsort(wavelength)
        edges_cm = bin_edges(wavelength[order]) * 1e-4

        photosphere = self.phoenix(T_phot)
        denominator = np.ones(len(wavelength))
        for fraction, temperature in ((f_spot, T_spot), (f_fac, T_fac)):
            if fraction is None:
                continue
            denominator += rackham_stellar_spot_correction(edges_cm, T_phot, temperature, fraction,
                                                           stellar_model=photosphere,
                                                           spot_model=self.phoenix(temperature)) - 1.

        epsilon = np.empty(len(wavelength))
        epsilon[order] = 1. / denominator
        return epsilon
