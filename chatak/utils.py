import numpy as np
from scipy.stats import gamma, norm, beta, truncnorm
from scipy.interpolate import CubicSpline, interp1d
from scipy.special import expit
try:
    from petitRADTRANS.physics import (
        dtdp_temperature_profile,
        madhu_seager_2009,
        power_law_temperature_profile,
        temperature_profile_function_guillot_global
    )
except:
    pass


def to_builtin(value):
    # Convert numpy scalars/arrays (recursively) to plain python objects, so that repr() can be read back with ast.literal_eval.
    if isinstance(value, dict):
        return {to_builtin(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_builtin(v) for v in value)
    if isinstance(value, np.ndarray):
        return to_builtin(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value

def generate_priors(params, dists, hyperps):
    priors = {}
    for param, dist, hyperp in zip(params, dists, hyperps):
        priors[param] = {}
        priors[param]['distribution'], priors[param][
            'hyperparameters'] = dist, hyperp
    return priors

def get_quantiles(dist, alpha=0.68, method='median'):
    """
    get_quantiles function
    DESCRIPTION
        This function returns, in the default case, the parameter median and the error%
        credibility around it. This assumes you give a non-ordered
        distribution of parameters.
    OUTPUTS
        Median of the parameter,upper credibility bound, lower credibility bound
    """
    ordered_dist = dist[np.argsort(dist)]
    param = 0.0
    # Define the number of samples from posterior
    nsamples = len(dist)
    nsamples_at_each_side = int(nsamples * (alpha / 2.) + 1)
    if (method == 'median'):
        med_idx = 0
        if (nsamples % 2 == 0.0):  # Number of points is even
            med_idx_up = int(nsamples / 2.) + 1
            med_idx_down = med_idx_up - 1
            param = (ordered_dist[med_idx_up] + ordered_dist[med_idx_down]) / 2.
            return param,ordered_dist[med_idx_up+nsamples_at_each_side],\
                   ordered_dist[med_idx_down-nsamples_at_each_side]
        else:
            med_idx = int(nsamples / 2.)
            param = ordered_dist[med_idx]
            return param,ordered_dist[med_idx+nsamples_at_each_side],\
                   ordered_dist[med_idx-nsamples_at_each_side]

def writepp(fout, posteriors, priors):
    
    fout.write('# {0:18} \t \t {1:12} \t \t {2:12} \t \t {3:12}\n'.format(
        'Parameter Name', 'Median', 'Upper 68 CI', 'Lower 68 CI'))
    
    for pname in posteriors['posterior_samples'].keys():
        if pname != 'unnamed' and pname != 'loglike':
            val, valup, valdown = get_quantiles(
                posteriors['posterior_samples'][pname])
            usigma = valup - val
            dsigma = val - valdown
            fout.write(
                '{0:18} \t \t {1:.10f} \t \t {2:.10f} \t \t {3:.10f}\n'.format(
                    pname, val, usigma, dsigma))

    # Derived quantities (e.g., abundances, mean molar mass from composition priors), if any.
    if 'derived_samples' in posteriors.keys():
        fout.write('# Derived quantities\n')
        for pname in posteriors['derived_samples'].keys():
            val, valup, valdown = get_quantiles(
                posteriors['derived_samples'][pname])
            usigma = valup - val
            dsigma = val - valdown
            fout.write(
                '{0:18} \t \t {1:.10f} \t \t {2:.10f} \t \t {3:.10f}\n'.format(
                    pname, val, usigma, dsigma))

    fout.close()

# Prior transforms for nested samplers:
def transform_uniform(x, hyperparameters):
    a, b = hyperparameters
    return a + (b-a)*x

def transform_loguniform(x, hyperparameters):
    a, b = hyperparameters
    la = np.log(a)
    lb = np.log(b)
    return np.exp(la + x * (lb - la))

def transform_normal(x, hyperparameters):
    mu, sigma = hyperparameters
    return norm.ppf(x, loc=mu, scale=sigma)

def transform_logituniform(x, hyperparameters):
    # Uniform in logit(y) = ln[y/(1-y)] between a and b; returns y in (0, 1).
    a, b = hyperparameters
    return expit(a + x * (b - a))

def transform_beta(x, hyperparameters):
    a, b = hyperparameters
    return beta.ppf(x, a, b)

def transform_exponential(x, hyperparameters):
    a = hyperparameters
    return gamma.ppf(x, a)

def transform_truncated_normal(x, hyperparameters):
    mu, sigma, a, b = hyperparameters
    ar, br = (a - mu) / sigma, (b - mu) / sigma
    return truncnorm.ppf(x, ar, br, loc=mu, scale=sigma)

def transform_modifiedjeffreys(x, hyperparameters):
    turn, hi = hyperparameters
    return turn * (np.exp((x + 1e-10) * np.log(hi / turn + 1)) - 1)


# --------------------- Temperature profile functions
def TP_isothermal(pressures, T_iso, **kwargs):
    return np.ones_like(pressures) * T_iso

def TP_isothermal_surface(pressures, T_atm, T_surf, **kwargs):
    # Isothermal atmosphere (T_atm) above a surface (T_surf) at the bottom of the pressure grid. pRT uses the
    # temperature of the highest-pressure layer for the surface (bottom boundary) emission, so only that layer is at T_surf.
    temperatures = np.ones_like(pressures) * T_atm
    temperatures[np.argmax(pressures)] = T_surf
    return temperatures

def TP_guillot(pressures, T_int, T_eq, kappa_IR, surf_grav, g, **kwargs):
    return temperature_profile_function_guillot_global(pressures=pressures, infrared_mean_opacity=kappa_IR, gamma=g, gravities=surf_grav, \
                                                       intrinsic_temperature=T_int, equilibrium_temperature=T_eq)

## Default log10 of the pressure (bar) at which the Madhusudhan & Seager (2009) profile has the temperature Tref
## (10 bar: petitRADTRANS' and POSEIDON's default, in the deep isothermal layer 3).
MADHU_SEAGER_LOG10PSET = 1.

def TP_madhu_seager09(pressures, a1, a2, log10P1, log10P2, log10P3, Tref, b1, b2, log10Pset=MADHU_SEAGER_LOG10PSET, **kwargs):
    ## pRT's madhu_seager_2009 needs five pressure points: P_min, P1, P2, P3, and P_set (where T = Tref).
    return madhu_seager_2009(pressures=pressures,
                             log_pressure_points=[np.log10(pressures[0]), log10P1, log10P2, log10P3, log10Pset],
                             T_set=Tref, alpha_points=[a1, a2], beta_points=[b1, b2])

def TP_power_law(pressures, T0, alpha, **kwargs):
    return power_law_temperature_profile(press=pressures, alpha=alpha, T0=T0)

def TP_gradient(pressures, gradients, Tbottom, Ptop, **kwargs):
    return dtdp_temperature_profile(press=pressures, num_layer=len(gradients), layer_pt_slopes=gradients, t_bottom=Tbottom,\
                                    top_of_atmosphere_pressure=Ptop, bottom_of_atmosphere_pressure=np.max(pressures))

def TP_cubic_spline(pressures, T_points, **kwargs):
    pressure_pt = np.linspace( np.min(np.log10(pressures)), np.max(np.log10(pressures)), len(T_points) )
    cs = CubicSpline(pressure_pt, T_points)
    return cs( np.log10(pressures) )

def TP_linear_interpolation(pressures, T_points, **kwargs):
    pressure_pt = np.linspace( np.min(np.log10(pressures)), np.max(np.log10(pressures)), len(T_points) )
    interp = interp1d(pressure_pt, T_points, kind='linear', fill_value='extrapolate')
    return interp( np.log10(pressures) )

# --------------------- Band integration over instrument response functions
# Follows BeAR (Kitzmann et al.): the model spectrum is multiplied by the response function (optionally weighted
# by wavelength for photon-counting detectors) and integrated with the trapezoidal rule over each bin:
#     photon-counting : F_bin = int F T lambda dlambda / int T lambda dlambda
#     energy-counting : F_bin = int F T dlambda / int T dlambda
# Spectroscopic bin edges are the midpoints between neighbouring bin centres (outer edges extended by half of the
# adjacent spacing); a photometric band covers the full non-zero extent of its response function.

def bin_edges_from_centres(wavelength):
    """Lower and upper bin edges (same order as the input) from bin centres, using the midpoints between
    neighbouring centres. The outer edges are extended by half of the adjacent spacing."""
    wav = np.asarray(wavelength, dtype=float)
    if wav.ndim != 1 or len(wav) < 2:
        raise ValueError('At least two wavelength points are needed to compute the bin edges.')
    d = np.diff(wav)
    if not ( np.all(d > 0) or np.all(d < 0) ):
        raise ValueError('Wavelengths must be strictly monotonic to compute the bin edges.')
    edges = np.concatenate([ [wav[0] - 0.5 * d[0]], 0.5 * ( wav[1:] + wav[:-1] ), [wav[-1] + 0.5 * d[-1]] ])
    return np.minimum(edges[:-1], edges[1:]), np.maximum(edges[:-1], edges[1:])


def response_extent(wav_band, res_func):
    """Wavelength range over which the response function is non-zero (including the bracketing zero points)."""
    wb, rf = np.asarray(wav_band, dtype=float), np.asarray(res_func, dtype=float)
    nonzero = np.where(rf > 0)[0]
    if len(nonzero) == 0:
        raise ValueError('Response function is zero everywhere.')
    i0, i1 = max(nonzero[0] - 1, 0), min(nonzero[-1] + 1, len(wb) - 1)
    return wb[i0], wb[i1]


def trapezoid_weights(x, a, b):
    """Weights w (same length as the ascending grid x) such that sum(w * g) is the trapezoidal integral, from a to b,
    of the linear interpolant of g sampled on x. The integration range is clipped to the grid."""
    n = len(x)
    w = np.zeros(n)
    a, b = max(a, x[0]), min(b, x[-1])
    if b <= a:
        return w
    i0 = np.searchsorted(x, a, side='right')   # first grid point > a  (i0 >= 1)
    i1 = np.searchsorted(x, b, side='left')    # first grid point >= b (i1 <= n-1)
    inner = np.arange(i0, i1)
    nodes = np.concatenate([ [a], x[inner], [b] ])
    h = np.diff(nodes)
    node_w = np.zeros(len(nodes))
    node_w[:-1] += 0.5 * h
    node_w[1:] += 0.5 * h
    # Interior nodes are grid points
    w[inner] += node_w[1:-1]
    # End nodes are linear interpolations between neighbouring grid points
    ta = ( a - x[i0 - 1] ) / ( x[i0] - x[i0 - 1] )
    w[i0 - 1] += node_w[0] * ( 1. - ta )
    w[i0] += node_w[0] * ta
    tb = ( b - x[i1 - 1] ) / ( x[i1] - x[i1 - 1] )
    w[i1 - 1] += node_w[-1] * ( 1. - tb )
    w[i1] += node_w[-1] * tb
    return w


FWHM_TO_SIGMA = 1. / ( 2. * np.sqrt(2. * np.log(2.)) )
CONVOLUTION_TRUNCATE = 5.        # the Gaussian instrument profile is cut at +- 5 sigma (as in BeAR)


def instrument_fwhm(resolving_power, centres=None):
    """FWHM (micron) of a Gaussian instrument profile as a function of wavelength (micron), from a resolving power
    lambda / FWHM: a number (FWHM = lambda / R), or an array with one value per data point (centres, micron). For an
    array, the FWHM is c / R at the bin centres c and linear in wavelength between them (as BeAR interpolates its
    instrument_profile_fwhm), and lambda / R of the first (last) point beyond the half bin outside the first (last)
    centre (where it is extrapolated linearly from that bin, as in chatak's bear-native set-up)."""
    r = np.asarray(resolving_power, dtype=float)
    if r.ndim == 0:
        value = float(r)
        return lambda wavelength: np.asarray(wavelength, dtype=float) / value
    c = np.asarray(centres, dtype=float)
    if c.shape != r.shape or c.ndim != 1:
        raise ValueError('A resolving power per data point needs one value per bin centre.')
    order = np.argsort(c)
    c, r = c[order], r[order]
    if c.size == 1:
        value = float(r[0])
        return lambda wavelength: np.asarray(wavelength, dtype=float) / value
    cp = np.concatenate([[2. * c[0] - c[1]], c, [2. * c[-1] - c[-2]]])
    fp = cp / np.concatenate([[r[0]], r, [r[-1]]])
    r_first, r_last = float(r[0]), float(r[-1])

    def fwhm(wavelength):
        w = np.asarray(wavelength, dtype=float)
        return np.where(w < cp[0], w / r_first, np.where(w > cp[-1], w / r_last, np.interp(w, cp, fp)))
    return fwhm


def gaussian_convolution_blocks(wavelength, fwhm, rows=None, max_entries=4000000):
    """Gaussian convolution of a spectrum sampled on the ascending grid wavelength (micron), with a FWHM that may vary
    with the output wavelength (fwhm: the FWHM at each output point, a callable of wavelength): for each output point
    x (the grid points rows, a slice; default all), sum_j g_j S_j / sum_j g_j over the grid points within +-5 sigma
    of x, with g_j = exp(-(lambda_j - x)^2 / 2 sigma(x)^2) times the trapezoid weight of point j (the trapezoidal
    integral of the Gaussian-weighted spectrum, normalised by that of the Gaussian, so that a constant is kept exactly
    and points near the grid's ends are normalised over the available part). Exact on any grid (the grid's resolution
    may vary). Yields (r0, r1, block): block is a scipy.sparse CSR matrix (r1 - r0 output points x len(wavelength)),
    output points rows.start + r0 ... rows.start + r1, each block with at most ~max_entries non-zero entries."""
    from scipy import sparse
    w = np.asarray(wavelength, dtype=float)
    n = w.size
    rows = slice(0, n) if rows is None else rows
    x = w[rows]
    sigma = np.asarray(fwhm(x), dtype=float) * FWHM_TO_SIGMA
    if np.any(~np.isfinite(sigma)) or np.any(sigma <= 0.):
        raise ValueError('The instrument profile FWHM must be positive and finite.')
    tw = np.zeros(n)
    if n > 1:
        dw = np.diff(w)
        tw[:-1] += 0.5 * dw
        tw[1:] += 0.5 * dw
    else:
        tw[:] = 1.
    lo = np.searchsorted(w, x - CONVOLUTION_TRUNCATE * sigma, side='left')
    hi = np.searchsorted(w, x + CONVOLUTION_TRUNCATE * sigma, side='right')
    counts = hi - lo
    cumulative = np.cumsum(counts)
    r0 = 0
    while r0 < x.size:
        ## rows r0 ... r1 - 1, with at most max_entries entries (at least one row)
        start = cumulative[r0 - 1] if r0 > 0 else 0
        r1 = max(int(np.searchsorted(cumulative, start + max_entries, side='right')), r0 + 1)
        r1 = min(r1, x.size)
        L = counts[r0:r1]
        ptr = np.concatenate([[0], np.cumsum(L)])
        cols = np.arange(ptr[-1]) - np.repeat(ptr[:-1] - lo[r0:r1], L)
        d = ( w[cols] - np.repeat(x[r0:r1], L) ) / np.repeat(sigma[r0:r1], L)
        vals = np.exp(-0.5 * d * d) * tw[cols]
        norm = np.add.reduceat(vals, ptr[:-1])
        vals /= np.repeat(norm, L)
        yield r0, r1, sparse.csr_matrix((vals, cols, ptr), shape=(r1 - r0, n))
        r0 = r1


def gaussian_convolution_matrix(wavelength, fwhm, rows=None):
    """The convolution of gaussian_convolution_blocks as one sparse matrix (output points x len(wavelength))."""
    from scipy import sparse
    return sparse.vstack([block for _, _, block in gaussian_convolution_blocks(wavelength, fwhm, rows)], format='csr')


def band_integration_kernel(model_wavelength, lower, upper, wav_band=None, res_func=None, detector_type='photon',
                            extra_weights=None, name=''):
    """Un-normalised band-integration kernel K (scipy.sparse CSR, shape (nbins, len(model_wavelength))), with
        K[i, j] = trapezoid weight of model point j in bin [lower_i, upper_i] * T_j * d_j * e_j
    where T is the response function interpolated onto the model grid (zero outside), d = lambda for photon-counting
    detectors (1 for energy-counting; 1 when no response function is given, as in BeAR), and e are optional extra
    weights (e.g., the stellar flux). The band-averaged spectrum is then (K @ S) / (K @ 1).

    Raises a ValueError for bins that receive no weight (e.g., outside the response function or the model grid),
    and warns for bins that contain fewer than 3 model points (under-resolved)."""
    from scipy import sparse

    x = np.asarray(model_wavelength, dtype=float)
    order = np.argsort(x)
    xs = x[order]

    if wav_band is not None:
        T = np.interp(xs, np.asarray(wav_band, dtype=float), np.asarray(res_func, dtype=float), left=0., right=0.)
        d = xs if detector_type == 'photon' else np.ones_like(xs)
    else:
        T, d = np.ones_like(xs), np.ones_like(xs)
    e = np.ones_like(xs) if extra_weights is None else np.asarray(extra_weights, dtype=float)[order]
    pointwise = T * d * e

    rows, cols, vals = [], [], []
    n_under_resolved = 0
    for i, (a, b) in enumerate(zip(np.atleast_1d(lower), np.atleast_1d(upper))):
        w = trapezoid_weights(xs, a, b) * pointwise
        nz = np.nonzero(w)[0]
        if len(nz) == 0 or np.sum(w) <= 0.:
            raise ValueError(f'Bin {i} ([{a:.6f}, {b:.6f}] micron) of instrument {name} receives no weight: '
                             'it lies outside the response function and/or the model wavelength grid.')
        if np.sum( (xs > a) & (xs < b) ) < 3:
            n_under_resolved += 1
        rows.append(np.full(len(nz), i))
        cols.append(order[nz])
        vals.append(w[nz])

    if n_under_resolved > 0:
        print(f'Warning: {n_under_resolved} bin(s) of instrument {name} contain fewer than 3 model wavelength points; '
              'the band integration is under-resolved (consider a higher model resolution).')

    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(len(np.atleast_1d(lower)), len(x)))
