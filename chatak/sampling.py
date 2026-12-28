"""Opacity-sampling convergence check of BeAR models (code='bear' and 'bear-native').

BeAR computes a spectrum at a resolving power R by taking the cross sections at a subset of the points of its opacity
tables (opacity sampling: one point every lambda / R, plus the data bin edges; the tables are on the HELIOS-k grid,
0.01 cm^-1), and chatak (or BeAR) averages these points over each data bin. The average over a few points of a dense
line forest differs from the average over the full table: an error of each binned point that is fixed for a grid and
parameter values, and changes erratically with the parameters. A retrieval does not know about it and moves its
parameters to where the error matches the data best; when the error is not small compared with the uncertainties, the
posteriors are biased and too narrow (tests/Retrieval_bear_injection.py with --truth-resolution: 9-13 sigma biases at
R = 20,000 against R = 100,000 data with 5.5-7 ppm uncertainties, none at R = 100,000 against R = 200,000 data).

check_sampling compares the binned model (what the likelihood sees: spectrum, offsets, linear and non-linear models) at
the model's resolving power R, or at other resolving powers, with a reference model at a higher one (by default the
table limit, where BeAR takes every table point), at given parameter values:

    e = m_ref(theta) - m_R(theta)           error of the binned model (the reference is taken as exact)
    delta chi^2 = sum e^2 / sigma^2          what the error adds to chi^2 at fixed parameters
    bias = (J^T W J)^-1 J^T W e              linear estimate of the shift of the best fit, with J = dm_R / dtheta
                                             (central differences at R) and W = 1 / sigma^2; reported in units of the
                                             parameters' Fisher uncertainties sigma_i = sqrt((J^T W J)^-1_ii)

No parameter can be biased by more than sqrt(delta chi^2) of its uncertainty (the bias is the projection of the error
on the parameters' directions); the linear estimate is usually much smaller. The cloud deck pressures (ctp, cbp, cth)
snap to the pressure levels, so their effect is a step function: their derivative is taken over one level spacing
(central differences of +-half a level), which gives the deck the freedom it has in a retrieval (the abundances'
Fisher sigma then match the posteriors). The estimate is linear: when the error moves the best fit by many sigma, it
shows that the resolution is not enough, not exactly by how much the posteriors move.

Validation (free case of tests/Retrieval_bear_injection.py, four NIRCam instruments; predicted vs actual (median -
injected) / sigma of the retrievals): R = 50,000 against R = 100,000 data: H2O/CO2/CH4/CO/T +2.3/+2.5/+2.4/+1.3/-1.9
vs +2.4/+2.5/+2.2/+2.8/-3.2; R = 100,000 against R = 200,000: <= 0.4 sigma (actual <= 1.75, the noise); R = 20,000
against R = 100,000: +5 to +9 and -8 vs +9 to +13 and -11 (nonlinear regime). The Fisher sigma match the posterior
sigma within 10 % at R = 50,000 and 100,000. sigma_w and Gaussian-process parameters are left out; the uncertainties
include sigma_w (from the parameter values); instruments with a GP use their diagonal uncertainties (a warning says so).

Cost: one reference model and (2 n_parameters + 1) models at each checked R per parameter set. On a laptop CPU (Apple
M4 Pro, four NIRCam instruments, four species): ~0.1 / 0.4 / 1.2 s per model at R = 20,000 / 100,000 / 200,000; the
reference at the table limit is the slowest and largest (several GB for several species).
"""
import copy
import gc
import glob
import os
import shutil
import warnings

import numpy as np

## Step of BeAR's opacity tables (HELIOS-k grid) [cm^-1]
TABLE_STEP = 0.01

## Parameters with a step-like effect (level-snapped cloud deck pressures); prefixes of the prior names. Their
## finite-difference step is half the spacing of the pressure levels.
DISCONTINUOUS = ('ctp', 'cbp', 'cth')

## Prefixes of parameters that do not change the binned (deterministic) model: jitter and Gaussian processes
NO_MODEL_EFFECT = ('sigma_w', 'GP_')


def table_resolution(wavelength_min):
    """Resolving power at which BeAR takes every point of its opacity tables down to wavelength_min [micron]."""
    return float(np.ceil(1e4 / float(wavelength_min) / TABLE_STEP / 1e4) * 1e4)


def model_at_resolution(m, resolution, pout=None):
    """A chatak model like m, with all instruments at the resolving power `resolution` (a copy of m.data with its own
    BeAR models; m is not changed). pout: output folder of the copy (code='bear-native' writes BeAR's files there;
    default: <m.data.pout>/sampling_check/R<resolution>)."""
    from .chatak import model
    data = copy.copy(m.data)
    data.resolution = {ins: int(resolution) for ins in data.instruments}
    data.highres_instruments = []           # only the binned models are compared
    if pout is None and data.pout is not None:
        pout = os.path.join(data.pout, 'sampling_check', f'R{int(resolution)}')
    if pout is not None:
        os.makedirs(pout, exist_ok=True)
        ## FastChem grid mode: reuse m's cached grids (the same chemistry for all resolutions) instead of computing
        ## them again in the copy's folder (see chemistry.FastChemChemistry._prepare_grid)
        if m.data.pout is not None:
            grids = glob.glob(os.path.join(m.data.pout, 'fastchem', 'fastchem_grid_*.npz'))
            if grids:
                os.makedirs(os.path.join(pout, 'fastchem'), exist_ok=True)
            for grid in grids:
                target = os.path.join(pout, 'fastchem', os.path.basename(grid))
                if not os.path.exists(target):
                    shutil.copy2(grid, target)
    data.pout = pout
    data.init_models()
    return model(data, convolve=m.convolve, resolving_power=m.resolving_power)


def _binned(m, parameter_values):
    ## Binned deterministic models {ins: array} at the parameter values
    m.generate_forward_models(dict(parameter_values), rebin=True)
    if not m.modelOK:
        raise ValueError(f'Invalid model at the parameter values: {m.invalid_reason}')
    return { ins: np.array(m.model_spec[ins]['deterministic'], dtype=float) for ins in m.instruments }


def _points_per_bin(m, parameter_values):
    ## Mean number of model wavelength points per data bin, per instrument
    m.generate_forward_models(dict(parameter_values), rebin=False)
    return { ins: np.size(m.model_spec[ins]['wavelength']) / np.size(m.data.depth[ins]) for ins in m.instruments }


def _variances(m, parameter_values):
    return { ins: np.asarray(m.data.depth_err[ins], dtype=float)**2 + float(parameter_values.get('sigma_w_' + ins, 0.))**2
             for ins in m.instruments }


def _free_parameters(m, exclude):
    ## Free parameters of the binned model, with their scale ('log' for log-uniform priors) and finite-difference step
    names = []
    highres_only = { name for ins in m.data.highres_instruments for name in m.data.highres_names[ins].values() } - \
                   set(m.linescale_names.values())
    for name, prior in m.priors.items():
        if prior['distribution'].lower() == 'fixed' or name.split('_')[0] in exclude or name.startswith(NO_MODEL_EFFECT) or \
                name in highres_only:
            continue
        names.append(name)
    return names


def _step(name, prior, value, level):
    ## Finite-difference step of a parameter (in log10 for log-uniform priors), from its prior; level: spacing of the
    ## pressure levels in log10 (the cloud deck pressures change the model in steps of one level)
    dist, hyper = prior['distribution'].lower(), prior['hyperparameters']
    log = dist in ('loguniform', 'jeffreys')
    prefix = name.split('_')[0]
    if prefix == 'cth':                                 # thickness in scale heights: ln P
        return ( 'log' if log else 'linear' ), ( 0.5 * level if log else 0.5 * level * np.log(10.) )
    if prefix in DISCONTINUOUS:
        return ( 'log', 0.5 * level ) if log else ( 'linear', abs(value) * ( 10**( 0.5 * level ) - 1. ) )
    if log:
        return 'log', 1e-3 * ( np.log10(hyper[1]) - np.log10(hyper[0]) )
    if dist in ('uniform', 'logituniform'):
        return 'linear', 1e-3 * ( hyper[1] - hyper[0] )
    if dist in ('normal', 'truncatednormal'):
        return 'linear', 1e-2 * hyper[1]
    return 'linear', max(1e-4 * abs(value), 1e-8)


def _shifted(parameter_values, name, scale, delta):
    p = dict(parameter_values)
    p[name] = p[name] * 10**delta if scale == 'log' else p[name] + delta
    return p


def _jacobian(m, parameter_values, names, steps):
    ## Columns d(binned model) / d(parameter) (per log10 for log-uniform priors), central differences
    columns, scales = [], {}
    level = ( m.data.pressure_range[1] - m.data.pressure_range[0] ) / ( m.data.pressure_points - 1. )
    for name in names:
        scale, h = _step(name, m.priors[name], parameter_values[name], level)
        if name in steps:
            h = float(steps[name])
        scales[name] = scale
        up = _binned(m, _shifted(parameter_values, name, scale, h))
        down = _binned(m, _shifted(parameter_values, name, scale, -h))
        columns.append(np.concatenate([ ( up[ins] - down[ins] ) / ( 2. * h ) for ins in m.instruments ]))
    return np.column_stack(columns), scales


def _linear_bias(J, w, e, names):
    ## Linear bias (in units of the Fisher sigma), Fisher sigma, and the chi^2 the parameters absorb
    keep = np.any(J != 0., axis=0)
    out_bias, out_sigma = {}, {}
    absorbed = 0.
    if np.any(keep):
        Jk = J[:, keep]
        fisher = Jk.T @ ( w[:, None] * Jk )
        cov = np.linalg.pinv(fisher)
        shift = cov @ ( Jk.T @ ( w * e ) )
        sigma = np.sqrt(np.clip(np.diag(cov), 0., None))
        absorbed = float(shift @ fisher @ shift)
        for k, name in enumerate(np.array(names)[keep]):
            out_bias[name] = shift[k] / sigma[k] if sigma[k] > 0 else np.nan
            out_sigma[name] = sigma[k]
    for name in np.array(names)[~keep]:
        out_bias[name], out_sigma[name] = np.nan, np.nan        # no effect on the binned model
    return out_bias, out_sigma, absorbed


def check_sampling(m, parameter_values, resolutions=None, reference_resolution=None, exclude=(), steps=None, bias=True,
                   warn_sigma=0.5, output=None, verbose=True):
    """Opacity-sampling convergence of the binned BeAR model m (a chatak.model with code='bear' or 'bear-native'); see
    the module docstring.

    parameter_values      dict of parameter values (e.g. the best fit, or an initial guess), or a list of dicts
                          (e.g. posterior draws): the error depends on the parameters
    resolutions           resolving powers to check (default: m's own; others are computed with copies of m's data)
    reference_resolution  resolving power of the reference (default: the table limit at the shortest wavelength of the
                          data, table_resolution, ~1e6 at 1 micron)
    exclude               prefixes of parameters to leave out of the bias estimate (default: none)
    steps                 {name: finite-difference step} (in log10 for log-uniform priors), to override the defaults
                          (1e-3 of the prior range; 1e-2 sigma for normal priors; half a pressure level for ctp, cbp,
                          cth)
    bias                  compute the linear bias estimate (2 models per free parameter and resolution)
    warn_sigma            warn when a linear bias exceeds this many sigma
    output                file for the report (default: <pout>/sampling_check.txt; False: none)
    Returns {'reference_resolution', 'results': [one dict per resolution and parameter set], 'report'}."""
    if m.data.code not in ('bear', 'bear-native'):
        raise NotImplementedError("check_sampling is for code='bear' and 'bear-native' (BeAR's opacity sampling); for "
                                  "petitRADTRANS line-by-line models, compare lbl_line_sampling values instead.")
    if not m.instruments:
        raise ValueError('check_sampling compares binned spectra; there are only high-resolution data.')
    sets = [parameter_values] if isinstance(parameter_values, dict) else list(parameter_values)
    sets = [ { **{ name: prior['hyperparameters'] for name, prior in m.priors.items()
                   if prior['distribution'].lower() == 'fixed' }, **p } for p in sets ]
    steps = steps or {}
    own = sorted({ float(r) for r in ( m.data.resolution[ins] for ins in m.instruments ) })
    if resolutions is None:
        resolutions = [None]
    if reference_resolution is None:
        reference_resolution = table_resolution(min(np.min(m.data.wavelength[ins]) for ins in m.instruments))
    if any(m.data_dict[ins].get('has_GP') for ins in m.instruments):
        warnings.warn('Instruments with a Gaussian process: check_sampling uses their diagonal uncertainties.')

    reference = model_at_resolution(m, reference_resolution)
    reference_spectra = [ _binned(reference, p) for p in sets ]
    del reference
    gc.collect()

    names = _free_parameters(m, tuple(exclude or ()))
    results = []
    for resolution in resolutions:
        checked = m if resolution is None else model_at_resolution(m, resolution)
        label = ( own[0] if len(own) == 1 else own ) if resolution is None else float(resolution)
        for k, p in enumerate(sets):
            spectra = _binned(checked, p)
            variances = _variances(checked, p)
            per_bin = _points_per_bin(checked, p)
            instruments = {}
            for ins in checked.instruments:
                e = reference_spectra[k][ins] - spectra[ins]
                s = np.sqrt(variances[ins])
                instruments[ins] = {'points_per_bin': per_bin[ins], 'rms_ppm': float(np.sqrt(np.mean(e**2))),
                                    'max_ppm': float(np.max(np.abs(e))), 'mean_ppm': float(np.mean(e)),
                                    'rms_over_sigma': float(np.sqrt(np.mean(( e / s )**2))),
                                    'delta_chi2': float(np.sum(( e / s )**2))}
            e = np.concatenate([ reference_spectra[k][ins] - spectra[ins] for ins in checked.instruments ])
            w = 1. / np.concatenate([ variances[ins] for ins in checked.instruments ])
            result = {'resolution': label, 'parameter_set': k, 'instruments': instruments,
                      'delta_chi2': float(np.sum(w * e**2)), 'n_bins': int(e.size)}
            result['bias_bound_sigma'] = float(np.sqrt(result['delta_chi2']))
            if bias and names:
                J, scales = _jacobian(checked, p, names, steps)
                result['bias_sigma'], result['fisher_sigma'], result['absorbed_chi2'] = _linear_bias(J, w, e, names)
                result['scales'] = scales
            results.append(result)
        if resolution is not None:
            del checked
            gc.collect()

    report = _report(results, reference_resolution, names, exclude, warn_sigma)
    if verbose:
        print(report)
    if output is None and m.data.pout is not None:
        output = os.path.join(m.data.pout, 'sampling_check.txt')
    if output:
        with open(output, 'w') as f:
            f.write(report + '\n')
    worst = max(( abs(b) for r in results for b in r.get('bias_sigma', {}).values() if np.isfinite(b) ), default=0.)
    if bias and worst > warn_sigma:
        warnings.warn(f'Opacity sampling: linear bias estimates up to {worst:.2g} sigma (> {warn_sigma}); increase the '
                      f'resolution (see the sampling check report).')
    return {'reference_resolution': reference_resolution, 'results': results, 'report': report}


def _report(results, reference_resolution, names, exclude, warn_sigma):
    lines = [f'# Opacity-sampling check: binned model at R against the reference at R = {reference_resolution:.6g}',
             '# (e = reference - model; delta chi2 = sum e^2 / sigma^2; bias: linear estimate in units of the Fisher '
             'sigma; bound: sqrt(delta chi2))']
    if exclude:
        lines.append(f'# Left out of the bias estimate: parameters starting with {", ".join(exclude)}')
    for r in results:
        res = r['resolution']
        res = f'{res:.6g}' if np.isscalar(res) else str(res)
        lines.append(f'\n## R = {res}, parameter set {r["parameter_set"]}: delta chi2 = {r["delta_chi2"]:.4g} over '
                     f'{r["n_bins"]} bins -> no bias above {r["bias_bound_sigma"]:.3g} sigma')
        lines.append(f'  {"instrument":16s} {"points/bin":>10s} {"mean":>8s} {"rms":>8s} {"max":>8s} '
                     f'{"rms/sigma":>9s} {"delta chi2":>10s}   (ppm)')
        for ins, v in r['instruments'].items():
            lines.append(f'  {ins:16s} {v["points_per_bin"]:10.1f} {v["mean_ppm"]:8.2f} {v["rms_ppm"]:8.2f} '
                         f'{v["max_ppm"]:8.2f} {v["rms_over_sigma"]:9.3f} {v["delta_chi2"]:10.4g}')
        if 'bias_sigma' in r:
            lines.append(f'  linear bias estimate (sigma; Fisher sigma in brackets; the parameters absorb delta chi2 = '
                         f'{r["absorbed_chi2"]:.4g}):')
            for name in names:
                b, s = r['bias_sigma'][name], r['fisher_sigma'][name]
                unit = ' (log10)' if r['scales'].get(name) == 'log' else ''
                flag = '   <-- above {:.2g} sigma'.format(warn_sigma) if np.isfinite(b) and abs(b) > warn_sigma else ''
                text = 'no effect on the binned model' if not np.isfinite(b) else f'{b:+8.2f}   [{s:.3g}{unit}]'
                lines.append(f'    {name:24s} {text}{flag}')
    return '\n'.join(lines)
