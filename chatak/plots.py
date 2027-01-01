"""Plots of chatak forward models and retrievals.

Two classes are provided:

- :class:`ForwardPlots` (forward models, from a ``chatak.load`` object in ``forward-transmission`` or
  ``forward-occultations`` mode): the spectrum, the mixing ratio and temperature profiles, and the opacity
  contributions of the species.
- :class:`RetrievalPlots` (retrievals, from a ``chatak.fit`` object): the full fitted model, the detrended
  spectrum, the GP model, corner plots of the posterior and of the prior (with derived quantities), the mixing
  ratio and temperature profiles, and the opacity contributions of the species.

Every plot is drawn with :data:`STYLE` (whatever the user's matplotlib settings are); :func:`use_style` applies the
same style to your own figures. All plot methods return the figure and the axes, and save the figure in the output
folder (``pout``) of the run with ``save=True``.
"""
import os
import re
import io
import pickle
import functools
import contextlib
import warnings

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from cycler import cycler
import astropy.units as u
from tqdm import tqdm

from . import chemistry as chem
from . import composition
from . import clouds
from . import bear_utils as bu
from . import highres_maps

__all__ = ['ForwardPlots', 'RetrievalPlots', 'STYLE', 'PALETTE', 'use_style', 'styled', 'bin_spectrum',
           'contribution_spectra', 'plot_velocity_map', 'plot_trail', 'plot_components', 'plot_noise_test']

# --------------------------------------------------------------------------------------------------------------------
#                                                   Style
# --------------------------------------------------------------------------------------------------------------------

#: Default figure width (inches).
WIDTH = 9.

#: Categorical colours, in this order: blue, orange, aqua, yellow, magenta, green, violet, red. The order keeps
#: neighbouring series distinguishable for colour-blind readers (same palette as jstark). Instruments and species
#: take the colours in this order; a species or an instrument keeps its colour in all figures.
PALETTE = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
#: Darker steps of the same hues, used after the eight colours above (more than eight species).
PALETTE_DARK = ['#184f95', '#a84317', '#0f6e4c', '#9c6a00', '#b3416f', '#005400', '#3a2c99', '#9e2423']

#: Text and axes ink: primary (models), secondary (ticks, background gases) and muted (references, uncertainties).
INK, INK2, MUTED = '#0b0b0b', '#52514e', '#898781'

#: Version of the model caches written by RetrievalPlots (older caches are recomputed).
CACHE_VERSION = 1

#: Line styles of the background gases (drawn in grey).
BACKGROUND_STYLES = {'H2': (INK2, '--'), 'He': (MUTED, ':')}

#: Line styles of the continuum contributions in the opacity contribution plots.
CONTINUUM_STYLES = {'CIA': (INK2, (0, (5, 2))), 'Rayleigh': (MUTED, (0, (1, 1.5))), 'Cloud': (INK2, (0, (6, 2, 1, 2)))}


def _font_families(preferred=('Arial', 'Helvetica Neue', 'Helvetica', 'Liberation Sans')):
    ## The preferred sans-serif families that are installed, then DejaVu Sans (matplotlib warns about missing ones).
    have = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in preferred if f in have] + ['DejaVu Sans']


#: matplotlib ``rcParams`` used by all chatak plots.
STYLE = {
    'figure.dpi': 100,
    'figure.facecolor': 'white',
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
    'font.family': _font_families(),
    'mathtext.fontset': 'custom',
    'mathtext.rm': _font_families()[0],
    'mathtext.it': _font_families()[0] + ':italic',
    'mathtext.bf': _font_families()[0] + ':bold',
    'mathtext.sf': _font_families()[0],
    'font.size': 10,
    'text.color': INK,
    'axes.titlesize': 11,
    'axes.titlelocation': 'left',
    'axes.titlepad': 6,
    'axes.labelsize': 10.5,
    'axes.labelcolor': INK,
    'axes.edgecolor': INK2,
    'axes.linewidth': 0.8,
    'axes.formatter.useoffset': False,
    'axes.formatter.limits': (-4, 5),
    'axes.prop_cycle': cycler(color=PALETTE),
    'legend.fontsize': 9,
    'legend.frameon': False,
    'legend.handlelength': 1.8,
    'legend.columnspacing': 1.4,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'xtick.color': INK2,
    'ytick.color': INK2,
    'xtick.labelcolor': INK,
    'ytick.labelcolor': INK,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'xtick.major.size': 4,
    'ytick.major.size': 4,
    'xtick.minor.size': 2.2,
    'ytick.minor.size': 2.2,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.minor.width': 0.6,
    'ytick.minor.width': 0.6,
    'xtick.major.pad': 4,
    'ytick.major.pad': 4,
    'lines.linewidth': 1.4,
    'lines.markersize': 3.5,
    'errorbar.capsize': 0,
}


def use_style():
    """Apply :data:`STYLE` to all later figures (e.g., at the top of a notebook)."""
    plt.rcParams.update(STYLE)


def styled(func):
    """Decorator: draw the figure of ``func`` with :data:`STYLE`.

    Only the keys of :data:`STYLE` are restored afterwards (``plt.rc_context`` would also restore ``interactive``,
    which stops later figures from being shown in Jupyter if the inline backend is activated inside the context).
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        orig = {k: plt.rcParams[k] for k in STYLE}
        plt.rcParams.update(STYLE)
        try:
            return func(*args, **kwargs)
        finally:
            plt.rcParams.update(orig)
    return wrapper


@contextlib.contextmanager
def _quiet():
    ## Silence the messages printed by chatak/pRT for each model (e.g., for invalid abundances of prior samples).
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield


# --------------------------------------------------------------------------------------------------------------------
#                                               Small helpers
# --------------------------------------------------------------------------------------------------------------------

def species_label(species):
    """Chemical formula with subscripts (and charges), e.g., 'CO2' -> 'CO$_2$', 'H-' -> 'H$^-$'."""
    charge = ''
    if species.endswith('-') or species.endswith('+'):
        species, charge = species[:-1], '$^{' + species[-1] + '}$'
    return re.sub(r'(\d+)', r'$_{\1}$', species) + charge


def _formula_math(species):
    ## Formula for use inside a math expression (e.g., X_{\rm CO_2}).
    return r'{\rm ' + re.sub(r'(\d+)', r'_{\1}', species.replace('-', '^-').replace('+', '^+')) + '}'


def species_colors(species):
    """Colours of the species, in the order of PALETTE (then PALETTE_DARK); background gases (H2, He) are grey."""
    colors, k = {}, 0
    for sp in species:
        if sp in colors:
            continue
        if sp in BACKGROUND_STYLES:
            colors[sp] = BACKGROUND_STYLES[sp][0]
            continue
        colors[sp] = (PALETTE + PALETTE_DARK)[k % 16]
        k += 1
    return colors


def bin_spectrum(wavelength, spectrum, R):
    """Bin a spectrum (or samples of spectra, with wavelengths along the last axis) to a resolving power R, by
    averaging the points in bins evenly spaced in log(wavelength). Returns (binned wavelengths, binned spectrum)."""
    wavelength = np.asarray(wavelength, dtype=float)
    spectrum = np.asarray(spectrum, dtype=float)
    order = np.argsort(wavelength)
    wavelength, spectrum = wavelength[order], spectrum[..., order]
    edges = np.exp(np.arange(np.log(wavelength[0]), np.log(wavelength[-1]) + 1. / R, 1. / R))
    starts = np.searchsorted(wavelength, edges[:-1], side='left')
    stops = np.searchsorted(wavelength, edges[1:], side='left')
    keep = stops > starts
    starts, counts = starts[keep], ( stops - starts )[keep]
    wb = np.add.reduceat(wavelength, starts) / counts
    sb = np.add.reduceat(spectrum, starts, axis=-1) / counts
    return wb, sb


def _depth_label(mode):
    return r'$F_{\rm p}/F_\star$ [ppm]' if 'occultations' in mode else 'Transit depth [ppm]'


def _mode_name(mode):
    return 'occultations' if 'occultations' in mode else 'transmission'


def _wavelength_axis(ax, xscale='linear', label=True):
    ax.set_xscale(xscale)
    if xscale == 'log':
        ax.xaxis.set_major_locator(ticker.LogLocator(base=10., subs=(1., 2., 3., 5.)))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:g}'))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    if label:
        ax.set_xlabel(r'Wavelength [$\mu$m]')


def _errorbar(ax, x, y, yerr, color, label=None, zorder=4, ms=None):
    ## Data points: filled markers with a thin white ring (no ring and smaller markers for dense data, where the rings
    ## would wash out the colour), error bars in a lighter tint of the same colour.
    dense = np.size(x) > 150
    ms = ( 2.6 if dense else 3.6 ) if ms is None else ms
    return ax.errorbar(x, y, yerr=yerr, fmt='o', ms=ms, color=color, mec='none' if dense else 'white', mew=0.45,
                       ecolor=to_rgba(color, 0.45 if dense else 0.55), elinewidth=0.8 if dense else 0.9, capsize=0,
                       zorder=zorder, label=label)


def _draw_model(ax, x, samples, color=INK, quantile_models=True, nrandom=50, rng=None, lw=1.4, zorder=5,
                band_zorder=2, label=None, horizontal=True):
    ## Median model and its uncertainty: 68% and 95% bands (quantile_models) or nrandom random draws. samples is
    ## (n, len(x)); with horizontal=False, the model is drawn as a function of y (x is then the vertical coordinate).
    ## The median line is drawn above the data points (zorder 4) and the bands below them.
    samples = np.atleast_2d(samples)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)     # NaN columns separate the instruments
        median = np.nanmedian(samples, axis=0)
    plot = ( lambda a, b, **kw: ax.plot(a, b, **kw) ) if horizontal else ( lambda a, b, **kw: ax.plot(b, a, **kw) )
    fill = ax.fill_between if horizontal else ax.fill_betweenx
    if samples.shape[0] > 1:
        if quantile_models:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                q = np.nanpercentile(samples, [2.5, 16., 84., 97.5], axis=0)
            fill(x, q[0], q[3], color=color, alpha=0.13, lw=0, zorder=band_zorder)
            fill(x, q[1], q[2], color=color, alpha=0.28, lw=0, zorder=band_zorder + 0.1)
        else:
            rng = np.random.default_rng() if rng is None else rng
            for i in rng.choice(samples.shape[0], size=min(nrandom, samples.shape[0]), replace=False):
                plot(x, samples[i], color=color, alpha=max(0.04, min(0.25, 6. / nrandom)), lw=0.6, zorder=band_zorder)
    return plot(x, median, color=color, lw=lw, zorder=zorder, label=label)


def _balanced_ncol(n, max_ncol=7):
    ## Number of legend columns that fills the rows evenly (e.g., 8 entries -> 2 rows of 4, not 7 + 1).
    rows = int(np.ceil(n / max_ncol))
    return int(np.ceil(n / max(rows, 1)))


def _legend_above(fig, handles, labels, top, ncol=None, fontsize=None):
    ## Legend in a row (or rows) above the panels, whose top edge is at figure fraction top.
    ncol = _balanced_ncol(len(handles)) if ncol is None else ncol
    return fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, top + 0.005), ncol=ncol,
                      fontsize=fontsize, handlelength=2.0, borderaxespad=0.)


def _legend_top(n, ncol=6, height=4.):
    ## Top of the panels (figure fraction) that leaves room for a legend of n entries above them.
    rows = int(np.ceil(n / max(ncol, 1)))
    return 1. - ( 0.25 + 0.2 * rows ) / height


def _format_value(med, lo, hi):
    ## Median with its asymmetric 68% interval, with a number of decimals set by the smallest error (2 significant digits).
    up, down = hi - med, med - lo
    errors = [e for e in (up, down) if e > 0] or [abs(med) * 1e-3 or 1.]
    ## Two significant digits of the smaller error, but at most one more decimal than needed for the larger one.
    decimals = int(max(0, min(-np.floor(np.log10(min(errors))) + 1, -np.floor(np.log10(max(errors))) + 2)))
    if decimals > 6 or abs(med) >= 1e5:
        return rf'${med:.2e}^{{+{up:.1e}}}_{{-{down:.1e}}}$'
    return rf'${med:.{decimals}f}^{{+{up:.{decimals}f}}}_{{-{down:.{decimals}f}}}$'


def _merge_segments(segments):
    ## Merge model segments [(wavelength (m,), samples (n, m)), ...] of several instruments into one model: duplicated
    ## wavelengths (overlapping instruments) are kept once, and NaNs are inserted in the gaps so they are not bridged.
    w = np.concatenate([s[0] for s in segments])
    y = np.concatenate([np.atleast_2d(s[1]) for s in segments], axis=1)
    w, idx = np.unique(w, return_index=True)
    y = y[:, idx]
    if len(w) < 3:
        return w, y
    step = np.diff(np.log(w))
    gaps = np.where(step > 20. * np.median(step))[0]
    if len(gaps) > 0:
        w = np.insert(w, gaps + 1, np.nan)
        y = np.insert(y, gaps + 1, np.nan, axis=1)
    return w, y


def _savefig(fig, pout, name, fmt):
    if pout is None:
        raise ValueError('No output folder (pout) to save the figure in.')
    path = os.path.join(pout, f'{name}.{fmt}')
    fig.savefig(path)
    return path


# --------------------------------------------------------------------------------------------------------------------
#                                     High-resolution data (results of highres_maps.py)
# --------------------------------------------------------------------------------------------------------------------

#: Diverging colours of detections: negative (orange), 0 (neutral), positive (blue).
DETECTION_CMAP = LinearSegmentedColormap.from_list('chatak_detection', ['#8a3410', '#eb6834', '#f3b79c', '#f4f3f0', '#9dc1ec',
                                                                        '#2a78d6', '#123c70'])
_KMS = r'km s$^{-1}$'
_DETECTION = r'Detection [$\sigma$, white noise]'


def _detection_image(fig, ax, x, y, values):
    limit = np.nanmax(np.abs(values))
    image = ax.pcolormesh(x, y, values, cmap=DETECTION_CMAP, vmin=-limit, vmax=limit, shading='nearest', rasterized=True)
    bar = fig.colorbar(image, ax=ax, pad=0.02, aspect=30)
    bar.outline.set_linewidth(0.6)
    return bar


@styled
def plot_velocity_map(result, mark=None, label=None):
    """Map of the detection in Kp and dv (from highres_maps.velocity_map), and its cut through the Kp of `mark`. mark: (Kp, dv) of
    the planet, e.g. the posterior medians (default: the highest point); label: a title. Returns the figure and the axes."""
    Kp, dv, z = result['Kp'], result['dv'], result['detection']
    best = highres_maps.peak(result)
    mark = best[:2] if mark is None else mark
    fig, (ax, cut) = plt.subplots(2, 1, figsize=(0.75 * WIDTH, 0.72 * WIDTH), sharex=True, layout='constrained',
                                  gridspec_kw={'height_ratios': [2.6, 1.]})
    _detection_image(fig, ax, dv, Kp, z).set_label(_DETECTION)
    ## Cross hairs that leave the planet visible
    width, height = np.ptp(dv), np.ptp(Kp)
    for lo, hi in ((dv[0], mark[1] - 0.09 * width), (mark[1] + 0.09 * width, dv[-1])):
        ax.plot([lo, hi], [mark[0]] * 2, color=INK, lw=0.8, ls=(0, (4, 3)))
    for lo, hi in ((Kp[0], mark[0] - 0.13 * height), (mark[0] + 0.13 * height, Kp[-1])):
        ax.plot([mark[1]] * 2, [lo, hi], color=INK, lw=0.8, ls=(0, (4, 3)))
    ax.set_ylabel(rf'$K_{{\rm p}}$ [{_KMS}]')
    ax.set_title(( f'{label}: ' if label else '' ) + rf'{"highest" if label else "Highest"} detection {best[2]:.1f}$\,\sigma$ at $K_{{\rm p}}$ = {best[0]:.0f}, $\Delta v$ = {best[1]:.0f} {_KMS}')
    ax.set_xlim(dv[0], dv[-1])
    ax.set_ylim(Kp[0], Kp[-1])
    row = np.argmin(np.abs(Kp - mark[0]))
    cut.axhspan(-1., 1., color=MUTED, alpha=0.25, lw=0)
    cut.plot(dv, z[row], color=PALETTE[0])
    cut.axvline(mark[1], color=INK, lw=0.8, ls=(0, (4, 3)), zorder=0)
    cut.set_xlabel(rf'$\Delta v$ [{_KMS}]')
    cut.set_ylabel(r'Detection [$\sigma$]')
    cut.text(0.015, 0.93, rf'$K_{{\rm p}}$ = {Kp[row]:.0f} {_KMS}', transform=cut.transAxes, va='top', color=INK2, fontsize=9)
    return fig, (ax, cut)


@styled
def plot_trail(result, Kp, dv=0., half_width=100., label=None):
    """Cross-correlation of each exposure (from highres_maps.trail) with the track of a planet with Kp and dv, and the sum of all
    exposures in its rest frame, within half_width (km/s) of the planet. Returns the figure and the axes."""
    v, phase = result['velocity'], result['phase']
    order = np.argsort(phase)
    fig, (ax, total) = plt.subplots(1, 2, figsize=(WIDTH, 0.45 * WIDTH), layout='constrained', gridspec_kw={'width_ratios': [1.45, 1.]})
    _detection_image(fig, ax, v, phase[order], result['detection'][order]).set_label(r'Detection per exposure [$\sigma$]')
    ## The track is between the two lines
    for side in (-1., 1.):
        ax.plot(Kp * np.sin(2. * np.pi * phase[order]) + dv + 12. * side, phase[order], color=INK, lw=0.9, ls=(0, (4, 3)))
    ax.set_xlim(v[0], v[-1])
    ax.set_ylim(phase.min(), phase.max())
    ax.set_xlabel(rf'Velocity relative to the star [{_KMS}]')
    ax.set_ylabel('Orbital phase')
    ax.set_title(label or 'Exposures')
    grid = dv + np.arange(-half_width, half_width + 0.5, 1.)
    z = highres_maps.coadd(result, Kp, grid)
    total.axhspan(-1., 1., color=MUTED, alpha=0.25, lw=0)
    total.plot(grid, z, color=PALETTE[0])
    total.axvline(dv, color=INK, lw=0.8, ls=(0, (4, 3)), zorder=0)
    total.set_xlim(grid[0], grid[-1])
    total.set_xlabel(rf'Velocity in the rest frame of the planet [{_KMS}]')
    total.set_ylabel(r'Sum of all exposures [$\sigma$]')
    total.set_title(rf'$K_{{\rm p}}$ = {Kp:.1f} {_KMS}')
    return fig, (ax, total)


@styled
def plot_components(result, used=None, linescale=None):
    """Detection and best line scale for different numbers of time patterns (from highres_maps.component_scan). used: the number
    used in the fit; linescale: that of the model. Returns the figure and the axes."""
    n = result['n_components']
    fig, (ax, scale) = plt.subplots(1, 2, figsize=(WIDTH, 0.4 * WIDTH), layout='constrained')
    ax.plot(n, result['expected'], color=INK2, ls='--', label='Expected from the model')
    ax.errorbar(n, result['detection'], yerr=1., color=PALETTE[0], marker='o', ms=5, lw=1.4, elinewidth=1., label='Data')
    ax.set_ylabel(r'Detection [$\sigma$, white noise]')
    ax.set_ylim(bottom=min(0., np.min(result['detection']) - 1.5))
    ax.legend(loc='lower left')
    scale.errorbar(n, result['scale'], yerr=result['scale_error'], color=PALETTE[0], marker='o', ms=5, lw=1.4, elinewidth=1.)
    if linescale is not None:
        scale.axhline(linescale, color=INK2, ls='--', lw=1.4, zorder=0)
    scale.set_ylabel('Best line scale')
    for a in (ax, scale):
        a.set_xlabel('Time patterns removed')
        a.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        a.xaxis.set_minor_locator(ticker.NullLocator())
        if used is not None:
            a.axvline(used, color=MUTED, lw=6., alpha=0.25, zorder=0)
    if used is not None:
        ax.set_title(f'Grey bar: {used}, used in the fit')
    return fig, (ax, scale)


@styled
def plot_noise_test(result):
    """Detections at velocities without a planet, compared with what the likelihood assumes, and the correlation of
    neighbouring pixels (from highres_maps.noise_test). Returns the figure and the axes."""
    z, factor = result['detection'], result['factor']
    fig, (ax, corr) = plt.subplots(1, 2, figsize=(WIDTH, 0.4 * WIDTH), layout='constrained')
    limit = max(4., 1.05 * np.max(np.abs(z)))
    x = np.linspace(-limit, limit, 400)
    ax.hist(z, bins=np.linspace(-limit, limit, 26), density=True, color=PALETTE[0], alpha=0.35, edgecolor='white', lw=1., label='Data')
    ax.plot(x, np.exp(-0.5 * x**2) / np.sqrt(2. * np.pi), color=INK2, ls='--', label='Independent pixels (assumed)')
    ax.plot(x, np.exp(-0.5 * ( x / factor )**2) / np.sqrt(2. * np.pi) / factor, color=PALETTE[0], label=f'Scatter {factor:.2f}')
    ax.set_ylim(top=0.58)
    ax.set_xlim(-limit, limit)
    ax.set_xlabel(r'Detection without a planet [$\sigma$, white noise]')
    ax.set_ylabel('Probability density')
    ratio = result.get('remaining', factor) / factor        # (1 / sqrt(noise_factor of the fit))
    ax.set_title(rf'True / quoted uncertainties: {factor * ratio:.2f} $\pm$ {ratio * result["factor_error"]:.2f}'
                 + ( '' if ratio == 1. else f' (noise factor {ratio**-2:.3g})' ))
    ax.legend(loc='upper left')
    lag = 1 + np.arange(result['correlation'].size)
    corr.axhline(0., color=INK2, lw=0.8)
    corr.vlines(lag, 0., result['correlation'], color=PALETTE[0], lw=2.)
    corr.plot(lag, result['correlation'], 'o', color=PALETTE[0], ms=6)
    corr.set_xlabel('Distance [pixels]')
    corr.set_ylabel('Correlation of the residuals')
    corr.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    corr.xaxis.set_minor_locator(ticker.NullLocator())
    return fig, (ax, corr)


# --------------------------------------------------------------------------------------------------------------------
#                                         Parameter labels (corner plots)
# --------------------------------------------------------------------------------------------------------------------

_PLAIN_LABELS = {
    'isotemp': r'$T_{\rm iso}$ [K]', 'Tatm': r'$T_{\rm atm}$ [K]', 'Tsurf': r'$T_{\rm surf}$ [K]', 'Tint': r'$T_{\rm int}$ [K]', 'Teq': r'$T_{\rm eq}$ [K]',
    'kappaIR': r'$\kappa_{\rm IR}$', 'gamma': r'$\gamma$', 'T0': r'$T_0$ [K]', 'alpha': r'$\alpha$',
    'a1': r'$a_1$', 'a2': r'$a_2$', 'b1': r'$b_1$', 'b2': r'$b_2$', 'log10P1': r'$\log_{10} P_1$',
    'log10P2': r'$\log_{10} P_2$', 'log10P3': r'$\log_{10} P_3$', 'log10Pset': r'$\log_{10} P_{\rm set}$', 'Tref': r'$T_{\rm ref}$ [K]',
    'Tbottom': r'$T_{\rm bottom}$ [K]', 'Ptop': r'$P_{\rm top}$ [bar]',
    'refP': r'$P_{\rm ref}$ [bar]', 'ctp': r'$P_{\rm cloud}$ [bar]', 'hazefac': r'$f_{\rm haze}$',
    'tauc': r'$\tau_{\rm cloud}$', 'cbp': r'$P_{\rm cloud,\,bottom}$ [bar]', 'cth': r'$\Delta_{\rm cloud}$ [$H$]',
    'rprs': r'$R_{\rm p}/R_\star$', 'rst': r'$R_\star$ [$R_\odot$]', 'mp': r'$M_{\rm p}$ [$M_\oplus$]',
    'surfgrav': r'$g$ [cm s$^{-2}$]', 'logZ': '[M/H]', 'CtoO': 'C/O', 'logPquench': r'$\log_{10} P_{\rm quench}$ [bar]',
    'fmetal': r'$f_{\rm metal}$', 'MMW': r'$\mu$ [amu]',
}


def parameter_label(name, petit_vmr=False, log10=False):
    """Axis label of a chatak parameter (or derived quantity); log10=True for a parameter plotted in log10."""
    def wrap(label):
        if not log10:
            return label
        units = re.search(r'\s(\[.*\])$', label)
        core = label[:units.start()] if units else label
        return r'$\log_{10}$ ' + core + ( ' ' + units.group(1) if units else '' )

    for prefix, symbol in (('line-log', 'X' if petit_vmr else 'w'), ('line-', 'X' if petit_vmr else 'w')):
        if name.startswith(prefix):
            sp, _, ins = name[len(prefix):].partition('_')
            core = rf'{symbol}_{_formula_math(sp)}'
            label = rf'$\log_{{10}}\,{core}$' if prefix == 'line-log' else rf'${core}$'
            return wrap(label + ( f' ({ins})' if ins else '' ))
    if name.startswith('log10X-'):
        return rf'$\log_{{10}}\,X_{_formula_math(name[7:])}$'
    if name.startswith('xi-'):
        return wrap(rf'$\xi_{_formula_math(name[3:])}$')
    if name.startswith('u-'):
        return wrap(rf'$u_{_formula_math(name[2:])}$')
    if name.startswith('MMW_'):
        return rf'$\mu$ ({name[4:]}) [amu]'
    ## Instrument-specific parameters: the instrument on a second line (keeps the corner plot labels short).
    if name.startswith('offset_'):
        return wrap('Offset [ppm]') + f'\n{name[7:]}'
    if name.startswith('sigma_w_'):
        return wrap(r'$\sigma_w$ [ppm]') + f'\n{name[8:]}'
    if name.split('_')[0] == 'linescale':
        return wrap(r'$\alpha$ (line scale)') + ( f"\n{' '.join(name.split('_')[1:])}" if '_' in name else '' )
    if name.startswith('GP_'):
        parts = name.split('_')
        return wrap(f'GP {parts[1]}') + '\n' + ' '.join(parts[2:])
    m = re.match(r'theta(\d+)_(.*)', name)
    if m:
        return wrap(rf'$\theta_{{{m.group(1)}}}$') + f'\n{m.group(2)}'
    m = re.match(r'(Tgrad|Tcs|Tls)(\d*)(_.*)?$', name)
    if m:
        return wrap(rf'${m.group(1)[0]}_{{\rm {m.group(1)[1:]}{m.group(2)}}}$' + ( ' [K]' if m.group(1) != 'Tgrad' else '' ))
    base, _, ins = name.partition('_')
    if base in _PLAIN_LABELS:
        return wrap(_PLAIN_LABELS[base] + ( f' ({ins})' if ins else '' ))
    return wrap(name)


# --------------------------------------------------------------------------------------------------------------------
#                                               Opacity contributions
# --------------------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def _continuum(prt, cia=True, rayleigh=True):
    ## Temporarily switch off the CIA and/or Rayleigh opacities of a pRT model.
    saved = (prt._gas_continuum_contributors, prt._rayleigh_species)
    if not cia:
        prt._gas_continuum_contributors = []
    if not rayleigh:
        prt._rayleigh_species = []
    try:
        yield
    finally:
        prt._gas_continuum_contributors, prt._rayleigh_species = saved


def contribution_spectra(mod, instrument, parameter_values, species=None, mode='only', include_continuum=True,
                         return_baseline=False):
    """Opacity contributions to the spectrum of a model.

    The atmosphere of the model is computed for the given parameter values; the spectrum is then re-computed with
    the same atmosphere (temperatures and mean molar masses), and the opacity sources switched on or off, using the
    opacities that are already loaded (no new pRT object is created).

    Parameters
    ----------
    mod : chatak.model
        Model object (``res.model`` for a retrieval).
    instrument : str
        Instrument whose model is used ('FORWARD' for forward models).
    parameter_values : dict
        Parameter values of the model.
    species : list of str or None
        Line species (chemical formulas, e.g., ['H2O', 'CO2']) whose contributions are computed; all if None.
    mode : 'only' or 'removed'
        'only': spectrum with the line opacity of each species alone (with the CIA and Rayleigh continuum if
        ``include_continuum``; without clouds), plus the CIA, Rayleigh (and haze) and gray cloud spectra alone.
        'removed': spectrum without the opacity of each species (and without the CIA, Rayleigh, and cloud).
    include_continuum : bool
        Include the CIA and Rayleigh opacities in the spectra of the species (mode='only').
    return_baseline : bool
        Also return the baseline of the species spectra: the spectrum without line opacities (the continuum, with
        include_continuum) for mode='only', and the total spectrum for mode='removed'.

    Returns
    -------
    wavelength : array
        Wavelengths (micron) of the model (native resolution).
    spectra : dict
        Spectra (ppm), with 'Total' and one entry per species and continuum source.
    baseline : array
        Baseline of the species spectra (ppm), if return_baseline.
    """
    if mode not in ('only', 'removed'):
        raise ValueError("mode must be 'only' or 'removed'.")
    if mod.data.code == 'bear-native':
        raise NotImplementedError("Contribution spectra are not implemented for code='bear-native' yet (BeAR's retrieval "
                                  "object computes the spectra); load the same data with code='bear' for them.")
    convolve = mod.convolve
    mod.convolve = False
    try:
        with _quiet():
            mod.generate_forward_models(dict(parameter_values), rebin=False)
    finally:
        mod.convolve = convolve
    if not mod.modelOK:
        raise ValueError('The model is invalid for these parameter values.')

    dd = mod.data_dict[instrument]
    prt = mod.models[instrument]
    emission = bool(dd['petitEmiss'])
    wavelength = np.copy(mod.model_spec[instrument]['wavelength'])
    total = np.copy(mod.model_spec[instrument]['spectrum'])
    ## The model may compute the spectrum of several instruments at once (share_spectra): keep the instrument's part.
    part = mod.native_indices(instrument)
    if mod.data.code == 'bear':
        return _bear_contribution_spectra(mod, instrument, prt, dd, wavelength, total, species, mode, include_continuum,
                                          return_baseline, part)
    rst_cm = ( parameter_values['rst'] * u.R_sun ).to(u.cm).value

    full = prt.mass_fractions
    params = dict(prt.model_parameters)
    bases = { key: chem.species_basename(key) for key in full }
    line_species = []
    for ls in prt.line_species:
        base = chem.species_basename(ls)
        if base not in line_species:
            line_species.append(base)
    if species is None:
        selected = list(line_species)
    else:
        selected = [chem.species_basename(sp) for sp in species]
        missing = [sp for sp in selected if sp not in line_species]
        if missing:
            raise ValueError(f'Species {missing} are not line species of instrument {instrument} ({line_species}).')

    saved = { key: getattr(prt, key, None) for key in ('mass_fractions', 'wavelengths', 'transit_radii', 'fluxes') }

    def run(keep, cia=True, rayleigh=True, cloud=True):
        prt.mass_fractions = { key: ( np.zeros_like(value) if ( bases[key] in line_species and bases[key] not in keep )
                                      else value ) for key, value in full.items() }
        pars = dict(params)
        if not cloud:
            pars['opaque_cloud_top_pressure'] = None
            pars['additional_absorption_opacities_function'] = None      # finite gray deck (clouds.py)
        with _continuum(prt, cia, rayleigh), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if emission:
                _, spectrum, _ = prt.calculate_emission_spectrum(**pars)
            else:
                _, spectrum, _ = prt.calculate_transmission_spectrum(**pars)
        spectrum = np.ravel(spectrum)[part]
        return spectrum if emission else ( spectrum / rst_cm )**2 * 1e6

    has_cia = len(prt.gas_continuum_contributors) > 0
    has_rayleigh = len(prt.rayleigh_species) > 0
    has_cloud = any(params.get(key, None) is not None for key in
                    ('opaque_cloud_top_pressure', 'additional_absorption_opacities_function', 'gray_cloud'))
    rayleigh_name = 'Rayleigh + haze' if dd['haze'] else 'Rayleigh'
    everything = set(line_species)

    spectra = {'Total': total}
    try:
        ## Emission: the planet flux is converted to Fp/Fs with the same (wavelength-dependent) factor as the total.
        scale = total / run(everything) if emission else 1.
        if mode == 'only':
            for sp in selected:
                spectra[sp] = scale * run({sp}, cia=include_continuum, rayleigh=include_continuum, cloud=False)
            if has_cia:
                spectra['CIA'] = scale * run(set(), rayleigh=False, cloud=False)
            if has_rayleigh:
                spectra[rayleigh_name] = scale * run(set(), cia=False, cloud=False)
            if has_cloud:
                spectra['Gray cloud'] = scale * run(set(), cia=False, rayleigh=False, cloud=True)
            if return_baseline:
                baseline = scale * run(set(), cia=include_continuum, rayleigh=include_continuum, cloud=False)
        else:
            for sp in selected:
                spectra[sp] = scale * run(everything - {sp})
            if has_cia:
                spectra['CIA'] = scale * run(everything, cia=False)
            if has_rayleigh:
                spectra[rayleigh_name] = scale * run(everything, rayleigh=False)
            if has_cloud:
                spectra['Gray cloud'] = scale * run(everything, cloud=False)
            baseline = np.copy(total)
    finally:
        for key, value in saved.items():
            setattr(prt, key, value)
    if return_baseline:
        return wavelength, spectra, baseline
    return wavelength, spectra


def _bear_contribution_spectra(mod, instrument, bear, dd, wavelength, total, species, mode, include_continuum,
                               return_baseline, part=slice(None)):
    ## contribution_spectra for BeAR models: the spectrum is re-computed with the last atmosphere and the VMRs of the
    ## removed line species set to zero (the mean molecular weight is kept, see BeARSpectralModel).
    full = bear.last['vmr']
    params = dict(bear.model_parameters)
    line_species = list(dict.fromkeys(bear.line_species))
    if species is None:
        selected = list(line_species)
    else:
        selected = list(species)
        missing = [sp for sp in selected if sp not in line_species]
        if missing:
            raise ValueError(f'Species {missing} are not line species of instrument {instrument} ({line_species}).')
    last = bear.last

    def run(keep, cia=True, rayleigh=True, cloud=True):
        vmr = { sp: ( np.zeros_like(x) if ( sp in line_species and sp not in keep ) else x ) for sp, x in full.items() }
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _, spectrum = bear.calculate_spectrum(vmr=vmr, cia=cia, rayleigh=rayleigh, cloud=cloud)
        return spectrum[part]

    has_cia = len(bear.cia) > 0
    has_rayleigh = len(bear.rayleigh_species) > 0
    has_cloud = any(params.get(key, None) is not None for key in
                    ('opaque_cloud_top_pressure', 'additional_absorption_opacities_function', 'gray_cloud'))
    rayleigh_name = 'Rayleigh + haze' if dd['haze'] else 'Rayleigh'
    everything = set(line_species)

    spectra = {'Total': total}
    try:
        if mode == 'only':
            for sp in selected:
                spectra[sp] = run({sp}, cia=include_continuum, rayleigh=include_continuum, cloud=False)
            if has_cia:
                spectra['CIA'] = run(set(), rayleigh=False, cloud=False)
            if has_rayleigh:
                spectra[rayleigh_name] = run(set(), cia=False, cloud=False)
            if has_cloud:
                spectra['Gray cloud'] = run(set(), cia=False, rayleigh=False, cloud=True)
            if return_baseline:
                baseline = run(set(), cia=include_continuum, rayleigh=include_continuum, cloud=False)
        else:
            for sp in selected:
                spectra[sp] = run(everything - {sp})
            if has_cia:
                spectra['CIA'] = run(everything, cia=False)
            if has_rayleigh:
                spectra[rayleigh_name] = run(everything, rayleigh=False)
            if has_cloud:
                spectra['Gray cloud'] = run(everything, cloud=False)
            baseline = np.copy(total)
    finally:
        bear.last = last
    if return_baseline:
        return wavelength, spectra, baseline
    return wavelength, spectra


# --------------------------------------------------------------------------------------------------------------------
#                                           Shared figure builders
# --------------------------------------------------------------------------------------------------------------------

def _line_species(data):
    ## Line species (chemical formulas) of all instruments, in the order of the priors.
    out = []
    for ins in data.instruments + data.highres_instruments:
        for ls in data.data_dict[ins]['line_species']:
            base = chem.species_basename(ls)
            if base not in out:
                out.append(base)
    return out


def _cloud_bottom(data, model, ins, values):
    ## Bottom pressure [bar] of instrument ins's finite gray deck for the parameter values, or None (opaque or no deck).
    dd = data.data_dict[ins]
    if not ( dd['gray_cloud'] and dd.get('cloud_tau', False) ):
        return None
    ctp = values['ctp' + model.ctp_inames[ins]]
    bottom = dd.get('cloud_bottom', None)
    cbp = values['cbp' + model.cbp_inames[ins]] if bottom == 'cbp' else None
    cth = values['cth' + model.cth_inames[ins]] if bottom == 'cth' else None
    return clouds.cloud_bottom_pressure(ctp, cbp=cbp, cth=cth)


def _atmosphere_figure(profiles, species, colors, quantile_models=True, nrandom=50, rng=None, cloud_top=None,
                       width_ratios=(2.5, 1.), xlim=None, figsize=None, cloud_bottom=None):
    ## Mixing ratios (left) and temperature (right) as a function of pressure. profiles has 'pressures' (nl,),
    ## 'temperatures' (n, nl), and 'vmr' {species: (n, nl)}; cloud_top (bar) is drawn as a horizontal line, and a
    ## finite deck (cloud_bottom, bar) as a shaded band between its top and bottom.
    pressures = profiles['pressures']
    figsize = (WIDTH, 0.52 * WIDTH) if figsize is None else figsize
    fig = plt.figure(figsize=figsize)
    ncol = _balanced_ncol(len(species) + ( cloud_top is not None ))
    top = _legend_top(len(species) + ( cloud_top is not None ), ncol=ncol, height=figsize[1])
    gs = fig.add_gridspec(1, 2, width_ratios=width_ratios, wspace=0.05, top=top, bottom=0.12, left=0.09, right=0.98)
    ax_vmr = fig.add_subplot(gs[0])
    ax_t = fig.add_subplot(gs[1], sharey=ax_vmr)

    handles, labels, lowest = [], [], []
    for sp in species:
        vmr = np.atleast_2d(profiles['vmr'][sp])
        color, ls = BACKGROUND_STYLES.get(sp, (colors[sp], '-'))
        line, = _draw_model(ax_vmr, pressures, vmr, color=color, quantile_models=quantile_models, nrandom=nrandom,
                            rng=rng, lw=1.6, horizontal=False)
        line.set_linestyle(ls)
        handles.append(Line2D([], [], color=color, ls=ls, lw=1.6))
        labels.append(species_label(sp))
        positive = vmr[vmr > 0]
        if positive.size:
            lowest.append(np.nanpercentile(positive, 1.))
    _draw_model(ax_t, pressures, np.atleast_2d(profiles['temperatures']), color=INK, quantile_models=quantile_models,
                nrandom=nrandom, rng=rng, lw=1.6, horizontal=False)

    if cloud_top is not None:
        for ax in (ax_vmr, ax_t):
            ax.axhline(cloud_top, color=MUTED, ls=(0, (6, 2, 1, 2)), lw=1.0, zorder=1)
            if cloud_bottom is not None:
                ax.axhspan(cloud_top, cloud_bottom, color=MUTED, alpha=0.15, lw=0, zorder=0)
        if cloud_bottom is None:
            handles.append(Line2D([], [], color=MUTED, ls=(0, (6, 2, 1, 2)), lw=1.0))
            labels.append('Cloud top')
        else:
            handles.append(Patch(facecolor=MUTED, alpha=0.3, edgecolor=MUTED, ls=(0, (6, 2, 1, 2)), lw=1.0))
            labels.append('Cloud')

    ax_vmr.set_xscale('log')
    ax_vmr.set_yscale('log')
    if xlim is None:
        lo = max(min(lowest) / 3. if lowest else 1e-12, 1e-30)
        xlim = (10**np.floor(np.log10(lo)), 1.5)
    ax_vmr.set_xlim(xlim)
    ax_vmr.set_ylim(np.max(pressures), np.min(pressures))
    ax_vmr.set_xlabel('Volume mixing ratio')
    ax_vmr.set_ylabel('Pressure [bar]')
    ax_vmr.xaxis.set_major_locator(ticker.LogLocator(base=10., numticks=8))
    ax_vmr.xaxis.set_minor_locator(ticker.LogLocator(base=10., subs=np.arange(2, 10) * 0.1, numticks=100))
    ax_vmr.xaxis.set_minor_formatter(ticker.NullFormatter())
    decades = np.log10(np.max(pressures) / np.min(pressures))
    if decades <= 7:
        ## Labels every decade, minor ticks at 2-9 x 10^n
        ax_vmr.yaxis.set_major_locator(ticker.LogLocator(base=10., numticks=20))
        ax_vmr.yaxis.set_minor_locator(ticker.LogLocator(base=10., subs=np.arange(2, 10) * 0.1, numticks=100))
    else:
        ## Long pressure ranges: labels every other decade, minor ticks at the other decades
        ax_vmr.yaxis.set_major_locator(ticker.LogLocator(base=10., numticks=7))
        ax_vmr.yaxis.set_minor_locator(ticker.LogLocator(base=10., subs=(1.,), numticks=100))
    ax_vmr.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax_t.set_xlabel('Temperature [K]')
    ax_t.tick_params(labelleft=False)
    ax_t.xaxis.set_major_locator(ticker.MaxNLocator(4, prune=None))
    _legend_above(fig, handles, labels, top, ncol=ncol)
    return fig, (ax_vmr, ax_t)


def _fill_ranks(curves):
    ## Drawing order of the filled contributions: the largest (by median) at the back, so the smaller ones stay visible.
    ## curves is {name: [spectrum, ...]} (one spectrum per instrument).
    medians = { name: np.nanmedian(np.concatenate([np.ravel(c) for c in spectra]))
                for name, spectra in curves.items() if name != 'Total' }
    return { name: rank for rank, name in enumerate(sorted(medians, key=medians.get, reverse=True)) }


def _ylim_from_curves(ax, extra=None, margin=0.05):
    ## y-limits from the lines only (the fills below the spectra go down to zero and are ignored), extended to include
    ## extra [(lower, upper) arrays] (e.g., the data with their error bars).
    ax.relim()                  # Collections (fills, error bars) are not included
    ax.autoscale_view(scalex=False, scaley=True)
    lo, hi = ax.get_ylim()
    for lower, upper in ( extra or [] ):
        pad = margin * ( hi - lo )
        lo, hi = min(lo, np.nanmin(lower) - pad), max(hi, np.nanmax(upper) + pad)
    ax.set_ylim(lo, hi)


def _fills_to_baseline(name, colors, removed):
    ## True if the fill of this contribution goes to the baseline (the species in mode 'only'; all sources in mode
    ## 'removed'), False if it goes down to zero (the continuum sources in mode 'only').
    if name == 'Total':
        return False
    return removed or name in colors


def _contribution_axes(ax, wavelength, spectra, colors, R_bin=None, lw=1.2, removed=False, fill_below=False,
                       fill_alpha=0.5, fill_ranks=None, baseline=None):
    ## Draw the contribution spectra (from contribution_spectra) on ax; returns the legend entries. With removed=True
    ## (mode='removed'), the labels say which opacity source is removed.
    ## fill_below=True fills the area of each contribution with its colour (as in petitRADTRANS'
    ## plot_opacity_contributions), in the order of fill_ranks (rank 0 at the back): between the spectrum and the
    ## baseline (from contribution_spectra) for the species in mode 'only' and all sources in mode 'removed', so that
    ## the coloured area is the part of the spectrum due to that source; down to zero for the continuum sources
    ## (CIA, Rayleigh, cloud) in mode 'only'.
    handles, labels = [], []
    if baseline is not None and R_bin is not None:
        baseline = bin_spectrum(wavelength, baseline, R_bin)[1]
    for name, spectrum in spectra.items():
        w, s = (wavelength, spectrum) if R_bin is None else bin_spectrum(wavelength, spectrum, R_bin)
        if name == 'Total':
            color, ls, width, z = INK, '-', lw + 0.4, 6
        elif name == 'CIA':
            (color, ls), width, z = CONTINUUM_STYLES['CIA'], lw, 3
        elif name.startswith('Rayleigh'):
            (color, ls), width, z = CONTINUUM_STYLES['Rayleigh'], lw + 0.2, 3
        elif name == 'Gray cloud':
            (color, ls), width, z = CONTINUUM_STYLES['Cloud'], lw, 3
        else:
            color, ls, width, z = colors[name], '-', lw, 4
        if fill_below and name != 'Total':
            to_baseline = baseline is not None and _fills_to_baseline(name, colors, removed)
            alpha = fill_alpha if to_baseline or name in colors else 0.6 * fill_alpha   # lighter grey continuum
            z = 1. + 0.01 * ( fill_ranks or {} ).get(name, 0)
            ax.fill_between(w, s, baseline if to_baseline else 0., color=color, alpha=alpha, lw=0, zorder=z)
            ax.plot(w, s, color=color, ls=ls, lw=0.8, zorder=z + 0.005)
            handles.append(Patch(facecolor=to_rgba(color, alpha), edgecolor=color, lw=0.8, ls=ls))
        else:
            ax.plot(w, s, color=color, ls=ls, lw=width, zorder=z)
            handles.append(Line2D([], [], color=color, ls=ls, lw=width))
        label = species_label(name) if name in colors else name
        labels.append('Without ' + label if ( removed and name != 'Total' ) else label)
    return handles, labels


def _corner_figure(samples, labels, color=None, bins=30, truths=None, points=False):
    ## Corner plot of samples (n, k) with 1- and 2-sigma contours (or, with points=True, e.g. for priors, the samples as
    ## faint points) and the median and 68% interval in the titles.
    import corner
    color = PALETTE[0] if color is None else color
    k = samples.shape[1]
    size = float(np.clip(1.55 * k + 0.8, 4., 18.))
    fig = plt.figure(figsize=(size, size))
    style = dict(plot_datapoints=True, plot_contours=False, plot_density=False,
                 data_kwargs={'ms': 1.5, 'alpha': min(0.4, max(0.05, 400. / len(samples))), 'mec': 'none'}) if points \
            else dict(plot_datapoints=False, plot_density=False, fill_contours=True, smooth=1.0,
                      levels=(1. - np.exp(-0.5), 1. - np.exp(-2.)), contour_kwargs={'linewidths': 1.0})
    fig = corner.corner(samples, fig=fig, labels=labels, color=color, bins=bins, quantiles=(0.16, 0.5, 0.84),
                        max_n_ticks=4, labelpad=0.08, label_kwargs={'fontsize': 10.5}, hist_kwargs={'lw': 1.3},
                        truths=truths, truth_color=INK2, **style)
    axes = np.array(fig.axes).reshape(k, k)
    for i in range(k):
        lo, med, hi = np.nanpercentile(samples[:, i], [16., 50., 84.])
        axes[i, i].set_title(_format_value(med, lo, hi), fontsize=9.5, loc='center', pad=5)
        for ax in axes[i, :i + 1]:
            ax.tick_params(labelsize=8.5, direction='in', top=True, right=True, which='both')
            ax.minorticks_off()
    for line in fig.findobj(Line2D):
        if line.get_linestyle() == '--':
            line.set_linewidth(0.9)
    return fig, axes


# --------------------------------------------------------------------------------------------------------------------
#                                               Forward models
# --------------------------------------------------------------------------------------------------------------------

class ForwardPlots(object):
    """Plots of a chatak forward model.

    Parameters
    ----------
    data : chatak.load
        Load object in 'forward-transmission' or 'forward-occultations' mode.
    parameter_values : dict or None
        Parameter values to use instead of the (fixed) values of the priors.
    figure_format : str
        Format of the saved figures (e.g., 'png' or 'pdf').

    Main methods
    ------------
    spectrum(R_bin=None, xscale='linear')
        Transmission or occultation (secondary eclipse) spectrum.
    atmosphere(species=None)
        Mixing ratios (left) and temperature (right) as a function of pressure.
    opacity_contributions(species=None, mode='only')
        Contributions of the opacity sources to the spectrum.
    """
    def __init__(self, data, parameter_values=None, figure_format='png'):
        from .chatak import model
        if 'FORWARD' not in data.instruments:
            raise ValueError('ForwardPlots needs a load object in forward mode; use RetrievalPlots for retrievals.')
        self.data = data
        self.pout = data.pout
        self.figure_format = figure_format
        self.instrument = 'FORWARD'
        self.model = model(data)
        self.parameters = { name: prior['hyperparameters'] for name, prior in data.priors.items() }
        if parameter_values is not None:
            self.parameters.update(parameter_values)
        self.mode = 'occultations' if data.data_dict[self.instrument]['petitEmiss'] else 'transmission'

        with _quiet():
            self.model.generate_forward_models(dict(self.parameters), rebin=False)
        if not self.model.modelOK:
            raise ValueError('The forward model is invalid for these parameter values.')
        self.wavelength = np.copy(self.model.model_spec[self.instrument]['wavelength'])
        self.model_spectrum = np.copy(self.model.model_spec[self.instrument]['spectrum'])
        self.profiles = self.model.current_atmosphere(self.instrument)
        self.line_species = _line_species(data)
        self.colors = species_colors(self.line_species + list(self.profiles['vmr'].keys()))

    def _save(self, fig, name, save):
        if save:
            _savefig(fig, self.pout, name, self.figure_format)

    @styled
    def spectrum(self, R_bin=None, xscale='linear', ax=None, save=False):
        """Plot the forward model spectrum.

        Parameters
        ----------
        R_bin : float or None
            If given, the spectrum binned to this resolving power is drawn on top of the native one.
        xscale : 'linear' or 'log'
            Scale of the wavelength axis.
        ax : matplotlib Axes or None
            Axes to draw on (a new figure is created if None).
        save : bool
            Save the figure as <pout>/forward_spectrum.<format>.
        """
        fig, ax = plt.subplots(figsize=(WIDTH, 0.42 * WIDTH)) if ax is None else (ax.figure, ax)
        if R_bin is None:
            ax.plot(self.wavelength, self.model_spectrum, color=INK, lw=1.0)
        else:
            ax.plot(self.wavelength, self.model_spectrum, color=MUTED, lw=0.6, alpha=0.6, label='Native resolution')
            wb, sb = bin_spectrum(self.wavelength, self.model_spectrum, R_bin)
            ax.plot(wb, sb, color=INK, lw=1.5, label=f'R = {R_bin:g}')
            ax.legend(loc='lower right', bbox_to_anchor=(1., 1.), ncol=2, borderaxespad=0.2)
        _wavelength_axis(ax, xscale)
        ax.set_xlim(np.min(self.wavelength), np.max(self.wavelength))
        ax.set_ylabel(_depth_label(self.mode))
        self._save(fig, 'forward_spectrum', save)
        return fig, ax

    @styled
    def atmosphere(self, species=None, background=('H2', 'He'), xlim=None, width_ratios=(2.5, 1.), save=False):
        """Plot the mixing ratios (left) and the temperature (right) as a function of pressure.

        Parameters
        ----------
        species : list of str or None
            Species (chemical formulas) to plot; by default, the line species and the background gases.
        background : tuple of str
            Background gases plotted (in grey) when species is None.
        xlim : tuple or None
            Limits of the mixing ratio axis.
        width_ratios : tuple
            Relative widths of the mixing ratio and temperature panels.
        save : bool
            Save the figure as <pout>/forward_atmosphere.<format>.
        """
        species = _default_species(species, self.line_species, background, self.profiles['vmr'])
        profiles = {'pressures': self.profiles['pressures'], 'temperatures': self.profiles['temperatures'],
                    'vmr': { sp: self.profiles['vmr'][sp] for sp in species }}
        fig, axes = _atmosphere_figure(profiles, species, self.colors, cloud_top=self._cloud_top(),
                                       cloud_bottom=_cloud_bottom(self.data, self.model, self.instrument, self.parameters),
                                       width_ratios=width_ratios, xlim=xlim)
        self._save(fig, 'forward_atmosphere', save)
        return fig, axes

    def _cloud_top(self):
        if not self.data.data_dict[self.instrument]['gray_cloud']:
            return None
        return self.parameters['ctp' + self.model.ctp_inames[self.instrument]]


    @styled
    def opacity_contributions(self, species=None, mode='only', include_continuum=True, R_bin=None, xscale='linear',
                              fill_below=False, fill_alpha=0.5, ax=None, save=False):
        """Plot the contributions of the opacity sources to the spectrum (see :func:`contribution_spectra`).

        Parameters
        ----------
        species : list of str or None
            Line species (chemical formulas) to show; all if None.
        mode : 'only' or 'removed'
            Spectrum with each opacity source alone ('only') or without it ('removed').
        include_continuum : bool
            Include the CIA and Rayleigh opacities in the spectra of the species (mode='only').
        R_bin : float or None
            Bin the spectra to this resolving power.
        xscale : 'linear' or 'log'
            Scale of the wavelength axis.
        fill_below : bool
            Fill the area below the spectrum of each opacity source with its colour (the total stays a line), as in
            petitRADTRANS' plot_opacity_contributions.
        fill_alpha : float
            Opacity of the fills (fill_below=True).
        save : bool
            Save the figure as <pout>/forward_opacity_contributions.<format>.
        """
        wavelength, spectra, baseline = contribution_spectra(self.model, self.instrument, self.parameters,
                                                             species=species, mode=mode,
                                                             include_continuum=include_continuum, return_baseline=True)
        if ax is None:
            figsize = (WIDTH, 0.45 * WIDTH)
            fig = plt.figure(figsize=figsize)
            ncol = _balanced_ncol(len(spectra))
            top = _legend_top(len(spectra), ncol=ncol, height=figsize[1])
            ax = fig.add_axes([0.09, 0.13, 0.89, top - 0.13])
        else:
            fig, top, ncol = ax.figure, None, None
        handles, labels = _contribution_axes(ax, wavelength, spectra, self.colors, R_bin=R_bin, removed=mode == 'removed',
                                             fill_below=fill_below, fill_alpha=fill_alpha, baseline=baseline,
                                             fill_ranks=_fill_ranks({ k: [v] for k, v in spectra.items() }))
        if fill_below:
            _ylim_from_curves(ax)
        if top is not None:
            _legend_above(fig, handles, labels, top, ncol=ncol)
        else:
            ax.legend(handles, labels, ncol=3)
        _wavelength_axis(ax, xscale)
        ax.set_xlim(np.min(wavelength), np.max(wavelength))
        ax.set_ylabel(_depth_label(self.mode))
        self._save(fig, 'forward_opacity_contributions', save)
        return fig, ax


def _default_species(species, line_species, background, vmr):
    ## Species shown in the atmosphere plots: the line species and the background gases, or the given ones.
    if species is None:
        species = list(line_species) + [sp for sp in background if sp in vmr and sp not in line_species]
    species = [chem.species_basename(sp) if sp not in vmr else sp for sp in species]
    missing = [sp for sp in species if sp not in vmr]
    if missing:
        raise ValueError(f'Species {missing} are not in the model atmosphere ({sorted(vmr)}).')
    return species


# --------------------------------------------------------------------------------------------------------------------
#                                                  Retrievals
# --------------------------------------------------------------------------------------------------------------------

class RetrievalPlots(object):
    """Plots of a chatak retrieval (similar to krithika's julietPlots).

    Models are computed for ``nsamples`` random posterior samples (once for all instruments and all plots), and
    cached in the output folder so that later calls (and later sessions) do not compute them again.

    Parameters
    ----------
    res : chatak.fit
        Fit object (``res = data.fit(...)``).
    nsamples : int
        Number of posterior samples used for the models (median model, credible bands, random models).
    seed : int or None
        Seed of the random number generator (choice of posterior samples, prior samples).
    cache : bool
        Save (and re-use) the models in <pout>/<sampler prefix>plot_models_<nsamples>.pkl.
    figure_format : str
        Format of the saved figures (e.g., 'png' or 'pdf').

    Main methods
    ------------
    full_model(instruments=None, quantile_models=True, nrandom=50, show_components=False)
        Data with the full fitted model (atmosphere + offset + linear + non-linear + GP models) and the residuals.
    detrended_spectrum(instruments=None, one_plot=True, highres=True, R_bin=None)
        Detrended data with the atmospheric model (optionally at high resolution).
    gp(instruments=None, highres=True)
        Data minus all other models, with the GP model.
    corner(params=None, derived=True)
        Corner plot of the posterior, with derived quantities.
    prior_corner(nsamples=5000, derived=True)
        Corner plot of the prior, with the same derived quantities.
    atmosphere(species=None)
        Mixing ratio and temperature profiles.
    opacity_contributions(species=None, mode='only')
        Opacity contributions of the posterior median model.
    velocity_map(species=None), trail(species=None), components(), noise_test()
        High-resolution data with the posterior median model: detection in Kp and dv, cross-correlation of each exposure, dependence
        on the number of time patterns, and a test of the noise that the likelihood assumes.
    """
    _skip = ('unnamed', 'loglike')

    def __init__(self, res, nsamples=200, seed=None, cache=True, figure_format='png'):
        self.res = res
        self.data = res.data
        self.model = res.model
        self.pout = res.pout
        self.instruments = list(self.data.instruments)
        self.nsamples = int(nsamples)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.cache = cache
        self.figure_format = figure_format

        ## Posterior samples: output names (corner plots) and prior names (models).
        self.posterior = res.posteriors['posterior_samples']
        self.internal = self.model.internal_parameter_names(self.posterior)
        self.nposterior = len(self.posterior['loglike']) if 'loglike' in self.posterior else \
                          len(next(v for k, v in self.posterior.items() if k not in self._skip))
        self.fixed = { name: prior['hyperparameters'] for name, prior in self.data.priors.items()
                       if prior['distribution'].lower() == 'fixed' }

        self.atmosphere_instruments = [ins for ins in self.instruments
                                       if self.data.data_dict[ins]['temperature_profile'] is not None]
        ## Only high-resolution data have an atmosphere: atmosphere() and the derived quantities use theirs.
        self.highres_atmosphere = [] if self.atmosphere_instruments else list(self.data.highres_instruments)
        self.atmosphere_instruments += self.highres_atmosphere
        self.instrument_colors = { ins: PALETTE[i % len(PALETTE)] for i, ins in enumerate(self.instruments) }
        self.line_species = _line_species(self.data)
        self.colors = species_colors(self.line_species)
        self._models = None
        self._highres = None

    # ----------------------------------------------------------------------------------------- parameters
    def _parameters(self, i):
        ## Parameter values (prior names) of posterior sample i, with the fixed parameters.
        p = dict(self.fixed)
        for name, values in self.internal.items():
            if name not in self._skip:
                p[name] = values[i]
        return p

    @property
    def median_parameters(self):
        """Posterior median parameter values (or, if they give an invalid model, the maximum-likelihood sample)."""
        if getattr(self, '_median_parameters', None) is None:
            p = dict(self.fixed)
            for name, values in self.internal.items():
                if name not in self._skip:
                    p[name] = np.median(values)
            with _quiet():
                self.model.generate_forward_models(dict(p), rebin=True)
            if not self.model.modelOK and 'loglike' in self.posterior:
                p = self._parameters(int(np.argmax(self.posterior['loglike'])))
            self._median_parameters = p
        return dict(self._median_parameters)

    @property
    def reference_pressure(self):
        """Reference pressure (bar) of the derived quantities: refP, or its posterior median if it is fitted."""
        if 'refP' in self.internal:
            return float(np.median(self.internal['refP']))
        if 'refP' in self.data.priors:
            return float(self.data.priors['refP']['hyperparameters'])
        return None

    def _global_atmosphere(self):
        ## True if all modelled instruments share the same atmosphere (no instrument-specific atmospheric priors).
        m = self.model
        for names in (m.line_inames, m.tp_inames, m.ctp_inames, m.haze_inames, *m.chem_inames.values(),
                      getattr(m, 'tauc_inames', {}), getattr(m, 'cbp_inames', {}), getattr(m, 'cth_inames', {})):
            if any(names.get(ins, '') != '' for ins in self.atmosphere_instruments):
                return False
        return True

    def _global_chemistry(self):
        ## True if the mean molecular weight is the same for all modelled instruments: no instrument-specific chemistry
        ## priors (and, with equilibrium chemistry, which depends on the temperature, no instrument-specific profiles).
        m = self.model
        groups = [m.line_inames, *m.chem_inames.values()] + ( [m.tp_inames] if self.data.chemistry != 'free' else [] )
        for names in groups:
            if any(names.get(ins, '') != '' for ins in self.atmosphere_instruments):
                return False
        return True

    def _instruments(self, instruments, atmosphere=False):
        if instruments is None:
            instruments = list(self.atmosphere_instruments if atmosphere else self.instruments)
        elif isinstance(instruments, str):
            instruments = [instruments]
        unknown = [ins for ins in instruments if ins not in self.instruments + ( self.highres_atmosphere if atmosphere else [] )]
        if unknown:
            raise ValueError(f'Unknown instruments {unknown}; available: {self.instruments}.')
        if atmosphere:
            if len(instruments) == 0:
                raise ValueError('No instrument has an atmospheric model.')
            no_model = [ins for ins in instruments if ins not in self.atmosphere_instruments]
            if no_model:
                raise ValueError(f'Instruments {no_model} have no atmospheric model.')
        return list(instruments)

    def _save(self, fig, name, save):
        if save:
            _savefig(fig, self.pout, name, self.figure_format)

    # ----------------------------------------------------------------------------------------- model samples
    def _cache_path(self, kind):
        return os.path.join(self.pout, f'{self.res.sampler_prefix}plot_{kind}_{self.nsamples}.pkl')

    def _load_cache(self, kind):
        path = self._cache_path(kind)
        if not ( self.cache and os.path.exists(path) ):
            return None
        with open(path, 'rb') as f:
            out = pickle.load(f)
        if out.get('version') != CACHE_VERSION or out.get('nposterior') != self.nposterior or \
           out.get('instruments') != self.instruments:
            return None
        return out

    def _write_cache(self, kind, out):
        if self.cache and self.pout is not None:
            with open(self._cache_path(kind), 'wb') as f:
                pickle.dump(out, f)

    @property
    def models(self):
        """Models at the data resolution for the random posterior samples: for each instrument, the atmospheric model
        ('atm'), offset, linear ('lm'), non-linear ('nlm') and GP ('gp') models, the continuum of the 'crosscorr'
        likelihood ('continuum'), the deterministic model ('det' = atm + offset + lm + nlm + continuum), sigma_w, and the atmospheric structure ('atmosphere')."""
        if self._models is None:
            self._models = self._load_cache('models')
        if self._models is None:
            self._models = self._compute_models()
            self._write_cache('models', self._models)
        return self._models

    def _compute_models(self):
        nsamples = min(self.nsamples, self.nposterior)
        idx = np.sort(self.rng.choice(self.nposterior, size=nsamples, replace=False))
        keys = ('atm', 'det', 'lm', 'nlm', 'gp', 'offset', 'sigma_w', 'continuum')
        out = { ins: { key: [] for key in keys } for ins in self.instruments }
        atmospheres = { ins: [] for ins in self.atmosphere_instruments }
        used = []
        print(f'Computing the models of {nsamples} posterior samples (cached for later calls)...')
        for i in tqdm(idx):
            p = self._parameters(i)
            with _quiet():
                self.model.generate_forward_models(p, rebin=True)
            if not self.model.modelOK:
                continue
            used.append(i)
            for ins in self.instruments:
                ms, dd = self.model.model_spec[ins], self.data.data_dict[ins]
                det = np.copy(ms['deterministic'])
                zeros = np.zeros_like(det)
                gp = zeros
                if dd['has_GP']:
                    self.model.residuals = self.data.depth[ins] - det
                    _, gp, _ = self.model.get_GP_plus_deterministic_model(p, ins)
                    gp = np.copy(gp)
                out[ins]['atm'].append(np.copy(ms['spectrum']))
                out[ins]['det'].append(det)
                out[ins]['lm'].append(np.copy(ms['LM']) if dd['has_LM'] else zeros)
                out[ins]['nlm'].append(np.copy(ms['NLM']) if dd['has_NLM'] else zeros)
                out[ins]['gp'].append(gp)
                out[ins]['continuum'].append(np.copy(ms['continuum']) if ins in self.model.continuum_filters else zeros)
                out[ins]['offset'].append(float(p['offset_' + ins]))
                out[ins]['sigma_w'].append(float(p['sigma_w_' + ins]))
            for ins in self.atmosphere_instruments:
                atmospheres[ins].append(self.model.get_atmosphere(p, instrument=ins) if ins in self.highres_atmosphere
                                        else self.model.current_atmosphere(ins))
        if len(used) == 0:
            raise RuntimeError('None of the posterior samples gives a valid model.')
        for ins in self.instruments:
            out[ins] = { key: np.array(value) for key, value in out[ins].items() }
            if ins in atmospheres:
                out[ins]['atmosphere'] = _stack_atmospheres(atmospheres[ins])
        for ins in self.highres_atmosphere:
            out[ins] = {'atmosphere': _stack_atmospheres(atmospheres[ins])}
        return {'version': CACHE_VERSION, 'indices': np.array(used), 'nposterior': self.nposterior,
                'instruments': self.instruments, 'samples': out}

    @property
    def highres_models(self):
        """Atmospheric models at the native (model) resolution for the same posterior samples as :attr:`models`:
        {instrument: {'wavelength': (m,), 'atm': (n, m)}}."""
        if self._highres is None:
            self._highres = self._load_cache('highres')
            if self._highres is not None and not np.array_equal(self._highres['indices'], self.models['indices']):
                self._highres = None
        if self._highres is None:
            idx = self.models['indices']
            out = { ins: {'wavelength': None, 'atm': []} for ins in self.atmosphere_instruments }
            print(f'Computing the high-resolution models of {len(idx)} posterior samples (cached for later calls)...')
            for i in tqdm(idx):
                with _quiet():
                    self.model.generate_forward_models(self._parameters(i), rebin=False)
                for ins in self.atmosphere_instruments:
                    out[ins]['wavelength'] = np.copy(self.model.model_spec[ins]['wavelength'])
                    out[ins]['atm'].append(np.copy(self.model.model_spec[ins]['spectrum']))
            for ins in out:
                out[ins]['atm'] = np.array(out[ins]['atm'])
            self._highres = {'version': CACHE_VERSION, 'indices': idx, 'nposterior': self.nposterior,
                             'instruments': self.instruments, 'samples': out}
            self._write_cache('highres', self._highres)
        return self._highres

    def detrended_data(self, instrument):
        """Detrended data of an instrument: data minus the median offset, linear, non-linear and GP models, and the median
        continuum ('crosscorr' likelihood).
        Returns (wavelength, detrended depth, errors including the median sigma_w) in ppm."""
        q = self.models['samples'][instrument]
        systematics = np.median(q['offset']) + np.median(q['lm'], axis=0) + np.median(q['nlm'], axis=0) + \
                      np.median(q['gp'], axis=0)
        if 'continuum' in q:                # (not in files cached before the 'crosscorr' likelihood existed)
            systematics = systematics + np.median(q['continuum'], axis=0)
        errors = np.sqrt(self.data.depth_err[instrument]**2 + np.median(q['sigma_w'])**2)
        return np.asarray(self.data.wavelength[instrument]), self.data.depth[instrument] - systematics, errors

    # ----------------------------------------------------------------------------------------- high-resolution data
    def highres_inputs(self, instrument=None, species=None, Kp=None, dv=None):
        """What the functions of highres_maps.py need, for the posterior median model: (HighResModel, (wavelength, spectrum), dict with
        vrot, sigwind and star_flux, parameters of the high-resolution model). species: only the lines of these species, e.g.
        ['H2O']. Kp, dv: ranges (km/s) that the spectrum must cover, if they are larger than the default (1.4 times the Kp of the
        planet, both signs, and 150 km/s around its dv). The first call sets up the model for these ranges."""
        names = list(self.data.highres_instruments)
        if not names:
            raise ValueError('There are no high-resolution data (highres).')
        instrument = names[0] if instrument is None else instrument
        if instrument not in names:
            raise ValueError(f'Unknown high-resolution data {instrument!r}; available: {names}.')
        p = self.median_parameters
        parameters = { ins: self.data.highres_parameters(ins, p) for ins in names }
        limit, shifts = max(1.4 * abs(q['Kp']) for q in parameters.values()), [ q['dv'] for q in parameters.values() ]
        ranges = [( -limit, limit ), ( min(shifts) - 150., max(shifts) + 150. )]
        for i, given in enumerate((Kp, dv)):
            if given is not None:
                ranges[i] = ( min(ranges[i][0], np.min(given)), max(ranges[i][1], np.max(given)) )
        old = getattr(self, '_wide', None)
        if old is None or any(new[0] < have[0] or new[1] > have[1] for new, have in zip(ranges, old[0])):
            from .chatak import model
            with _quiet():
                self._wide, self._wide_spectra = ( ranges, model(self.data.highres_copy(*ranges)) ), {}
        key = None if species is None else tuple([species] if isinstance(species, str) else species)
        if key not in self._wide_spectra:
            with _quiet():
                self._wide_spectra[key] = self._wide[1].highres_spectra(p, species=species)
        wavelength, spectrum, star = self._wide_spectra[key][instrument]
        q = parameters[instrument]
        return self._wide[1].data.highres_models[instrument], ( wavelength, spectrum ), \
               dict(vrot=q['vrot'], sigwind=q['sigwind'], star_flux=star), q

    def _save_highres(self, fig, result, name, instrument, species, save):
        if save:
            if species is not None:
                name += '_' + '-'.join([species] if isinstance(species, str) else species)
            if len(self.data.highres_instruments) > 1:
                name += '_' + ( instrument or self.data.highres_instruments[0] )
            self._save(fig, name, True)
            np.savez(os.path.join(self.pout, name + '.npz'), **result)

    def _species_title(self, species):
        return None if species is None else ' + '.join(species_label(s) for s in ( [species] if isinstance(species, str) else species ))

    def velocity_map(self, instrument=None, species=None, Kp=None, dv=None, nthreads=4, save=False):
        """Detection of the planet as a function of Kp and dv.

        Parameters
        ----------
        instrument : str or None
            High-resolution data set (the first one if None).
        species : str, list of str or None
            Only the lines of these species (free chemistry only), with the median temperatures; all if None.
        Kp, dv : arrays or None
            Velocities of the map (km/s); within 100 km/s of the posterior medians, in steps of 4 and 2 km/s, if None.
        nthreads : int
            Number of threads (a map of 5000 points takes about 1 minute with 4).
        save : bool
            Save the figure and the map as <pout>/velocity_map[_<species>][_<instrument>].<format> and .npz.

        Returns the figure, the axes, and the result of highres_maps.velocity_map.
        """
        hr, spectrum, settings, q = self.highres_inputs(instrument, species, Kp, dv)
        Kp = q['Kp'] + np.arange(-100., 101., 4.) if Kp is None else Kp
        dv = q['dv'] + np.arange(-100., 101., 2.) if dv is None else dv
        result = highres_maps.velocity_map(hr, *spectrum, Kp, dv, linescale=q['linescale'], nthreads=nthreads, **settings)
        fig, axes = plot_velocity_map(result, mark=( q['Kp'], q['dv'] ), label=self._species_title(species))
        self._save_highres(fig, result, 'velocity_map', instrument, species, save)
        return fig, axes, result

    def trail(self, instrument=None, species=None, velocity=None, save=False):
        """Cross-correlation of each exposure with the model, and their sum in the rest frame of the planet. velocity: array
        (km/s, relative to the star); the others as in velocity_map. Returns the figure, the axes, and the result of
        highres_maps.trail; saved as trail."""
        q = self.data.highres_parameters(instrument or self.data.highres_instruments[0], self.median_parameters) if self.data.highres_instruments else None
        if velocity is None and q is not None:
            night = self.data.highres[instrument or self.data.highres_instruments[0]]
            track = q['Kp'] * np.sin(2. * np.pi * night.phase) + q['dv']
            velocity = np.arange(np.floor(track.min()) - 105., track.max() + 106., 2.)
        hr, spectrum, settings, q = self.highres_inputs(instrument, species, dv=velocity)
        result = highres_maps.trail(hr, *spectrum, velocity, **settings)
        fig, axes = plot_trail(result, q['Kp'], q['dv'], label=self._species_title(species))
        self._save_highres(fig, result, 'trail', instrument, species, save)
        return fig, axes, result

    def components(self, instrument=None, n_components=range(1, 13), save=False):
        """Detection and line scale of the median model for different numbers of time patterns removed by the filter (the atmosphere is
        not fitted again). Returns the figure, the axes, and the result of highres_maps.component_scan; saved as components."""
        hr, spectrum, settings, q = self.highres_inputs(instrument)
        result = highres_maps.component_scan(hr.data, *spectrum, q['Kp'], q['dv'], n_components, linescale=q['linescale'], **settings, **hr.settings)
        used = hr.data.filter_settings['n_components']
        fig, axes = plot_components(result, used if np.ndim(used) == 0 else None, q['linescale'])
        self._save_highres(fig, result, 'components', instrument, None, save)
        return fig, axes, result

    def noise_test(self, instrument=None, n=200, nthreads=4, save=False, planets=()):
        """Is the noise as the likelihood assumes? The scatter of the detections at n velocities without a planet, after subtracting the
        median model (with its best line scale): the uncertainties of the high-resolution parameters are too small by about this factor
        (result['remaining']: after the noise_factor of the fit, see highres_settings).
        planets: (Kp, dv) of other planet signals in the data, whose velocities are avoided (for injections: the real planet). Returns the
        figure, the axes, and the result of highres_maps.noise_test; saved as noise_test."""
        hr, spectrum, settings, q = self.highres_inputs(instrument)
        result = highres_maps.noise_test(hr, *spectrum, q['Kp'], q['dv'], n=n, nthreads=nthreads, planets=planets, **settings)
        fig, axes = plot_noise_test(result)
        self._save_highres(fig, result, 'noise_test', instrument, None, save)
        return fig, axes, result

    # ----------------------------------------------------------------------------------------- full model
    @styled
    def full_model(self, instruments=None, quantile_models=True, nrandom=50, show_components=False, save=False):
        """Plot the data with the full fitted model (atmosphere + offset + linear + non-linear + GP models) and the
        residuals, one figure per instrument.

        Parameters
        ----------
        instruments : list of str or None
            Instruments to plot (all if None).
        quantile_models : bool
            Draw the 68% and 95% credible bands of the model (True) or nrandom random posterior models (False).
        nrandom : int
            Number of random models (quantile_models=False).
        show_components : bool
            Add a panel with the offset, linear, non-linear and GP models (if any).
        save : bool
            Save the figures as <pout>/full_model_<instrument>.<format>.

        Returns
        -------
        figs, axes : lists (one entry per instrument)
        """
        figs, all_axes = [], []
        for ins in self._instruments(instruments):
            q = self.models['samples'][ins]
            dd = self.data.data_dict[ins]
            wav = np.asarray(self.data.wavelength[ins])
            order = np.argsort(wav)
            full = q['det'] + q['gp']
            errors = np.sqrt(self.data.depth_err[ins]**2 + np.median(q['sigma_w'])**2)
            components = []
            if show_components:
                if np.any(q['offset'] != 0):
                    components.append(('Offset', np.repeat(q['offset'][:, None], len(wav), axis=1), MUTED, ':'))
                for key, name, color in (('lm', 'Linear model', PALETTE[6]), ('nlm', 'Non-linear model', PALETTE[5]),
                                         ('gp', 'GP model', PALETTE[4])):
                    if dd['has_' + key.upper()]:
                        components.append((name, q[key], color, '-'))
                if ins in self.model.continuum_filters:
                    components.append(('Continuum', q['continuum'], MUTED, '-'))
            nrows = 3 if components else 2
            ratios = [3., 1.4, 1.2] if components else [3., 1.2]
            fig, axes = plt.subplots(nrows, 1, sharex=True, figsize=(WIDTH, 0.135 * WIDTH * sum(ratios)),
                                     gridspec_kw={'height_ratios': ratios, 'hspace': 0.06})
            ax = axes[0]
            color = self.instrument_colors[ins]
            data_handle = _errorbar(ax, wav, self.data.depth[ins], errors, color, label='Data')
            model_handle, = _draw_model(ax, wav[order], full[:, order], quantile_models=quantile_models,
                                        nrandom=nrandom, rng=self.rng, label='Full model')
            if len(wav) == 1:
                ax.plot(wav, np.median(full, axis=0), 'D', color=INK, ms=6, zorder=5)
            ax.set_ylabel(_depth_label(self.data.mode[ins]))
            ax.set_title(ins)
            ax.legend([data_handle, model_handle], ['Data', 'Full model'], loc='best')

            if components:
                for name, values, c, ls in components:
                    line, = _draw_model(axes[1], wav[order], values[:, order], color=c, quantile_models=quantile_models,
                                        nrandom=nrandom, rng=self.rng, lw=1.2, label=name)
                    line.set_linestyle(ls)
                axes[1].axhline(0., color=MUTED, lw=0.7, ls='--', zorder=0)
                axes[1].set_ylabel('Systematics [ppm]')
                axes[1].legend(loc='best', ncol=len(components))

            resid = self.data.depth[ins] - np.median(full, axis=0)
            _errorbar(axes[-1], wav, resid, errors, color)
            axes[-1].axhline(0., color=INK2, lw=0.9, ls='--', zorder=5)
            axes[-1].set_ylabel('Residuals [ppm]')
            _wavelength_axis(axes[-1])
            if len(wav) > 1:
                pad = 0.02 * np.ptp(wav)
                axes[-1].set_xlim(np.min(wav) - pad, np.max(wav) + pad)
            fig.align_ylabels(axes)
            self._save(fig, f'full_model_{ins}', save)
            figs.append(fig)
            all_axes.append(axes)
        return figs, all_axes

    # ----------------------------------------------------------------------------------------- detrended spectrum
    @styled
    def detrended_spectrum(self, instruments=None, one_plot=True, highres=True, R_bin=None, quantile_models=True,
                           nrandom=50, show_binned_model=False, xscale='linear', save=False):
        """Plot the detrended data (data minus the offset, linear, non-linear and GP models) with the atmospheric model,
        and the residuals.

        Parameters
        ----------
        instruments : list of str or None
            Instruments to plot (all instruments with an atmospheric model if None).
        one_plot : bool
            Plot all instruments in one figure (one figure per instrument if False). Transmission and occultation
            instruments are always in separate figures.
        highres : bool
            Draw the atmospheric model at the native (model) resolution; otherwise at the data resolution.
        R_bin : float or None
            Bin the high-resolution model to this resolving power (for display).
        quantile_models : bool
            Draw the 68% and 95% credible bands (True) or nrandom random posterior models (False).
        nrandom : int
            Number of random models (quantile_models=False).
        show_binned_model : bool
            Also show the median model at the data resolution (open diamonds), with highres=True.
        xscale : 'linear' or 'log'
            Scale of the wavelength axis.
        save : bool
            Save the figures as <pout>/detrended_spectrum[_<mode or instrument>].<format>.

        Returns
        -------
        fig, axes (or lists of them if there is more than one figure)
        """
        instruments = self._instruments(instruments, atmosphere=True)
        if one_plot:
            groups = {}
            for ins in instruments:
                groups.setdefault(_mode_name(self.data.mode[ins]), []).append(ins)
            names = { mode: 'detrended_spectrum' + ( f'_{mode}' if len(groups) > 1 else '' ) for mode in groups }
            groups = list(groups.items())
        else:
            groups = [(_mode_name(self.data.mode[ins]), [ins]) for ins in instruments]
            names = None

        figs, all_axes = [], []
        for mode, group in groups:
            fig, axes = plt.subplots(2, 1, sharex=True, figsize=(WIDTH, 0.62 * WIDTH),
                                     gridspec_kw={'height_ratios': [3., 1.2], 'hspace': 0.06})
            ax, ax_res = axes
            data_handles = []
            wmin, wmax = np.inf, -np.inf
            for ins in group:
                q = self.models['samples'][ins]
                wav, detrended, errors = self.detrended_data(ins)
                color = self.instrument_colors[ins]
                data_handles.append(_errorbar(ax, wav, detrended, errors, color, label=ins))
                atm = np.median(q['atm'], axis=0)
                _errorbar(ax_res, wav, detrended - atm, errors, color)
                if show_binned_model and highres:
                    ax.plot(wav, atm, 'D', mfc='white', mec=INK, ms=4.5, mew=0.9, zorder=6)
                wmin, wmax = min(wmin, np.min(wav)), max(wmax, np.max(wav))

            ## Atmospheric model
            if highres:
                segments = []
                for ins in group:
                    hr = self.highres_models['samples'][ins]
                    w, s = hr['wavelength'], hr['atm']
                    if R_bin is not None:
                        w, s = bin_spectrum(w, s, R_bin)
                    segments.append((w, s))
                if self._global_atmosphere() and len(segments) > 1:
                    segments = [_merge_segments(segments)]
                for w, s in segments:
                    _draw_model(ax, w, s, quantile_models=quantile_models, nrandom=nrandom, rng=self.rng, lw=1.2,
                                zorder=5)
            else:
                for ins in group:
                    wav = np.asarray(self.data.wavelength[ins])
                    order = np.argsort(wav)
                    _draw_model(ax, wav[order], self.models['samples'][ins]['atm'][:, order],
                                quantile_models=quantile_models, nrandom=nrandom, rng=self.rng)

            model_handle = Line2D([], [], color=INK, lw=1.4)
            band_handle = Patch(color=INK, alpha=0.28, lw=0) if quantile_models else \
                          Line2D([], [], color=INK, alpha=0.3, lw=0.8)
            handles = data_handles + [model_handle, band_handle]
            labels = [h.get_label() for h in data_handles] + \
                     ['Median model', '68% / 95% interval' if quantile_models else 'Posterior models']
            ax.legend(handles, labels, loc='best', ncol=1 if len(group) < 3 else 2)
            ax.set_ylabel(_depth_label(mode))
            ax_res.axhline(0., color=INK2, lw=0.9, ls='--', zorder=5)
            ax_res.set_ylabel('Residuals [ppm]')
            _wavelength_axis(ax_res, xscale)
            pad = 0.02 * ( wmax - wmin ) if wmax > wmin else 0.05 * wmin
            ax_res.set_xlim(wmin - pad, wmax + pad)
            fig.align_ylabels(axes)
            self._save(fig, names[mode] if names else f'detrended_spectrum_{group[0]}', save)
            figs.append(fig)
            all_axes.append(axes)
        if len(figs) == 1:
            return figs[0], all_axes[0]
        return figs, all_axes

    # ----------------------------------------------------------------------------------------- GP
    @styled
    def gp(self, instruments=None, highres=True, quantile_models=True, nrandom=50, xlabel='GP regressor', save=False):
        """Plot the data minus all other models (atmosphere, offset, linear and non-linear models) as a function of the
        GP regressor, with the GP model.

        Parameters
        ----------
        instruments : list of str or None
            Instruments to plot (all instruments with a GP if None).
        highres : bool
            GP prediction on a fine grid of the regressor (posterior median hyperparameters, with its 1- and 2-sigma
            predictive intervals). Otherwise, the GP models of the posterior samples at the data points.
        quantile_models, nrandom
            As in :meth:`full_model` (highres=False).
        xlabel : str
            Label of the GP regressor axis.
        save : bool
            Save the figures as <pout>/gp_<instrument>.<format>.
        """
        if instruments is None:
            instruments = [ins for ins in self.instruments if self.data.data_dict[ins]['has_GP']]
        instruments = self._instruments(instruments)
        no_gp = [ins for ins in instruments if not self.data.data_dict[ins]['has_GP']]
        if no_gp:
            raise ValueError(f'Instruments {no_gp} have no GP model.')
        figs, all_axes = [], []
        for ins in instruments:
            q = self.models['samples'][ins]
            x = np.asarray(self.data.GP_regressors[ins])
            order = np.argsort(x)
            y = self.data.depth[ins] - np.median(q['det'], axis=0)
            errors = np.sqrt(self.data.depth_err[ins]**2 + np.median(q['sigma_w'])**2)
            fig, ax = plt.subplots(figsize=(WIDTH, 0.42 * WIDTH))
            _errorbar(ax, x, y, errors, self.instrument_colors[ins], label='Data $-$ other models')
            if highres:
                p = self.median_parameters
                with _quiet():
                    self.model.generate_forward_models(dict(p), rebin=True)
                p.setdefault('sigma_w_' + ins, 0.)
                resid = self.data.depth[ins] - self.model.model_spec[ins]['deterministic']
                noise = self.data.data_dict[ins]['noise_model']
                noise.update_GP(p)
                xs = np.linspace(np.min(x), np.max(x), 2000)
                mean, var = noise.GP.predict(y=resid, t=xs, return_var=True)
                std = np.sqrt(np.maximum(var, 0.))
                ax.fill_between(xs, mean - 2 * std, mean + 2 * std, color=INK, alpha=0.13, lw=0, zorder=2.8)
                ax.fill_between(xs, mean - std, mean + std, color=INK, alpha=0.28, lw=0, zorder=2.9)
                ax.plot(xs, mean, color=INK, lw=1.4, zorder=5, label="GP model")
            else:
                _draw_model(ax, x[order], q['gp'][:, order], quantile_models=quantile_models, nrandom=nrandom,
                            rng=self.rng, label='GP model')
            ax.axhline(0., color=MUTED, lw=0.7, ls='--', zorder=0)
            ax.set_xlabel(xlabel)
            ax.set_ylabel('Depth [ppm]')
            ax.set_xlim(np.min(x), np.max(x))
            ax.set_title(ins)
            ax.legend(loc='best')
            self._save(fig, f'gp_{ins}', save)
            figs.append(fig)
            all_axes.append(ax)
        return figs, all_axes

    # ----------------------------------------------------------------------------------------- corner plots
    def _corner_columns(self, samples, params=None):
        ## Columns of a corner plot from samples {name (output names): values}: loguniform/jeffreys parameters are
        ## plotted in log10. Returns (names, matrix (n, k), labels).
        names = [name for name in samples if name not in self._skip] if params is None else list(params)
        output2prior = {}
        if self.data.composition is not None:
            output2prior = { v: k for k, v in self.data.composition['output_names'].items() }
        columns, labels = [], []
        for name in names:
            values = np.asarray(samples[name], dtype=float)
            prior = self.data.priors.get(output2prior.get(name, name), None)
            log10 = prior is not None and prior['distribution'].lower() in ('loguniform', 'jeffreys') and np.all(values > 0)
            columns.append(np.log10(values) if log10 else values)
            labels.append(parameter_label(name, petit_vmr=self.data.petit_vmr, log10=log10))
        matrix = np.column_stack(columns)
        ## Drop columns without spread (corner cannot plot them).
        keep = np.nanstd(matrix, axis=0) > 0
        return [n for n, k in zip(names, keep) if k], matrix[:, keep], [l for l, k in zip(labels, keep) if k]

    def _mu_names(self):
        ## Names of the mean molecular weight columns: one ('MMW') if all instruments share the chemistry, otherwise
        ## one per instrument ('MMW_<instrument>'). ('mu' is avoided: it may be the name of a fitted parameter.)
        if len(self.atmosphere_instruments) == 0:
            return {}
        if self._global_chemistry():
            return {'MMW': self.atmosphere_instruments[0]}
        return { f'MMW_{ins}': ins for ins in self.atmosphere_instruments }

    def _mu_samples(self, parameter_samples, desc):
        ## Mean molecular weight at the reference pressure for each sample of parameter_samples {prior name: values}
        ## (NaN for invalid models), computed from the temperature profile and the chemistry only.
        columns = self._mu_names()
        if len(columns) == 0:      # no atmospheric model
            return {}
        n = len(next(iter(parameter_samples.values())))
        out = { name: np.full(n, np.nan) for name in columns }
        log_pref = np.log10(self.reference_pressure)
        for i in tqdm(range(n), desc=desc):
            p = dict(self.fixed)
            p.update({ name: values[i] for name, values in parameter_samples.items() })
            for name, ins in columns.items():
                with _quiet():
                    atm = self.model.get_atmosphere(p, instrument=ins)
                if atm is not None:
                    out[name][i] = np.interp(log_pref, np.log10(atm['pressures']), atm['mmw'])
        return out

    def derived_samples(self):
        """Derived quantities of the posterior samples: the mean molecular weight 'MMW' (at the reference pressure, see
        :attr:`reference_pressure`) and, with composition (CLR, Dirichlet, or metal fraction) priors, the log10 VMRs
        of the sampled species ('log10X-<species>'; not of the background gases). Cached in the output folder."""
        if getattr(self, '_derived', None) is not None:
            return self._derived
        if len(self.atmosphere_instruments) == 0:      # no atmospheric model: no derived quantities
            self._derived = {}
            return self._derived
        if self.data.composition is not None and 'derived_samples' in self.res.posteriors:
            ds = self.res.posteriors['derived_samples']
            out = { 'log10X-' + sp: np.asarray(ds['log10X-' + sp]) for sp in self.data.composition['species'] }
            out['MMW'] = np.asarray(ds['mu'])
            self._derived = out
            return out
        path = os.path.join(self.pout, f'{self.res.sampler_prefix}plot_derived.pkl') if self.pout else None
        if self.cache and path and os.path.exists(path):
            with open(path, 'rb') as f:
                cached = pickle.load(f)
            if cached.get('version') == CACHE_VERSION and cached.get('nposterior') == self.nposterior and \
               cached.get('reference_pressure') == self.reference_pressure:
                self._derived = cached['derived']
                return self._derived
        samples = { name: np.asarray(values) for name, values in self.internal.items() if name not in self._skip }
        self._derived = self._mu_samples(samples, desc='Derived quantities (posterior)')
        if self.cache and path:
            with open(path, 'wb') as f:
                pickle.dump({'version': CACHE_VERSION, 'nposterior': self.nposterior,
                             'reference_pressure': self.reference_pressure, 'derived': self._derived}, f)
        return self._derived

    @styled
    def corner(self, params=None, derived=True, bins=30, save=False):
        """Corner plot of the posterior, with derived quantities.

        Parameters
        ----------
        params : list of str or None
            Parameters to plot (names as in the posterior samples); all free parameters if None.
        derived : bool
            Add the derived quantities (see :meth:`derived_samples`).
        bins : int
            Number of histogram bins.
        save : bool
            Save the figure as <pout>/corner.<format>.
        """
        samples = { name: values for name, values in self.posterior.items() if name not in self._skip }
        if params is not None:
            samples = { name: samples[name] for name in params }
        if derived:
            samples.update(self.derived_samples())
        names, matrix, labels = self._corner_columns(samples)
        good = np.all(np.isfinite(matrix), axis=1)
        fig, axes = _corner_figure(matrix[good], labels, color=PALETTE[0], bins=bins)
        self._save(fig, 'corner', save)
        return fig, axes

    def prior_samples(self, nsamples=5000, derived=True):
        """Random samples of the prior (named as the posterior samples), with the derived quantities. Samples that give
        an invalid model (invalid compositions or abundances, which the sampler also rejects) are removed."""
        n = int(nsamples)
        cube = self.rng.random((n, len(self.res.paramnames)))
        theta = np.array([ self.res.prior_transform_r(row) for row in cube ])
        samples = { name: theta[:, j] for j, name in enumerate(self.res.paramnames) }   # prior names
        valid = np.ones(n, dtype=bool)
        derived_values = {}
        cfg = self.data.composition
        if cfg is not None:
            values = dict(self.fixed)
            values.update(samples)
            X, valid = composition.params_to_vmr(composition.theta_from_parameters(values, cfg), cfg)
            valid = np.asarray(valid, dtype=bool)
            if derived:
                dq = composition.derived_quantities(X, cfg['X_min'], background=cfg['background'],
                                                    molar_mass=bu.species_molar_mass if self.data.code in ('bear', 'bear-native') else None)
                derived_values = { 'log10X-' + sp: np.asarray(dq['log10X-' + sp]) for sp in cfg['species'] }
                derived_values['MMW'] = np.asarray(dq['mu'])
        if derived and cfg is None:
            derived_values = self._mu_samples(samples, desc='Derived quantities (prior)')
        if derived_values:
            valid &= np.all([ np.isfinite(v) for v in derived_values.values() ], axis=0)
        elif cfg is None and self.data.chemistry == 'free':
            ## Without derived quantities, still reject the samples with invalid free abundances.
            for i in range(n):
                p = dict(self.fixed)
                p.update({ name: values[i] for name, values in samples.items() })
                with _quiet():
                    atm = self.model.get_atmosphere(p)
                valid[i] = all(value is not None for value in atm.values())
        out = {}
        output_names = cfg['output_names'] if cfg is not None else {}
        for name, values in samples.items():
            out[output_names.get(name, name)] = values[valid]
        for name, values in derived_values.items():
            out[name] = values[valid]
        if not np.all(valid):
            print(f'{np.sum(~valid)} of {n} prior samples give an invalid model and are removed.')
        return out

    @styled
    def prior_corner(self, nsamples=5000, params=None, derived=True, bins=25, save=False):
        """Corner plot of the prior (prior predictive distribution of the parameters), with the derived quantities.

        Parameters
        ----------
        nsamples : int
            Number of prior samples.
        params : list of str or None
            Parameters to plot (names as in the posterior samples); all free parameters if None.
        derived : bool
            Add the derived quantities (mean molecular weight, and the log10 VMRs with composition priors).
        bins : int
            Number of histogram bins.
        save : bool
            Save the figure as <pout>/prior_corner.<format>.
        """
        samples = self.prior_samples(nsamples=nsamples, derived=derived)
        if params is not None:
            derived_names = [name for name in samples if name == 'MMW' or name.startswith('MMW_') or name.startswith('log10X-')]
            samples = { name: samples[name] for name in list(params) + ( derived_names if derived else [] ) }
        names, matrix, labels = self._corner_columns(samples)
        good = np.all(np.isfinite(matrix), axis=1)
        fig, axes = _corner_figure(matrix[good], labels, color=INK2, bins=bins, points=True)
        self._save(fig, 'prior_corner', save)
        return fig, axes

    # ----------------------------------------------------------------------------------------- atmosphere
    @styled
    def atmosphere(self, species=None, instrument=None, background=('H2', 'He'), quantile_models=True, nrandom=50,
                   xlim=None, width_ratios=(2.5, 1.), save=False):
        """Plot the mixing ratios (left) and the temperature (right) as a function of pressure, with the median
        profiles and their 68% and 95% credible bands (or random posterior profiles).

        Parameters
        ----------
        species : list of str or None
            Species (chemical formulas) to plot; by default, the line species and the background gases.
        instrument : str or None
            Instrument whose atmosphere is plotted (the first one with an atmospheric model if None).
        background : tuple of str
            Background gases plotted (in grey) when species is None.
        quantile_models, nrandom
            Credible bands (True) or nrandom random profiles (False).
        xlim : tuple or None
            Limits of the mixing ratio axis.
        width_ratios : tuple
            Relative widths of the mixing ratio and temperature panels.
        save : bool
            Save the figure as <pout>/atmosphere[_<instrument>].<format>.
        """
        ins = self.atmosphere_instruments[0] if instrument is None else self._instruments(instrument, atmosphere=True)[0]
        profiles = self.models['samples'][ins]['atmosphere']
        species = _default_species(species, self.line_species, background, profiles['vmr'])
        colors = species_colors(self.line_species + species)
        shown = {'pressures': profiles['pressures'], 'temperatures': profiles['temperatures'],
                 'vmr': { sp: profiles['vmr'][sp] for sp in species }}
        cloud_top = None
        if self.data.data_dict[ins]['gray_cloud']:
            cloud_top = self.median_parameters['ctp' + self.model.ctp_inames[ins]]
        fig, axes = _atmosphere_figure(shown, species, colors, quantile_models=quantile_models, nrandom=nrandom,
                                       rng=self.rng, cloud_top=cloud_top, width_ratios=width_ratios, xlim=xlim,
                                       cloud_bottom=_cloud_bottom(self.data, self.model, ins, self.median_parameters))
        if not self._global_atmosphere():
            axes[0].set_title(ins)
        self._save(fig, 'atmosphere' + ( '' if self._global_atmosphere() else f'_{ins}' ), save)
        return fig, axes

    # ----------------------------------------------------------------------------------------- contributions
    @styled
    def opacity_contributions(self, species=None, instruments=None, mode='only', include_continuum=True, R_bin=None,
                              show_data=True, xscale='linear', fill_below=False, fill_alpha=0.5, parameter_values=None,
                              save=False):
        """Plot the contributions of the opacity sources to the posterior median model (see
        :func:`contribution_spectra`), with the detrended data.

        Parameters
        ----------
        species : list of str or None
            Line species (chemical formulas) to show; all if None.
        instruments : list of str or None
            Instruments whose models are used (all instruments with an atmospheric model if None).
        mode : 'only' or 'removed'
            Spectrum with each opacity source alone ('only') or without it ('removed').
        include_continuum : bool
            Include the CIA and Rayleigh opacities in the spectra of the species (mode='only').
        R_bin : float or None
            Bin the spectra to this resolving power.
        show_data : bool
            Overplot the detrended data.
        xscale : 'linear' or 'log'
            Scale of the wavelength axis.
        fill_below : bool
            Fill the area below the spectrum of each opacity source with its colour (the total stays a line), as in
            petitRADTRANS' plot_opacity_contributions.
        fill_alpha : float
            Opacity of the fills (fill_below=True).
        parameter_values : dict or None
            Parameter values of the model (default: :attr:`median_parameters`).
        save : bool
            Save the figure(s) as <pout>/opacity_contributions[_<mode>].<format>.
        """
        if self.highres_atmosphere:
            raise ValueError('opacity_contributions needs an instrument with binned spectra; there are only high-resolution data.')
        p = self.median_parameters if parameter_values is None else parameter_values
        instruments = self._instruments(instruments, atmosphere=True)
        groups = {}
        for ins in instruments:
            groups.setdefault(_mode_name(self.data.mode[ins]), []).append(ins)
        figs, all_axes = [], []
        for mode_name, group in groups.items():
            curves, baselines = {}, []
            for ins in group:
                wavelength, spectra, baseline = contribution_spectra(self.model, ins, p, species=species, mode=mode,
                                                                     include_continuum=include_continuum,
                                                                     return_baseline=True)
                for name, spectrum in spectra.items():
                    curves.setdefault(name, []).append((wavelength, spectrum))
                baselines.append((wavelength, baseline))
            figsize = (WIDTH, 0.47 * WIDTH)
            fig = plt.figure(figsize=figsize)
            nentries = len(curves) + ( len(group) if show_data else 0 )
            ncol = _balanced_ncol(nentries)
            top = _legend_top(nentries, ncol=ncol, height=figsize[1])
            ax = fig.add_axes([0.09, 0.13, 0.89, top - 0.13])
            handles, labels = [], []
            merge = self._global_atmosphere() and len(group) > 1
            ranks = _fill_ranks({ name: [s for _, s in segments] for name, segments in curves.items() })

            def prepare(segments):
                ## Bin and (for a shared atmosphere) merge the segments of the instruments.
                if R_bin is not None:
                    segments = [bin_spectrum(w, s, R_bin) for w, s in segments]
                if merge:
                    w, s = _merge_segments(segments)
                    segments = [(w, s[0])]
                return segments

            base_segments = prepare(baselines)
            for name, segments in curves.items():
                for k, (w, s) in enumerate(prepare(segments)):
                    h, l = _contribution_axes(ax, w, { name: s }, self.colors, removed=mode == 'removed',
                                              fill_below=fill_below, fill_alpha=fill_alpha, fill_ranks=ranks,
                                              baseline=base_segments[k][1])
                    if k == 0:
                        handles += h
                        labels += l
            wmin = min(np.nanmin(w) for segs in curves.values() for w, _ in segs)
            wmax = max(np.nanmax(w) for segs in curves.values() for w, _ in segs)
            data_ranges = []
            if show_data:
                for ins in group:
                    wav, detrended, errors = self.detrended_data(ins)
                    handles.append(_errorbar(ax, wav, detrended, errors, self.instrument_colors[ins], zorder=4))
                    labels.append(ins)
                    data_ranges.append((detrended - errors, detrended + errors))
            if fill_below:
                _ylim_from_curves(ax, extra=data_ranges)
            _legend_above(fig, handles, labels, top, ncol=ncol)
            _wavelength_axis(ax, xscale)
            ax.set_xlim(wmin, wmax)
            ax.set_ylabel(_depth_label(mode_name))
            self._save(fig, 'opacity_contributions' + ( f'_{mode_name}' if len(groups) > 1 else '' ), save)
            figs.append(fig)
            all_axes.append(ax)
        if len(figs) == 1:
            return figs[0], all_axes[0]
        return figs, all_axes


def _stack_atmospheres(atmospheres):
    ## Stack the atmospheric structures of several samples: temperatures, mmw (n, nl) and vmr {species: (n, nl)}.
    first = atmospheres[0]
    return {'pressures': first['pressures'],
            'temperatures': np.array([a['temperatures'] for a in atmospheres]),
            'mmw': np.array([a['mmw'] for a in atmospheres]),
            'vmr': { sp: np.array([a['vmr'][sp] for a in atmospheres]) for sp in first['vmr'] }}
