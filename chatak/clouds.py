"""Finite gray cloud deck, the same in all codes (code='petit', 'bear', and 'bear-native').

A gray cloud between a top pressure P_top (prior ctp) and a bottom pressure P_bottom, with a total vertical optical depth
tau_c (prior tauc). The bottom is given as a pressure (prior cbp) or as a thickness in scale heights n (prior cth;
P_bottom = P_top * e^n, since one local scale height spans Delta ln P = 1 by definition: dz = -H d ln P); without either,
the cloud is one scale height thick (n = 1). Without tauc, ctp is the opaque deck (unchanged).

The cloud follows BeAR's grey cloud model (BeAR's GreyCloudModel::opticalProperties and cloudPosition, with the bottom
given as cloud_bottom_fraction = P_bottom / P_top):
    - the layers of the cloud are whole layers of the pressure grid: from the layer containing P_top down to the layer
      containing P_bottom, which is not included;
    - a cloud whose top and bottom are in the same layer gets two layers (that layer and the one below);
    - tau_c is shared equally by the cloud's layers (each gets tau_c / N). The pressure grid has equal steps in log P,
      so this spreads tau_c evenly in ln P;
    - the cloud is a pure absorber (no scattering; in transmission only the extinction matters).
One difference: BeAR puts a cloud whose top is above the top of the grid in a layer index past the end of its arrays (an
out-of-bounds write). chatak keeps the top and the bottom inside the grid (cloud_pressures_in_grid), which places such a
cloud in the uppermost layers, and gives code='bear-native' these pressures, so that BeAR never reaches that case.

Since only whole layers count, the spectrum changes in steps when ctp, cbp, or cth move from one layer to the next.
"""
import numpy as np

## Default thickness of a finite deck without cbp or cth, in scale heights (P_bottom = e * P_top).
DEFAULT_THICKNESS = 1.

## Relative offset that keeps pressures above the top of the grid just inside it (see cloud_pressures_in_grid).
TOP_OFFSET = 1e-6


def cloud_bottom_pressure(ctp, cbp=None, cth=None):
    """Bottom pressure [bar] of a finite deck with top ctp [bar]: cbp, or ctp * exp(cth), or ctp * e (one scale
    height) without either."""
    if cbp is not None:
        return float(cbp)
    return float(ctp) * np.exp(DEFAULT_THICKNESS if cth is None else float(cth))


def check_cloud(ctp, tauc, cbp=None, cth=None):
    """Reason why the finite deck's parameters are invalid, or None."""
    if not np.isfinite(ctp) or ctp <= 0:
        return f'ctp = {ctp} must be a positive pressure'
    if not np.isfinite(tauc) or tauc < 0:
        return f'tauc = {tauc} must not be negative'
    if cbp is not None and not ( np.isfinite(cbp) and cbp > ctp ):
        return f'the cloud bottom cbp = {cbp} bar must be deeper than its top ctp = {ctp} bar'
    if cth is not None and not ( np.isfinite(cth) and cth > 0 ):
        return f'the cloud thickness cth = {cth} (in scale heights) must be positive'
    return None


def cloud_pressures_in_grid(top, bottom, p_top):
    """Top and bottom pressures [bar] kept inside the grid, whose top level is at p_top [bar]."""
    floor = p_top * ( 1. + TOP_OFFSET )
    top = max(float(top), floor)
    return top, max(float(bottom), top * ( 1. + TOP_OFFSET ))


def cloud_layer_indices(p_desc, top, bottom):
    """Indices (top_index, bottom_index) of BeAR's cloudPosition for pressures p_desc [bar, descending: index 0 at the
    bottom]: the cloud occupies the layers bottom_index + 1 ... top_index (layer l lies between levels l and l + 1)."""
    p = np.asarray(p_desc, dtype=float)
    top, bottom = cloud_pressures_in_grid(top, bottom, p[-1])

    def index(pressure):
        ## Last i < n - 1 with p[i] > pressure > p[i + 1] or p[i] == pressure (0 if there is none)
        upper, lower = p[:-1], p[1:]
        hits = np.nonzero(( ( upper > pressure ) & ( lower < pressure ) ) | ( upper == pressure ))[0]
        return int(hits[-1]) if hits.size else 0

    top_index, bottom_index = index(top), index(bottom)
    if bottom >= p[0]:
        bottom_index = 0
    if top_index == bottom_index:
        bottom_index -= 2
    if top_index < 2:
        top_index, bottom_index = 2, 0
    return top_index, bottom_index


def cloud_layer_optical_depths(p_desc, top, bottom, tau):
    """Vertical optical depths of the n - 1 layers of the levels p_desc [bar, descending] for a gray cloud between the
    pressures top and bottom [bar] with total optical depth tau (BeAR's grey cloud rule, see the module docstring)."""
    p = np.asarray(p_desc, dtype=float)
    top_index, bottom_index = cloud_layer_indices(p, top, bottom)
    optical_depth = np.zeros(p.size - 1)
    optical_depth[bottom_index + 1:top_index + 1] = float(tau) / ( top_index - bottom_index )
    return optical_depth


class GrayCloudOpacity(object):
    """Absorption opacity [cm^2 g^-1] of a finite gray deck for petitRADTRANS (additional_absorption_opacities_function:
    called with wavelengths [micron] and pressures [bar] and returning an array of wavelengths x pressures).

    pRT keeps opacities on its pressure levels and integrates them between the levels (trapezoids), so the layers of the
    cloud (cloud_layer_optical_depths) are given as level opacities: the mean of the opacities kappa = tau_l g / dP_l of
    the two layers around each level, scaled so that pRT's vertical optical depth sum_l (kappa_l + kappa_l+1) / 2 dP_l / g
    is tau_c. The cloud then has the same total optical depth and the same layers as in code='bear', but its edges are
    spread over half a layer. gravity [cm s^-2] is the reference gravity (pRT's gravity varies with altitude; the
    difference is small for a deck near the reference pressure)."""

    def __init__(self, top, bottom, tau, gravity):
        self.top, self.bottom, self.tau, self.gravity = float(top), float(bottom), float(tau), float(gravity)

    def level_opacities(self, pressures):
        p = np.asarray(pressures, dtype=float)
        order = np.argsort(p)[::-1]
        p_desc = p[order]
        layer_tau = cloud_layer_optical_depths(p_desc, self.top, self.bottom, self.tau)
        dp = ( p_desc[:-1] - p_desc[1:] ) * 1e6                        # bar -> barye (cgs)
        layer_kappa = layer_tau * self.gravity / dp
        kappa = np.zeros(p.size)
        kappa[:-1] += 0.5 * layer_kappa
        kappa[1:] += 0.5 * layer_kappa
        total = np.sum(0.5 * ( kappa[:-1] + kappa[1:] ) * dp) / self.gravity
        if total > 0:
            kappa *= self.tau / total
        out = np.empty(p.size)
        out[order] = kappa
        return out

    def __call__(self, wavelength, pressure):
        kappa = self.level_opacities(pressure)
        return np.broadcast_to(kappa[None, :], (np.size(wavelength), kappa.size)).copy()
