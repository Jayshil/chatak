# High-resolution (cross-correlation) retrievals in chatak: method, decisions, and plan (notes, December 2026)

Goal: retrievals on ground-based high-resolution (HR) spectra with a cross-correlation likelihood, as in BeAR
(arXiv:2611.08489); joint HR + low-resolution (LR) fits; and, for some data sets, low-resolution JWST spectra fitted
with the same kind of likelihood instead of the standard one.

Status (2026-12-27): plan approved; stages 1 to 3 implemented; the cluster retrievals of stage 1 were
submitted on 2026-12-28 (section 9 has the state of each stage).

A longer explanation with figures (private page, equation numbers below refer to it):
https://claude.ai/artifact/97q2xk44xfLDCHSTLB9C9H

---

## 1. The method in short

1. The HR data are a time series of spectra, dominated by the star and Earth's atmosphere (tellurics).
2. These are nearly fixed in wavelength and vary slowly in time, while the planet's lines move by tens of km/s. A
   filter along time (PCA or SysRem) removes the first and keeps most of the second.
3. The filter also damages the planet signal, so the model goes through the same filter.
4. A Gaussian likelihood of the filtered data, with the noise level eliminated, contains the data only through the
   cross-correlation with the model.
5. For JWST depths, the same is done with a filter along wavelength, which removes a smooth continuum.

## 2. Symbols

| Symbol | Meaning |
|---|---|
| $k, j, i$ | order, exposure, pixel |
| $D_{ji}$, $\sigma_{ji}$ | flux of one order (exposures × pixels) and its uncertainty; $\bar\sigma_j$: mean of exposure $j$ |
| $S_{ji}$, $p_{ji}$, $n_{ji}$ | star × tellurics × throughput; relative planet signal; noise |
| $\varphi_j$ | orbital phase (0 at transit, 0.5 at eclipse) |
| $K_p$, $v_{\rm sys}$, $v_{{\rm bary},j}$, $\Delta v$ | planet's orbital speed along the line of sight, systemic and barycentric velocities, constant extra shift |
| $\delta(\lambda)$, $W_j$ | transit depth in the planet's rest frame; transit weight (0 outside, 1 in full transit) |
| $\mathbf U$ | time patterns (exposures × components), plus a column of ones |
| $\boldsymbol\Lambda$ | diagonal matrix of $1/\bar\sigma_j$ |
| $\mathbf P$ | projection onto $\mathbf U$ |
| $\hat{\mathbf S}=\mathbf P\mathbf D$ | star × tellurics as reconstructed from the data |
| $\mathbf G$ | model after the same processing as the data |
| $\mathbf f$, $\mathbf g$, $N$ | one row (order, exposure) of filtered data and model, means removed; number of pixels |
| $\alpha$, $\beta$ | line scale (multiplies the model's lines), noise scale (multiplies the uncertainties) |
| $\mathcal K_{\rm rot}$ | rotation kernel (unrelated to $\mathbf G$) |

## 3. Equations

**Velocity** (Eq. 1):
$$v_j = K_p\sin[2\pi(\varphi_j+\Delta\varphi)] + v_{\rm sys} + v_{{\rm bary},j} + \Delta v$$

**Data** (Eq. 2): $D_{ji} = S_{ji}(1+p_{ji}) + n_{ji}$

**Planet signal**, transmission (Eq. 3) and emission (Eq. 4, $v_{\star,j}=v_{\rm sys}+v_{{\rm bary},j}$):
$$p_{ji} = -W_j\,\delta\!\left(\frac{\lambda_i}{1+v_j/c}\right),\qquad
p_{ji} = A(\varphi_j)\left(\frac{R_p}{R_\star}\right)^2\frac{F_p(\lambda_i/(1+v_j/c))}{F_\star(\lambda_i/(1+v_{\star,j}/c))}$$

**Time filter** (Eq. 8), one matrix per order, applied to all of its pixels:
$$\mathbf P=\mathbf U(\mathbf U^\top\boldsymbol\Lambda^2\mathbf U)^{-1}\mathbf U^\top\boldsymbol\Lambda^2,\qquad
\text{filtered data}=(\mathbf I-\mathbf P)\mathbf D$$

**Model with re-injection and the same filter** (Eq. 10; Line et al. 2021, Gibson et al. 2022):
$$\mathbf G(\boldsymbol\theta)=(\mathbf I-\mathbf P)[\hat{\mathbf S}\odot\mathbf p(\boldsymbol\theta)]$$

**Likelihood of one row**, with $\beta$ eliminated:

- Eq. 15 (Gibson et al. 2020), an uncertainty for each pixel: $\ln\mathcal L=-\frac N2\ln[\chi^2(\alpha)/\chi^2(0)]$,
  with $\chi^2(\alpha)=\sum_i(f_i-\alpha g_i)^2/\sigma_i^2$.
- Eq. 16 (Brogi & Line 2019), equal uncertainties in the row:
  $\ln\mathcal L=-\frac N2\ln[1+(\alpha^2s_g^2-2\alpha C_{fg})/s_f^2]$, with the cross-correlation
  $C_{fg}=\frac1N\sum_i f_ig_i$. The same likelihood as Eq. 15 with equal $\sigma_i$.
- Eq. 17 (Zucker 2003), $\alpha$ also maximised: $\ln\mathcal L=-\frac N2\ln(1-r^2)$. Insensitive to the line depths.

All are 0 for a model without signal. The rows, orders, nights, and instruments add up.

**JWST depths** (Eqs. 20, 21): $\mathbf d=\alpha\mathbf g+\mathbf B\mathbf c+\boldsymbol\epsilon$, with smooth functions of
wavelength $\mathbf B$ (Legendre polynomials) whose coefficients $\mathbf c$ are integrated out (flat priors). This is
the same as filtering data and model with
$$\mathbf F=\mathbf I-\mathbf B(\mathbf B^\top\mathbf C^{-1}\mathbf B)^{-1}\mathbf B^\top\mathbf C^{-1}$$
See section 8 for the form in the code.

**Broadening**: rotation kernel $\mathcal K_{\rm rot}$ (Gray 2005) and a Gaussian with
$\sigma^2=\sigma_{\rm inst}^2+\sigma_{\rm wind}^2$, $\sigma_{\rm inst}=c/(2\sqrt{2\ln2}\,\mathcal R)$.

## 4. Decisions

**Frames and velocities**
- The data stay in the observatory frame; the model is shifted. The data are never interpolated.
- $v_{\rm sys}$ and $v_{\rm bary}$ are fixed inputs. Fitted: $K_p$ (shared) and `dv_<ins>` (per night/instrument).
- `dv` is any constant shift left: net wind (negative = blueshift), but also errors of the wavelength calibration,
  $v_{\rm sys}$, and the ephemeris (~0.9 km/s for $\Delta\varphi=0.001$ at $K_p=150$ km/s). Not automatically a wind.
- `sigwind` is the *spread* of the wind velocities (broadening), not a wind speed. Largely degenerate with `vrot`.
- In the observatory frame the stellar lines drift (a few tenths of km/s per night). One or two components remove
  this: section 6.

**Likelihood keywords** (two different settings)
- `likelihood={'NRS1': 'crosscorr'}` (argument of `chatak.load`): the likelihood of LR instruments, `'gaussian'`
  (default) or `'crosscorr'`. Real HR data are not listed there: they always use the cross-correlation likelihood.
- `bear_settings['likelihood']` (`code='bear-native'`): who computes it, `'chatak'` or `'bear'` (section 5).

**Filter methods for HR data**: `'pca'` (default), `'sysrem'` (weights each pixel by its uncertainty), `'basis'` (the
user gives $\mathbf U$, i.e. components calculated outside chatak, e.g. to reproduce a published analysis). Everything
after $\mathbf U$ is the same.

**Masking** (`night.mask`): whole pixels (all exposures) left out of the filter and the likelihood: deep telluric lines
(mean flux below `min_transmission` of the continuum), NaNs, optionally order edges. No flux is changed.

**Line scale** $\alpha$ (`linescale_<ins>`; the name `alpha` is taken by the power-law temperature profile)
- HR: sampled, as BeAR's paper recommends for emission; log-uniform 0.01–100 is added by default, with a message, if
  the user gives no prior. (BeAR's example file uses 0.1–10.) Degenerate with the temperature gradient (correlation 0.98
  in the paper); joint fits with JWST help.
- JWST `'crosscorr'`: 1, unless a prior is given.

**Input data (HR)**: extracted, wavelength-calibrated spectra, (orders, exposures, pixels), in the observatory frame,
with star, tellurics and throughput still in. Not stitched, averaged, resampled, telluric-corrected, or PCA-cleaned.
Normalised or not (chatak divides each spectrum by its median). Uncertainties optional (Eq. 15 with, Eq. 16 without).
Also phases (or times, $T_0$, period), $v_{\rm bary}$, $v_{\rm sys}$, resolving power, and $W_j$ for transits.
Wavelengths in vacuum or air.

**HR vs JWST as 'crosscorr'**

| | HR data | JWST |
|---|---|---|
| Data | time series of spectra | one spectrum of depths |
| Filter along | time | wavelength |
| Removes | star and tellurics | continuum |
| Compared with | filtered planet signal of every exposure | filtered depth spectrum |

**Validation**: emission first (WASP-77 A b, IGRINS; example data in BeAR). No retrievals on the laptop: Python scripts
with LSF job files (tests/cluster).

## 5. HR with `code='bear-native'`: two ways to compute the likelihood

As for the LR data, with `bear_settings['likelihood']`:

| | `'bear'` | `'chatak'` |
|---|---|---|
| Spectrum | GPU | GPU |
| HR likelihood | GPU (BeAR) | CPU (chatak) |
| Time per call, free chemistry | ~4 ms (BeAR paper, RTX 5080) | ~30–80 ms (estimate, not measured) |
| Clouds in the HR spectrum | no | yes |
| Transit weights | yes, through `#model_scale` | yes |
| `dv` per data set | no (one set for all HR data) | yes |
| JWST `'crosscorr'` | no | yes |
| Model resolution | separate for LR and HR | one for all data |

- `'bear'` is the faster one, `'chatak'` the more flexible one. `'chatak'` is probably not much faster than
  `code='bear'` (both: spectrum on the GPU, likelihood on the CPU).
- With `'bear'`, cloud priors must raise an error: BeAR would leave the clouds out of the HR part without a message.
- FastChem in direct mode takes ~125 ms per call, so the choice matters less there.
- Not for now: one BeAR retrieval object per HR data set (separate velocities with `'bear'`).

## 6. Checks done so far

- **Stellar drift** (toy simulation, 0.4 km/s, no noise): largest residual 12,700 ppm with the mean removed, 450 with
  one component, 4 with two. Observatory frame vs stellar frame: 125 vs 155 ppm rms (4 components), 10 vs 48 (6).
- **Speed of the HR likelihood** (50 orders × 80 exposures × 2000 pixels, one laptop core; shift + filter +
  likelihood): 42 ms (numpy), 24 ms (numba), same result. Broadening: 2.7 ms. Cluster cores are ~2.5 times slower.
- **BeAR's paper**: 3.9 ms per likelihood incl. the forward model (WASP-77 A b, RTX 5080), 680 ms on 16 CPU cores.
- **The basis in `WASP-77Ab_IGRINS_em.dat`** is the first 4 left singular vectors of the raw flux of each order,
  without subtracting the mean (checked for 3 of the 44 orders; so the first one is nearly constant).

## 7. BeAR's HR code: facts for stages 3 and 5 (read in the source)

- HR data are only loaded by the folder constructor, `bear.Retrieval(bear.Config(folder))`: `retrieval.toml`
  (`spectral_resolution_highres`), `forward_model.toml`, `priors.config`, `observations.list`
  (`<file> high_resolution`). chatak must write these files. The in-memory constructor used now does not load HR data.
- HR forward models: transmission and `phase_curve` (dayside emission) only.
- The HR grid is built without clouds (`transmission_init.cpp`, `phase_curve_init.cpp`).
- `computeModel(parameters, True)` returns the spectrum on the ordinary grid, clouds included: this is what the
  `'chatak'` option can use. For occultations it is $F_p/F_\star$, not the two fluxes. Eq. 4 shifts them
  separately, so chatak has to multiply by the stellar flux again.
- One set of HR parameters: `kp`, `vsys`, `dphi` (offsets from `#kp_ref`, `#vsys_ref`), `alpha`; module
  `velocity_broadening` (`vsini`, `epsilon`, `v_wind`, `sigma_inst`).
- `alpha` prior: sampled (Eq. 16); without it, Eq. 17. With uncertainties in the file, Eq. 15.
- All exposures have the same transit weight. chatak can give $W_j\hat S_{ji}$ as `#model_scale`, with
  `#reinject_model 0`.
- After $(\mathbf I-\mathbf P)$, BeAR also subtracts a quadratic polynomial in pixel from each exposure, of data and
  model. chatak needs the same option for the comparison in stage 5.
- BeAR adds the column of ones to $\mathbf U$ itself.
- Barycentric velocities are 0 if absent from the file. File wavelengths are in nm.
- `highres_stellar_smooth_sigma` (200 in the example) is in pixels of the model grid.
- Example data `~/BeAR/WASP-77Ab_highres/`: raw IGRINS fluxes, 44 orders × 79 exposures × 1848 pixels, 4 basis vectors
  per order, phases 0.325–0.470, $\mathcal R=45{,}000$, no barycentric velocities, no uncertainties.
- GPU memory at HR: about 4 GB per process for 4 species over H + K at R = 250,000 (calculated, not measured). BeAR copies each
  (T, P) point of the opacity tables to the GPU at its first use and never frees it: 185,954 grid points × 4 bytes = 0.74 MB, ~1 MB in
  the GPU's 2 MB blocks. Draws from the priors use ~2200 points after 100 models and ~2900 after 3000, i.e. 2.3–3 GB; the work arrays
  and CUDA add ~1 GB. The first stage 6 jobs (31158002, 8 processes) stopped after 13–38 s of sampling for this reason
  (`GPUassert: out of memory`). The main process also held a copy (chatak computed the live points once more there with static
  dynesty; fixed), and the pool waited forever for the dead workers (now an error). The job script starts one process per 4.6 GB:
  6 on 32 GB.

## 8. Stage 1: `'crosscorr'` for low-resolution depths

```python
data = chatak.load(wavelength=..., depth=..., depth_err=..., mode='transmission', priors=priors, pout=...,
                   likelihood={'NRS1': 'crosscorr', 'NRS2': 'crosscorr'},      # others: 'gaussian'
                   crosscorr_settings={'degree': 2, 'breaks': None, 'noise_scale': 'free'})
```

The code is in `chatak/crosscorr.py` (`ContinuumFilter`). With $\nu=N-n_c$ (data points minus continuum coefficients) and
$\chi^2(\alpha)=\sum_i[\mathbf F(\mathbf d-\alpha\mathbf g)]_i^2/\sigma_i^2$:

| `noise_scale` | $\ln\mathcal L$ | Meaning |
|---|---|---|
| `'free'` (default) | $-\frac\nu2\ln[\chi^2(\alpha)/\chi^2(0)]$ | noise scale $\beta$ integrated out (prior $1/\beta$) |
| `'fixed'` | $-\frac12[\chi^2(\alpha)-\chi^2(0)]$ | uncertainties taken as they are |

- `'free'` is Eq. 15, or Eq. 16 for equal uncertainties, with $\nu$ instead of $N$. `'fixed'` is the ordinary Gaussian
  likelihood with the continuum as linear regressors with very wide priors.
- Both are 0 for a featureless model. So $\ln Z$ is relative to a featureless spectrum, and **cannot be compared with the
  $\ln Z$ of a `'gaussian'` fit** of the same data.
- `degree`: of the Legendre polynomials (default 2). `breaks`: wavelengths where a new polynomial starts (one
  polynomial per instrument otherwise). The settings can be one dict for all, or `{ins: dict}`.
- Not allowed for these instruments (error): `offset_<ins>`, `sigma_w_<ins>`, GPs, and
  `bear_settings['likelihood'] = 'bear'`. Linear and non-linear models are allowed; a warning is given for linear
  regressors that the filter removes completely.
- `linescale` or `linescale_<ins>` prior: multiplies the atmospheric spectrum (1 without a prior).
- The best-fitting continuum is part of the model (`model_spec[ins]['continuum']`, included in `'deterministic'`), so
  residuals, plots, `evaluate`, and `check_sampling` all refer to the filtered spectra. The full-model plot has a
  "Continuum" component.
- Works with `code='petit'`, `'bear'`, and `'bear-native'` (`'chatak'` likelihood); tested with spectra of the two BeAR
  codes and petitRADTRANS (c-k), on the CPU, not yet on the GPU. Saved in `setup.txt`; runs saved
  before this option are restored as `'gaussian'`.
- Fixed at the same time: `model_spec[ins]['LM']` was only the last linear regressor, not their sum (wrong detrended data
  and component plots with several regressors; the likelihood was right). Plot caches of such runs (`plot_models_*.pkl` in
  the output folder) have to be deleted to get correct plots.
- Prior names are now recognised as line species by `line-` instead of `line`, because of `linescale`.

**Checks (laptop)**
- tests/test_crosscorr.py (31 tests; ignored by git like the other `test*.py`): $\mathbf F$ against its definition, both
  likelihoods against numerical marginalisation, Eq. 16, save/restore, errors.
- `python tests/Retrieval_crosscorr_injection.py --check`: `'fixed'` and the equivalent regressor fit agree to 1e-11 in
  $\Delta\ln\mathcal L$ with BeAR spectra (`'bear'` and `'bear-native'`).
- `'gaussian'` results are bit-for-bit the same as before the change (`'bear'`, `'bear-native'`, R = 3000).
- Toy fit without an atmosphere (true amplitude 200, continuum systematics): gaussian 4 ± 3, crosscorr 202 ± 8, fixed
  202 ± 8, regressors 203 ± 8 (67 s instead of 3 s for `'fixed'`, because of its 6 extra parameters).
- Model resolution of the cluster test (`check_sampling` at the injected values, R = 100,000 against 200,000): estimated
  bias of at most 0.09 sigma (gaussian) and 0.28 sigma (crosscorr).
- The same calculation gives a linear forecast of the uncertainties without systematics (gaussian with an NRS2 offset /
  crosscorr): log H2O 0.34 / 0.41, CO2 0.36 / 0.40, CH4 0.25 / 0.32, CO 0.48 / 0.68, T 48 / 49 K, rprs 0.0003 / 0.003.

**Cluster**, from tests/: `bsub < cluster/submit_crosscorr_retrievals_gpu.lsf` (6 injection retrievals, bear-native,
GPU) and `bsub < cluster/submit_crosscorr_retrievals_petit.lsf` (4, petitRADTRANS, CPU), then
`python Retrieval_crosscorr_injection.py --compare`.

**Cluster results** (2026-12-28; all 10 jobs finished; BeAR on a V100: 0.2-0.6 h, petitRADTRANS: 1.3-1.8 h)
- Continuum systematics bias `'gaussian'`: log H2O -3.4 sigma (BeAR) and -3.2 sigma (petitRADTRANS). `'crosscorr'` gives the same posteriors
  with and without them (BeAR: medians of the abundances within 0.04 dex), all within 2.2 sigma (BeAR) and 1.5 sigma (petitRADTRANS).
- All BeAR runs have T ~ 2 sigma low and CO2 ~ 1.8 sigma high. This is the noise realisation: to first order it predicts -2.0 and +1.5 sigma
  (gaussian; crosscorr -2.0, +1.3); all 7 shifts together have chi2 = 6.8 (7 expected).
- `'regressors'` should equal `'crosscorr-fixed'`, but its uncertainties are 5-12% smaller (rprs: 27%), its medians differ by 0.2-0.3 sigma,
  and lnZ is 1.3 too high (4 sigma). The likelihoods are the same (checked); the cause is the sampler: dynesty's random slices with the
  default number of steps (3 + number of parameters) do not explore the long, curved radius-continuum degeneracy. A toy with this
  degeneracy shows the same: lnZ too high by 4, 1.5, 0.7 (+-0.6) with 5, 20, 60 steps, and correct widths from 20 steps on. A plain
  Gaussian in 13 dimensions is fine with the default. So: prefer `'crosscorr-fixed'` to continuum regressors, or use `slices=60` in `fit`.
- Bug fixed: with sampler='dynesty' (static) and dynesty 3, `fit` ignored the options of the sampler (`slices`, `bound`, `sample`), without a
  warning. Results with the defaults do not change.

## 8b. Stage 2: high-resolution data container

The code is in `chatak/highres.py` (`chatak.HighResData`).

```python
night = chatak.HighResData(wavelength, flux, flux_err, phase=phase, v_sys=1.68, barycentric_correction=berv,
                           resolving_power=45000, mode='occultations')
night.mask(min_transmission=0.3, edges=20, outliers=10)
night.filter(method='pca', n_components=4)
night.save('igrins_night1.npz')         # restore with chatak.HighResData.load(...)
G = night.process(p)                    # the planet signal p after re-injection and the same filter (Eq. 10)
```

- **Sign of the barycentric velocity.** Eq. 1 (and BeAR) *add* $v_{\rm bary}$: an object at rest is observed at
  $+v_{\rm bary}$. Pipelines and astropy give the *correction*, with the opposite sign. So there are two arguments, `v_bary`
  and `barycentric_correction` (= $-v_{\rm bary}$), and exactly one must be given (`v_bary=0` if already corrected).
- Input: micron, vacuum (or `wavelength_medium='air'`, converted with Ciddor 1996); arrays, or lists for orders of
  different lengths. Transmission needs `transit_weight` ($W_j$). Pixels with a NaN in any exposure are not used.
- `HighResData.from_bear_file(path, mode=...)` reads BeAR's format, with its time patterns (`file_basis`).
- `mask`: masks add up; a new mask removes the filter. The continuum for `min_transmission` is a polynomial through the
  upper envelope of the mean spectrum: not reliable where tellurics leave no continuum (mask such orders).
- `filter`: `'pca'`, `'sysrem'` (needs `flux_err`), `'basis'`. `n_components` can differ between orders. A constant is always
  removed too. `row_degree`: polynomial in pixel subtracted from each filtered spectrum (0: mean; BeAR: 2).
- `remove_level` (added in stage 3, default True): see section 8c.
- **Outliers.** One bad pixel in one exposure can take a whole principal component, which then removes that exposure
  (planet included). In the WASP-77 A b data this happens in 2 of 44 orders (order 4, exposure 38: 97%; order 26,
  exposure 8: 99%), also with BeAR's own patterns. `mask(outliers=10)` avoids most of it, and `filter` warns above 80%.

**Checks** (tests/test_highres_data.py, 41 tests, with a simulated transit; tests/Check_highres_data.py, real data)
- WASP-77 A b: chatak's PCA of the raw fluxes gives the file's patterns in all 44 orders (`subtract_mean=False`,
  `normalise=False`), and the filtered data are those of BeAR's steps to 1e-8 of the rms.
- Simulation without noise: `process(p)` is what the filter leaves of the planet, to 2% (rms).
- Simulation with noise (6 nights, PCA and SysRem): line scale consistent with 1, residuals at the noise level.
- Speed for 44 orders x 79 exposures x 1848 pixels: filter 0.35 s (once); `process` 0.07 s (numpy, not optimised).

## 8c. Stage 3: high-resolution model and likelihood

The code is in `chatak/highres_model.py` (`HighResModel`: one night). Forward runs only; fits are stage 4.

```python
data = chatak.load(mode='forward-occultations', priors=priors, pout=..., code='bear',        # or 'petit'
                   highres={'IGRINS': night}, highres_settings={'phase_function': 'dayside'},
                   star_effective_temperature=5605., bear_settings=...)
out = data.generate_highres_models()['IGRINS']
```

- `out`: `wavelength`, `spectrum` (broadened, planet's rest frame), `velocity`, `planet` ($p$), `timeseries`
  ($\hat S(1+p)$), `filtered` ($\mathbf G$), `loglike`.
- Priors: `Kp` (needed), `dv` (0), `vrot` (0), `sigwind` (0), `linescale` (1), each also per data set (`dv_IGRINS`).
- Defaults: R = 250,000 (`'bear'`, as BeAR's example) or `'lbl'` with `lbl_line_sampling=4` (`'petit'`, the same R), and the
  wavelength range that the data need. `code='bear-native'`: stage 5.
- **Broadening**: rotation profile (Gray 2005) and Gaussian in one kernel, in velocity, on the irregular grid of the model;
  then cubic interpolation at the shifted pixels.
- **Emission**: $F_p$ and $F_\star$ are broadened separately and shifted with $v_j$ and $v_{\star,j}$ (Eq. 4). $A(\varphi)$ is
  BeAR's $[(1-\cos2\pi\varphi)/2]^2$ by default (`phase_function=None`: constant; the default with BeAR's likelihood, see 8f). It is 0.53 at $\varphi=0.325$.
- Likelihood: Eq. 15 with uncertainties, Eq. 16 without. `linescale=None` in `HighResModel.loglike` is Eq. 17.
- Stellar contamination is not applied to the high-resolution model.
- Two implementations: `backend='numpy'` (reference) and `'numba'` (default). They agree to 1e-9.

**The level of the planet signal must be removed from the model.** A depth without lines multiplies each spectrum by a
constant, like the throughput: the normalisation and the time patterns of the data contain it. Left in the model, it
does not pass through the filter unchanged and looks like signal. In the simulated transit (1% depth) it moved the line
scale from 1 to 0.5 (33 sigma) and gave a planet without lines $\ln\mathcal L=-477$ instead of 0. `process` now subtracts
from $p$ the best-fitting multiple of $\hat S$ in each spectrum. BeAR only removes a mean after the filter
(`filter(remove_level=False)` does the same, for the comparison in stage 5). Emission is less affected (WASP-77 A b:
$\ln\mathcal L$ changes by 9 to 15).

**Checks** (tests/test_highres_model.py, 28 tests; tests/Check_highres_model.py, WASP-77 A b)
- $p$ against the simulation (each line at its shifted position): largest error 2e-5 of the largest signal.
- Six simulated nights: $K_p$ -0.1 ± 0.7, $\Delta v$ 0.04 ± 0.07 km/s from the truth, line scale 0.970 ± 0.021.
- **WASP-77 A b** (one H2O + CO model, no fit): highest $\ln\mathcal L$ at $K_p$ = 192 km/s (published: 192),
  $\Delta v$ = -6 km/s, with both codes; detection statistic 26, scatter 1.6 away from the planet. Best line scale 0.62
  (`'petit'`), 0.50 (`'bear'`, without CIA and with other line lists): the temperature profile was not fitted.
- Model resolution (R = 125,000 / 500,000 instead of 250,000): $\ln\mathcal L$ changes by at most 1.8 / 0.2.
- Time per likelihood, 44 orders x 79 exposures, one laptop core: 41 ms (numba), 700-850 ms (numpy), without the spectrum.
- Low-resolution likelihoods are unchanged.

**Known limits of the method** (for stage 6)
- $N$ in Eqs. 15-17 (the published form) ignores that the filter also removes noise: uncertainties are too small by
  $\sqrt{1-n/n_{\rm exp}}$ ($n$ patterns including the constant). 520 simulations (9 of 60): scatter 1.07 ± 0.03 of the quoted
  error, and 0.99 with $N(1-P_{jj})$. For WASP-77 A b (5 of 79): 3%.
- The patterns adapt to the planet: the line scale is low by about 1% (3 components), 2.5% (5), 5% (8) in the simulation (two
  orders); not if the patterns are those of planet-free data. Use few components.
- The scatter of 1.6 (ideal: 1) points to correlated residuals in the real data, which the noise scale does not describe
  (part of it may be wings of the planet's own signal): uncertainties from real data may be too small.

## 8d. Stage 4: fits with high-resolution data

```python
data = chatak.load(wavelength, depth, depth_err, ..., highres={'IGRINS': night}, code='bear')     # joint fit
data = chatak.load(priors=priors, pout=..., highres={'IGRINS': night}, code='petit')              # high-resolution data alone
res = data.fit(...)
out = res.model.generate_highres_models()       # at the posterior medians, or for given parameter values
```

$\ln\mathcal L_{\rm total}=\ln\mathcal L_{\rm LR}+\sum\ln\mathcal L_{\rm HR}$, with the likelihoods of sections 8 and 8c. The atmosphere is the same,
unless its priors name data sets (`isotemp_IGRINS`).

- `data.instruments` are the LR data only, `data.highres_instruments` the HR data sets. An HR data set needs no `mode` (it has
  its own; transmission and eclipse data can be combined, then give `mode` as a dict of the LR instruments).
- **Resolution of the HR model**: 250,000 (`'bear'`) or `'lbl'` with `lbl_line_sampling=4` (`'petit'`). In joint fits, one
  `resolution` for all means the LR instruments; `{'NRS1': 100000, 'IGRINS': 500000}` sets both. `lbl_line_sampling` is one number for
  all instruments (LR instruments with `'lbl'` also get 4 by default in a joint fit).
- **Priors** of `Kp`, `dv`, `vrot`, `sigwind` must have bounds or be normal (10 sigma are used): they set the wavelength range.
- **Line scale**: `linescale_<ins>` log-uniform from 0.01 to 100 is added, with a message, for HR data without a line scale
  prior. A fixed prior of 1 switches it off. A prior `linescale` without a name applies to all HR data and all
  `'crosscorr'` instruments together.
- Data sets with the same atmosphere and resolution share one spectrum (as before; with `'petit'` if their ranges overlap).
- HR spectra are only computed for the likelihood, not for plots or `evaluate`.
- **Saved in the output folder**: `highres_<ins>.npz` (data, mask, filter; 49 MB for WASP-77 A b); `highres_settings` and
  `highres_resolution` in setup.txt. `load(pin=...)` restores them. A `phase_function` given as a function is saved as its values.
- Not for HR data: `evaluate`, `opacity_contributions`, `check_sampling` (it compares the binned spectra of the LR data).
- `code='bear-native'`: section 8e.

**Checks** (tests/test_highres_fit.py; tests/Check_highres_fit.py)
- Joint $\ln\mathcal L$ = that of a separate LR run + that of each night; restored runs give identical values (both codes).
- LR likelihoods and spectra without HR data are identical to those before stage 4.
- Short sampler runs (15 iterations), also with two processes. No complete retrieval yet: stage 6, on the cluster.
- WASP-77 A b with a simulated LR eclipse spectrum: time per joint likelihood on one laptop core 1.8 s (`'petit'`) and 2.9 s
  (`'bear'`, CPU), of which 1.6 s and 2.6 s are the HR spectrum and 0.05 s the HR likelihood. The time of the spectrum decides.
- The HR likelihood depends slightly on the first wavelength of the pRT model (every 4th opacity point is used): 0.05 in
  $\ln\mathcal L$ in the simulated nights.

## 8e. Stage 5: high-resolution data with `code='bear-native'`

```python
data = chatak.load(..., highres={'IGRINS': night}, code='bear-native', bear_settings={..., 'use_gpu': True, 'likelihood': 'bear'})
```

**`'likelihood': 'chatak'`** (default). One BeAR object for all data. Observations without data make its grid cover the HR range; one
`computeModel` call gives the binned LR spectra and the spectrum on the grid. chatak then does the same as with `code='bear'`.
- All data have the same resolution: 250,000 if none is given (a message says so); different values are an error.
- $F_\star$ (eclipses) is interpolated from the stellar grid as BeAR does it. BeAR's stellar contamination is divided out of the HR
  part (it applies to the LR data only, as with the other codes).

**`'likelihood': 'bear'`**. BeAR computes everything. chatak writes the folder `<pout>/bear_native/folder` (65 MB for
WASP-77 A b, written again only if the data change): settings, LR data, and one file per HR data set and number of patterns.
- Only used pixels are written. The patterns are made independent of a constant, which BeAR adds itself.
- Eclipses: `#reinject_model 1` and `#phase_function 1`. Transits, and other phase functions: `#model_scale` $=W_j\hat S_{ji}$.
- `kp` = `Kp`, `vsys` = `dv` (relative to `#vsys_ref` $=v_{\rm sys}$), `alpha` = `linescale`, `sigma_inst` from $\mathcal R$.
- LR and HR data have their own resolutions.
- Errors for: clouds; `Kp`, `dv`, `vrot`, `sigwind`, `linescale` priors, resolving powers, or `limb_darkening`/`star_smoothing` that differ
  between HR data sets; velocities beyond ~280 km/s (BeAR's grid ends at 300); more than 512 exposures on the GPU.
- No phase function by default, and an error for transits whose weights change (8f).
- The default line scale prior is one for all HR data (`linescale_A_B`).
- `generate_highres_models` and the plots use a second BeAR object with the `'chatak'` option (built when needed).

**Differences between the two likelihoods.** To compare them, use `night.filter(..., row_degree=2, remove_level=False)`; BeAR's
likelihood always has these. What remains:

| Cause | Change of $\ln\mathcal L$, WASP-77 A b |
|---|---|
| BeAR keeps the star at rest in the observatory frame (chatak: $v_{\rm sys}+v_{\rm bary}$, here 1.7 km/s), without smoothing | +9.8 |
| BeAR's quadratic counts only the used pixels | +0.9 |
| Linear interpolation, kernels on the grid points | +2 |
| Total (339.3 instead of 326.6) | +12.7 |

The effect on *changes* of $\ln\mathcal L$ is up to ~9 (for 1 dex in H$_2$O), i.e. not negligible: for eclipses with $v_{\rm bary}$ of tens of
km/s it can be larger. Transits have no star in the model, and agree to 0.2 in the simulated nights. The stellar lines in the
mean IGRINS spectrum are at +2 km/s, which agrees with the file's $v_{\rm sys}$ (chatak's convention).

**Checks** (tests/test_highres_native.py; `tests/Check_highres_fit.py --bear-filter`, then `--compare`)
- `'chatak'` against `code='bear'`: 0.02 (simulated transits), 0.005 (WASP-77 A b) in $\ln\mathcal L$.
- `'bear'` against `'chatak'`: transits 0.2 to 0.3 without uncertainties (0.1% of large changes); with them ~1 to 2 and 1% of the changes (BeAR's polynomial is
  unweighted); eclipses 1% for a star without lines.
- The file that chatak writes for WASP-77 A b gives the same as BeAR's own example file: $4\times10^{-7}$ (without the exposure
  blurring of BeAR's file, which changes $\ln\mathcal L$ by 0.6 to 1.4).
- LR part of joint fits = LR fit (both options; offsets, `sigma_w`, convolution, response functions, contamination); all
  temperature profiles; FastChem; restored runs; short sampler runs. LR results without HR data are unchanged (difference 0).
- Time per joint likelihood on the laptop CPU: ~1.5 s for both options (`code='bear'`: 2.0 s).
- **Not yet checked: the GPU.** `tests/cluster/submit_highres_native_check.lsf` compares all options on the GPU with `code='bear'` on the CPU,
  and measures the times (the ones in section 5 are BeAR's and an estimate). Run it before retrievals with `bear-native`.
- BeAR's `highResLayout` crashes in CPU builds (`totalPixels()` is only set with the GPU memory); chatak does not use it.

## 8f. Stage 6: validation

**Cluster retrievals** (`tests/Retrieval_highres.py`, `tests/cluster/submit_highres_retrievals_gpu.lsf`; results of jobs 1, 2, 5, 9 below)
- `code='bear-native'` on the GPU, WASP-77 A b IGRINS night. 13 free parameters: H2O, CO, CO2, CH4, the Madhusudhan & Seager profile (6), `Kp`,
  `dv`, `linescale_IGRINS`. Priors of BeAR's paper. `log10Pset = -6` (fixed) makes `Tref` the temperature at the top, as T0 in the papers.
- Configurations: 1 real planet, `'chatak'`; 2 `'bear'`; 3 eight components; 4 R = 125,000; 5, 6 simulated planet injected into the real
  night at ($K_p$, $\Delta v$) = (-200, -20) and (-150, 50); 7 the same with white noise; 8 as 5 with a simulated LR eclipse spectrum.
- Injection as in Appendix C of BeAR's paper: observed fluxes $\times(1+p)$ at velocities away from the real planet, new patterns; $p$ at R = 500,000.
- `python Retrieval_highres.py --compare`: table with the published values. Not included, unlike in the papers: 13CO, H2S, NH3, HCN (`--species`).
- 9: as 2 with `--slices 40`, to test whether the default steps of the sampler are enough (see the `'regressors'` result in 8a).
- GPU check of stage 5 passed (V100, 2026-12-28): the lnL of `'bear'`, and of `'bear-native'` with chatak's likelihood, agree to 0.01-0.02 on the
  GPU and the CPU; BeAR's own likelihood is 11 higher (it subtracts a quadratic), with similar changes. Time per likelihood: 0.12 s
  (chatak, mostly CPU), 0.008 s (BeAR). Estimated run times: 6-20 h (chatak), 2-6 h (bear).

**Results of the first four jobs (2026-12-29)**, V100 32 GB, 6 processes: 6.9 h (1), 0.9 h (2), 5.6 h (5), 3.1 h (9).

| | 1: `'chatak'` | 2: `'bear'` | 9: `'bear'`, 40 slices | 5: injection (injected) |
|---|---|---|---|---|
| log H2O | -3.89 (+0.13 -0.12) | -4.40 | -4.20 | -3.74 ± 0.15 (-3.7) |
| log CO | -3.90 (+0.16 -0.14) | -4.06 | -3.89 | -3.59 ± 0.26 (-3.7) |
| T(0.1 bar) | 1794 (+184 -111) | 21,600 | 2914 | 1539 (+114 -88) (1846) |
| log line scale | 0.31 ± 0.42 | -1.12 | 0.37 | 1.14 (+0.21 -0.32) (0) |
| Kp, dv | 191.6 ± 0.9, -6.7 ± 0.5 | 192.2, -7.3 | 192.5, -7.3 | -197.4 ± 1.4, -21.2 ± 0.8 (-200, -20) |
| ln Z; highest ln L | 335.2; 363 | 466.4; 502 | 481.6; 534 | 174.7; 200 |

- **1 agrees with the published values.** 2.3% of the posterior has temperatures above 2900 K (the end of the opacity tables), only in the deep
  atmosphere, so no temperature limit was added. Noise factor 1.54.
- **2 and 9 are not usable**: 77% of 2 is above 10,000 K, 9 has a narrow temperature peak of ~3000 K near 0.03 bar. The cause is the star, not the
  sampler or the GPU (lnL reproduced on the laptop to 1.5). BeAR puts the stellar lines at rest in the observatory frame, 1.7 km/s from the star. For a
  hot, bright planet, $F_p/F_\star$ then has a signal of the shape of shifted stellar lines, which does not move with the planet and fits
  something in the data (probably small wavelength drifts of the stellar lines). In chatak's likelihood, with BeAR's filter, moving the star by
  -1.7 km/s changes lnL of 2's best model from 345 to 476. BeAR's example smooths the star by 200 grid points (240 km/s), chatak used the instrument
  resolution (2.4 points). lnL with BeAR's likelihood, 2.4 / 200 points: best model of 1: 390 / 377; 2: 503 / 383; 9: 534 / 434.
  240 km/s is now the default for eclipses with BeAR's likelihood (`highres_settings['star_smoothing']`; 0: sharp lines, as in jobs 2 and 9).
- The level that BeAR leaves in the model adds to it: the best model of 9 without its lines still gains 53 with BeAR's filter, 5 with chatak's.
- Even with the smoothing, 9's model is better than 1's in BeAR's likelihood (434 / 377). Smoothing the star in chatak's likelihood also raises it above
  1's (378 / 363). So the temperatures depend on the treatment of the star; sharp lines at the right velocity (chatak's default) are the physical choice.
- **9 found a better solution than 2** (lnL 534 / 502): the default sampler steps missed it. Job 10 tests the same for 1.
- **5**: abundances within 0.4 sigma. The temperature gradient is too small (T(1 bar): -3.9 sigma) and the line scale too large (+4.4 sigma): the known
  degeneracy (weaker gradient x larger scale). With the noise factor of 1.75 this is about 2 sigma. The noise test in the job gave 3.99, because the
  real planet was in the data; it is now avoided (`planets` of `noise_tracks`).
- The noise factors of 2 and 9 (3.5, 4.2) are mostly an offset of the mean (-3.3, -4.0; scatter 1.2), from the signals that do not move.

**Results of jobs 6, 7, 8 and of 9 with the smoothed star (2026-12-30)**, V100 32 GB, 6 processes: 4.8 h (6), 5.0 h (7), 6.7 h (8).

| | 6: injection (injected) | 7: white noise (injected) | 8: injection, HR + LR (injected) | 9: real planet, `'bear'`, star 240 km/s |
|---|---|---|---|---|
| log H2O | -3.57 (+1.09 -0.40) (-3.7) | -3.70 (+0.47 -0.25) (-3.7) | -3.76 ± 0.09 (-3.7) | -3.94 (+0.17 -0.13) |
| log CO | -5.08 (+1.03 -2.92) (-3.7) | -3.79 (+0.49 -0.35) (-3.7) | -3.62 ± 0.20 (-3.7) | -3.79 (+0.23 -0.20) |
| C/O | 0.22 (+0.09 -0.15) (0.5) | 0.45 ± 0.11 (0.5) | 0.58 ± 0.09 (0.5) | 0.58 ± 0.08 |
| T(0.1 bar) | 1933 (+230 -208) (1846) | 2074 (+252 -141) (1846) | 1845 (+343 -15) (1846) | 1999 (+98 -91) |
| log line scale | 0.29 ± 0.50 (0) | 0.00 ± 0.27 (0) | 0.060 ± 0.033 (0) | 0.67 ± 0.07 |
| Kp, dv | -150.3 ± 1.7, 49.9 ± 1.0 (-150, 50) | -198.6 ± 1.4, -20.3 ± 0.8 (-200, -20) | -197.4 ± 1.4, -21.1 ± 0.8 (-200, -20) | 191.6 ± 1.0, -6.8 ± 0.6 |
| ln Z; highest ln L; ln L of the injected values | 113.4; 136.5; 121.8 | 156.0; 178.8; 173.7 | -276.2; -247.5; -252.1 | 387.8; 415.6 |
| noise factor | 1.68 ± 0.08 | 1.20 ± 0.06 | 1.70 ± 0.09 | 1.45 ± 0.07 |

Deviation of the injected values in Gaussian sigma, from their quantile in the posterior (right for lopsided posteriors, unlike the column
`(med-inj)/sigma` of the summaries). $f$: $\ln\mathcal L_{\rm HR}$ divided by $f$, calculated by re-weighting the saved nested samples:

| Job, $f$ | H2O | CO | T(0.1 bar) | Kp | dv | line scale | C/O | rms of 10 |
|---|---|---|---|---|---|---|---|---|
| 7 (white), 1 | 0.0 | 0.3 | -1.6 | -1.2 | 0.5 | 0.0 | 0.5 | 0.9 |
| 5, 1 | 0.3 | -0.4 | 2.1 | -1.8 | 1.5 | -2.4 | -0.7 | 1.5 |
| 5, 2 | 0.1 | -0.4 | 1.7 | -1.4 | 1.2 | -1.9 | -0.5 | 1.2 |
| 5, 2.9 | 0.0 | -0.3 | 1.4 | -1.2 | 1.0 | -1.7 | -0.4 | 1.0 |
| 6, 1 | -0.3 | 1.2 | -0.4 | 0.2 | 0.1 | -0.5 | **3.5** | 1.2 |
| 6, 2 | -0.6 | 1.1 | -0.4 | 0.0 | 0.2 | -0.5 | 2.7 | 1.0 |
| 6, 2.9 | -0.8 | 1.0 | -0.4 | 0.0 | 0.2 | -0.4 | 2.3 | 0.9 |
| 8 (joint), 1 | 0.7 | -0.4 | 0.1 | -1.9 | 1.5 | -1.7 | -0.9 | 1.0 |

(The 10 are H2O, CO, T at 0.01, 0.1 and 1 bar, Kp, dv, line scale, C/O, [(C+O)/H]; they are not independent, and 5 and 8 have the same HR data.)
- **7: the method is unbiased with white noise.**
- **5**: the offsets of T and the line scale are 2.1 and 2.4 sigma, not 3.9 and 4.4 as given above.
- **6**: H2O, temperatures, and velocities are right. CO is not detected at these velocities (2 sigma at the planet, 4 sigma peaks elsewhere in its map),
  and C/O is wrong by 3.5 sigma: the noise problem in its clearest form.
- **8**: LR data fix the line scale (error 0.03 instead of 0.26 dex) and the temperatures at 0.01-0.1 bar. 22% of the posterior is a second family of
  profiles with T(0.1 bar) of ~2200 K and the same ln L, hence the lopsided error. The parameters that only HR determines (Kp, dv) and the line scale are 1.5-1.9 sigma off.
- **9** agrees with job 1 and the published values in H2O, CO, C/O, Kp, dv; lnZ 388 (paper: 382). Its temperatures and line scale are not reliable:
  (1) without its lines, its best model still gains 60 of 408 in ln L in BeAR's likelihood (chatak's: -9 of 341); (2) the sampler did not find the best solution, although
  it had 40 slices: the ~3000 K model of the first job 9 has ln L = 434.5 in the same smoothed likelihood, the best model of the new run 408.2 (laptop, both).
  The weight of the hot solution could not be measured (re-weighting the first job 9: ln Z ~ 391, one effective sample; new job 9, same way: 386).
  In chatak's likelihood the order is right: job 1's best model 357.5, new 9 340.6, first 9 330.4. So `'chatak'` is the one for results, `'bear'` a cross-check.

**Correlated-noise correction** (to be decided): divide $\ln\mathcal L_{\rm HR}$ by $f\approx2$, which makes the errors ~1.4 times larger. The noise test gives 1.7 for
the injections, but also 1.2 with white noise; 1.7 / 1.2 = 1.4, as in the 50 injections below. With $f=2$ the rms deviation is 1.2 (job 5) and 1.0 (job 6).
What it does to the joint fit could not be found by re-weighting job 8 (too few samples in the region of the new posterior): it needs a new run.

**Results of jobs 2 (star smoothed), 3, 4, 10 (2026-12-31)**, real planet, V100 32 GB, 6 processes: 0.7 h (2), 5.8 h (3), 4.1 h (4), 14.6 h (10).

| | 1: reference | 10: 40 slices | 4: R = 125,000 | 3: 8 components | 2: BeAR's likelihood |
|---|---|---|---|---|---|
| log H2O | -3.89 (+0.13 -0.12) | -3.90 (+0.14 -0.12) | -3.92 (+0.14 -0.10) | -3.88 (+0.13 -0.11) | -3.95 (+0.18 -0.13) |
| log CO | -3.90 (+0.16 -0.14) | -3.89 (+0.20 -0.18) | -3.92 (+0.22 -0.19) | -3.91 (+0.22 -0.23) | -3.79 (+0.23 -0.19) |
| C/O | 0.49 (+0.09 -0.06) | 0.51 ± 0.08 | 0.50 ± 0.08 | 0.48 ± 0.11 | 0.59 ± 0.08 |
| T(0.01 bar) | 1606 (+85 -147) | 1605 (+87 -110) | 1590 (+90 -125) | 1577 (+88 -87) | 1948 (+81 -77) |
| T(0.1 bar) | 1794 (+184 -111) | 1779 (+144 -98) | 1785 (+258 -96) | 1806 (+275 -98) | 2004 (+105 -91) |
| log line scale | 0.31 ± 0.42 | 0.24 (+0.46 -0.28) | 0.20 (+0.44 -0.24) | 0.12 (+0.25 -0.17) | 0.67 ± 0.07 |
| Kp, dv | 191.6 ± 0.9, -6.7 ± 0.5 | 191.4 ± 0.9, -6.6 ± 0.6 | 191.8 ± 1.1, -6.8 ± 0.7 | 191.8 ± 1.0, -6.9 ± 0.6 | 191.6 ± 1.0, -6.7 ± 0.6 |
| ln Z; highest ln L | 335.2; 363.3 | 334.9; 361.9 | 335.0; 362.5 | 301.8; 328.3 (other data) | 387.3; 415.6 |
| noise factor | 1.54 | 1.53 | 1.51 | 1.42 | 1.42 |

- **10**: ln Z and posteriors as in 1, so the default steps are enough with chatak's likelihood. The errors differ by 5-25% between the runs (up to ~45% for the slope a1).
- **4**: no difference at R = 125,000; the run is 40% faster. chatak warns that the lines are not well sampled (R < 4 x 45,000).
- **3**: 8 components give the same result.
- **2** = new job 9 (all within 0.1 sigma), so both missed the 3000 K solution (ln L 434.5 against 408.2 on the laptop). T(0.01 bar) is 340 K (2.4 sigma) hotter than in 1: the phase function (below).

**Cause of the hot planets with BeAR's likelihood (2026-12-31; replaces the explanation by the star alone above): the phase function.**
Our runs used chatak's default `phase_function='dayside'` (weight 0.53 to 0.98 in this night); BeAR's paper did not (its Sect. 5.2), and smoothed the star.
BeAR's likelihood leaves the level of the planet in the model. With a constant weight the time filter removes it; with a growing one,
$W_j\hat S_{ji}$ x level stays, a slow change of the star and telluric lines that fits leftovers in the data and grows with the brightness of the planet. Real
spectra are normalised, so they have no such signal. chatak's likelihood removes the level, and can use a phase function. ln L (laptop), model / same model without lines:

| Likelihood, star, phase function | best model of job 1 | 3000 K model (first 9) | best model of new 9 |
|---|---|---|---|
| BeAR, 240 km/s, dayside (jobs 2, 9) | 377 / 18 | 435 / 65 | 408 / 60 |
| BeAR, 240 km/s, none (the paper) | 335 / 0 | 350 / 0 | 323 / 0 |
| BeAR, sharp, none | 338 / 0 | 353 / 0 | 326 / 0 |
| chatak, sharp, dayside (job 1) | 358 / 0 | 330 / -37 | 341 / -9 |
| chatak, 240 km/s, dayside, level not removed | 376 / 17 | 424 / 54 | 400 / 51 |
| BeAR, 240 km/s, none, best line scale | 376 | 379 | 372 |
| chatak, sharp, none, best line scale | 374 | 377 | 368 |

- The jobs 2 and 9 (all runs) should be repeated without phase function. The paper's T(0.1 bar) is 1816 (+86 -71) K, log line scale 0.25 (+0.74 -0.38): like job 1.
- Without phase function the 3000 K model is still as good as job 1's (+3; neither was fitted with this setting): only new retrievals can tell its weight.
- The data prefer no phase function: job 1's model gains 17 in chatak's likelihood (best line scale 0.69 instead of 0.98). To be tested with a retrieval.
- Choice of $f$: (rms of deviation / error)$^2$ from injections at many velocities (`Check_highres_uncertainties.py`): 1.40$^2$ = 2.0 here; BeAR's paper: rms ~1.7 from 4
  injections ($f$ ~ 3). It cannot be a free parameter of $\ln\mathcal L_{\rm HR}/f$: the likelihood would always choose the smallest $f$.

**What the filter leaves of a planet without lines** (2027-01-01; WASP-77 A b night, 4 patterns, `process` of a constant p; noise 6115 ppm per pixel):

| Signal | level left in the model (BeAR's likelihood) | level removed (chatak's) |
|---|---|---|
| 1000 ppm, no phase function | 0.000 ppm | 0.000 ppm |
| 1000 ppm, dayside phase function | 6.8 ppm (expected detection 2.7 sigma) | 0.000 ppm |
| the same with the line scale 4.7 of jobs 2 and 9 | 32 ppm (12.6 sigma; $\Delta\ln\mathcal L=60$ is 11 sigma) | 0.000 ppm |
| 15,000 ppm, transit in the middle half of the night | 739 ppm (290 sigma) | 0.000 ppm |

With a constant weight, $\hat S_{ji}$ x level is a combination of the removed patterns; with $W_j$ it is not. **BeAR's likelihood must not be used for transits with
exposures out of transit** (see also section 8c), nor for eclipses with a phase function.

**In the code** (2027-01-01), for `code='bear-native'` with `'likelihood': 'bear'` (fits only; forward runs and the other likelihoods are unchanged):
- Eclipses: `highres_settings['phase_function']` is None by default (a message says so). One that changes in time can be given, with a warning; restored runs keep theirs.
- Transits: an error if `transit_weight` changes by more than 0.1% of its maximum.
- `Retrieval_highres.py --phase-function dayside|none`; default: none with BeAR's likelihood (folder tag `_nophase`), dayside with chatak's. Simulated planets always have the dayside one.
- Single likelihoods of the real planet (laptop, `--check`) without phase function: 351.6 (chatak's) and 354.3 (BeAR's), and the changes with each parameter agree to 1.3. With
  the dayside one, BeAR's likelihood prefers hotter planets (+20 for +200 K) and larger line scales (+21 for +0.2).
- The simulated transits of `test_highres_native.py` now have constant weights. BeAR's and chatak's ln L differ by up to 0.8 there (R = 100,000), and by 0.2 at 45,000: BeAR computes line profiles on
  its grid points, and its grid cannot be finer than the opacity tables (~0.7 km/s). Before, this was hidden by the level, which made ln L ~ -580 instead of -25.

**Jobs 11 to 13** (written 2027-01-01, not yet run): 11: job 1 without phase function; 12: job 2 without phase function (replaces 2 and 9); 13: job 8 with the noise factor 2. All in gpuv100.
**Jobs 14 to 16: simulated transits** (`Retrieval_highres.py --transit`, written 2027-01-02, not yet run; also gpuv100). All retrievals before were eclipses.
- Night: that of WASP-77 A b (real noise, tellurics, star) with new phases: 79 exposures in 4.8 h around a 3 h transit (period 3.52 d, trapezoidal weights from 0 to 1).
- Planet: like HD 209458 b, isothermal (1400 K), log H2O = log CO = -3.3, grey deck at 10 mbar, Kp = 145, dv = -20 km/s. Its whole depth (1.5%) is in the data, so the removal of the level is tested, too.
- 14: white noise; 15: real noise, noise factor 2; 16: 15 with transit depths at 1.5-2.4 micron (40 ppm) and free Rp/Rs. Free: 4 species, T, cloud top, Kp, dv, line scale.
- Laptop: detection 26 sigma at the injected velocities; with white noise ln L is highest at the injected dv and line scale. WASP-77 A b is still in the data of 15 and 16, 65 to 180 km/s away
  from the planet: it can make the factor of their noise test a little too large (1.7 instead of 1.4-1.5).
- Questions: 14 within ~2 sigma; 15 and 16 too (with the noise factor); does 16 remove the degeneracies between T, cloud top, line scale and abundances.

Questions for 11 to 13: does 12 agree with 11 and the paper; is the 3000 K solution gone; is ln Z of 11 higher than that of 1 (335.2); are Kp, dv, and the line scale of 13 within ~1 sigma.

**`highres_settings['noise_factor']`** (2027-01-01; default 1): $\ln\mathcal L_{\rm HR}$ of a data set is divided by it. All codes. Errors grow by about its square root, so it is the square of
the ratio (true / quoted uncertainty). With BeAR's likelihood, which only returns LR + HR, the LR points get the weight $f$ and the sum is divided by $f$; one value for all HR data.
LR data (also with `'crosscorr'`) are not changed. Maps and detections stay in units of white noise; `noise_test` returns `remaining` = factor / $\sqrt f$.
`Retrieval_highres.py --noise-factor 2` (folder tag `_f2`).

Published results for this night:

| | BeAR's paper (2026) | Smith et al. 2024a | Line et al. 2021 |
|---|---|---|---|
| log H2O | -3.74 (+0.15 -0.12) | -3.97 (+0.11 -0.10) | (range of the mixing ratio: 0.95-1.5e-4) |
| log CO | -3.65 (+0.22 -0.20) | -3.81 (+0.19 -0.17) | (1.2-2.6e-4) |
| C/O | 0.57 ± 0.07 | 0.59 ± 0.07 | 0.59 ± 0.08 |
| [(C+O)/H] | -0.29 (+0.17 -0.15) | -0.53 (+0.16 -0.13) | -0.48 ± 0.14 |
| $K_p-192.06$, $\Delta v$ (km/s) | -0.45 ± 0.9, -6.6 ± 0.6 | -1.26 ± 0.85, -5.3 ± 0.5 | |

**Are the uncertainties right?** (`tests/Check_highres_uncertainties.py`, run on the laptop 2026-12-28; no retrievals)
50 injections at different velocities. For each, the shift of the best fit from the injected values to first order (score and Fisher
matrix), divided by its quoted uncertainty. The scatter of this ratio should be 1 (mean of 7 parameters; one parameter: ± 10%):

| Noise | 4 components | 8 components |
|---|---|---|
| white | 1.11 | 1.11 |
| real (IGRINS) | **1.40** (1.3 to 1.5) | 1.48 (1.4 to 1.6) |

- With real noise, the quoted uncertainties are too small by a factor of about 1.4. BeAR's paper: 1.5 to 2.2 from four retrievals.
- Most of it comes from correlated noise in neighbouring pixels: correlation 0.37 one pixel apart, 0.02 to 0.03 for 2 to 10 pixels
  (white noise: 0). The likelihood counts every pixel as independent. This correlation alone predicts factors of 1.24 to 1.33.
- With real noise there are also shifts of the temperature gradient and the line scale (degenerate with each other): +0.6 sigma on average with
  4 components, -0.9 with 8; none with white noise. H2O, CO: +0.2 and +0.1 with 4, -0.4 with 8. Four components are the better choice here.
- "Quoted" means the uncertainty from the same (linearised) fit, not a published value. Uncertainties of the real retrievals should be like those of
  BeAR's paper, which has the same likelihood and the same problem: it says so itself (Sect. 6.1, App. C.2), and names correlated
  residuals as the likely cause. It did not correct its results; it recommends calibration with injections.
- The planet injected here is weaker than the real one (lnL gain 180; BeAR's paper: lnZ 382), so its uncertainties are ~1.5 times larger.
- Limits: linearised model; the 50 injections share the noise of one night, so they are not fully independent; other nights and instruments can differ.
- Until there is a correction in the likelihood, multiply uncertainties from this night by ~1.4. Possible correction (not implemented; to be
  decided): divide $\ln\mathcal L_{\rm HR}$ by a factor for the correlation, measured from the residuals or given by the user (here $1.4^2\approx2$).
  It also matters for joint fits, where HR data now have too much weight against the LR data.

**Bug fixed**: with `code='bear-native'` and eclipses, all retrieval plots and `get_atmosphere` failed (`KeyError`): BeAR's occultation model does not
return its atmosphere. It now comes from BeAR's transmission model with the same temperatures and chemistry (`NativeRetrieval.structure_object`;
no spectra are computed with it). Likelihoods are unchanged. Test: `test_atmosphere_of_eclipses`.

## 8g. Stage 7: diagnostics and plots

The code is in `chatak/highres_maps.py` (calculations for any planet spectrum) and `chatak/plots.py` (`RetrievalPlots` methods; median model of a fit):

```python
figures = chatak.RetrievalPlots(res)
figures.velocity_map(save=True)                     # detection in Kp and dv; species='H2O': only its lines
figures.trail(save=True)                            # cross-correlation of each exposure, and their sum in the planet's rest frame
figures.components(save=True)                       # detection and line scale for 1 to 12 time patterns
figures.noise_test(save=True)                       # factor by which the uncertainties are too small
```

- With $X=\sum q\,\mathbf f\cdot\mathbf G$, $Y=\sum q\,\mathbf G\cdot\mathbf G$, $q=N/\chi^2(0)$: best line scale $X/Y\pm Y^{-1/2}$, detection $X/\sqrt Y$ (its
  uncertainties, for white noise). Each point of a map is processed like a likelihood of the fit. The sum along the trail is $X$ to ~1%.
- After a fit, the model only covers the velocities of the priors: `load.highres_copy` sets up a model for wider ranges (once per session).
- **Noise test**: the planet is subtracted, and the same spectrum is searched at 200 velocities without a planet. The scatter of the detections is
  1 for independent pixels. **Calibrated uncertainties** = those of the fit times this factor. Approximate: one factor for all
  parameters; not for the parameters that low-resolution data determine in a joint fit.
- `sigma_w` cannot do this. It measures the noise of the single pixels, which the likelihood already gets right (the noise scale is eliminated), not their
  correlation. Toy (lines in 4000 pixels, 3000 repetitions), scatter / uncertainty without and with a fitted `sigma_w`: given errors 1.4 times too
  small: 1.42, 1.01; correlation of 0.37 between neighbours: 1.25, 1.24 (median `sigma_w` = 0).
- Number of time patterns: choose it with the *expected* detection or injections, not with the highest measured one.

WASP-77 A b with a model close to the published one (`tests/Check_highres_maps.py`, no retrieval, laptop, 2026-12-28):
- Detection 26 at $K_p$ = 192, $\Delta v$ = -6.6 km/s (grid 4 x 2 km/s); H2O alone 24, CO alone 9.
- Noise test: 1.43 and 1.50 (± 0.08; two sets of velocities), white noise 1.06 ± 0.05. The injections of section 8f gave 1.40 (real), 1.11 (white).
  In units of the real scatter, the detection is ~18.
- 3 to 6 time patterns give nearly the same detection and line scale (within 0.02); the expected detection is highest for 2-3 and falls slowly.

`tests/Retrieval_highres.py` makes the figures and `calibrated_errors.txt` at the end of a retrieval; `--plots` makes them for finished ones.
Tests: tests/test_highres_maps.py (9).

## 9. Plan

| Stage | Content | Status |
|---|---|---|
| 1 | `'crosscorr'` likelihood for LR (JWST) depths | implemented 2026-12-27; passed on the cluster 2026-12-28 |
| 2 | `HighResData` container: masking, PCA/SysRem/basis, projection, save/restore | implemented 2026-12-27 |
| 3 | HR model and likelihood in chatak (numpy reference, then numba), `generate_highres_models()` | implemented 2026-12-28 |
| 4 | Joint and HR-only fits with `code='bear'` and `'petit'`; LR results must not change | implemented 2026-12-28; no complete retrieval yet |
| 5 | HR in `bear-native` with both likelihood options; checked against each other and `code='bear'` | implemented 2026-12-28; GPU check passed 2026-12-28 |
| 6 | Validation on the cluster: WASP-77 A b emission, injection tests, model resolution | jobs 1, 5-9 done and evaluated 2026-12-30 (section 8f); 2, 3, 4, 10 on 2026-12-31 |
| 7 | Diagnostics and plots: $K_p$–$\Delta v$ maps, trails, dependence on the number of components, noise test | implemented 2026-12-28 (section 8g) |
| Later | smearing within exposures, JWST time series as HR data | |

**Points to remember in the code**
- Prior names are split at `_`, so base names must not contain underscores.
- `load._atmosphere_priors` must leave out HR and likelihood priors, or instruments stop sharing a spectrum.
- `fit.loglike` assumes `data.wavelength` is not None: HR-only fits have empty dictionaries.
- `model.get_loglikelihood` computes the HR spectra; an invalid one sets `modelOK` to False there.

## 10. References

Brogi & Line 2019, AJ 157, 114; Gibson et al. 2020, MNRAS 493, 2215; Gibson et al. 2022, MNRAS 512, 4618; Gray 2005;
Line et al. 2021, Nature 598, 580; Tamuz et al. 2005, MNRAS 356, 1466 (SysRem); Zucker 2003, MNRAS 342, 1291; BeAR:
arXiv:2611.08489.
