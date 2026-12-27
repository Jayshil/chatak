# BeAR in chatak: GPU speed, the compiled extension, and plans (notes, December 2026)

Notes from the work on `code='bear'` after the first cluster runs: why the first GPU retrieval was slow, what was
measured, what was decided, what was built, and what is still open. File and function names refer to the repository
as of 2026-12-09 (sections 5-9 updated 2026-12-10).

---

## 1. Background

- `code='bear'` (chatak/bear_model.py, chatak/bear_utils.py) computes the atmosphere in chatak and only gives the
  radiative transfer to BeAR's standalone models through BeAR's upstream Python module (`bear.TransmissionModel`,
  `bear.EmissionModel`). Requirements: BeAR stays unmodified; petitRADTRANS is not needed; abundances are VMRs.
- Cluster (DTU, LSF): GPU queue `gpudtuspace` (V100), CPU queue `hpc`; environment in tests/cluster/bear_env.sh;
  BeAR built by tests/cluster/setup_bear.sh (CUDA 12.9, sm_70).
- Laptop: CPU-only BeAR build (branch `cpu-only` of the fork), for forward-model tests only. No retrievals on the
  laptop.

## 2. Occultations on the GPU: BeAR bug and workaround

- `bear.OccultationModel.calcSpectrum` fails on the GPU with "cannot create std::vector larger than max_size()".
- Cause (BeAR): `ForwardModel` stores a reference to the observations (`std::vector<Observation>&`, forward_model.h),
  and the standalone constructors pass a temporary `std::vector<Observation>() = {}`, so the reference dangles. Only
  the occultation GPU path (`initDeviceBuffers`) reads it.
- Workaround in chatak: occultations use `bear.EmissionModel(config, grid, nlev, 'scm', [], symbols, folders)` with
  radius = distance = 1, and depth = F_planet / F_star (binned) x (Rp/Rs)^2 x 1e6 ppm. Identical to OccultationModel
  on the CPU (to 1e-15). Debug script: tests/cluster/bear_occultation_debug.py.
- Also seen in BeAR: `StarSpectrumFile::calcFluxGPU` reads `parameter[0]` of an empty vector (value unused).
- Neither bug has been reported upstream yet.

## 3. Why the first GPU retrieval was slow

Run: free-chemistry injection (tests/Retrieval_bear_injection.py --case free --gpu), 4 instruments (F322W2, F444W,
F150W2-F322, F150W2-F444; 1424/1432/1081/549 model points at R = 2000), dynamic dynesty, nlive 500.
It took ~9.9 h for 1.18 million likelihood calls (~30 ms per call; sampling efficiency 1.85 %).

Timing on the GPU node (tests/cluster/bear_cloud_timing.py, BeAR called directly, 100 levels, 1-5 micron):

| R | points | clear | grey deck as a cloud array |
|---|---|---|---|
| 2000 | 3228 | 0.39 ms | 18.3 ms |
| 20000 | 33005 | 1.15 ms | ~242 ms |

- The deck costs the same whether one layer or forty layers are filled (BeAR's own example,
  `cloud_optical_depth[30, :] = 100`, costs the same as chatak's deck).
- Of the ~18 ms at R = 2000: ~14 ms is pybind11 converting the numpy array to `std::vector<std::vector<double>>`
  element by element, ~3.7 ms is BeAR copying it on the host (two zero arrays of the same size, the transpose in
  `FixedCloudModel`, flattening, and the copy to the GPU).
- Retrieval: 4 instruments x the cloud cost (~25 ms) + ~1-2 ms BeAR + ~3 ms chatak Python = ~30 ms per call.
- Passing the array as a Python list instead of numpy is ~3x slower (laptop: 6.8 ms numpy vs 20.9 ms list at
  R = 2000). There is no way to pass a numpy buffer through BeAR's current binding.
- The "args" column of bear_cloud_timing.py includes ~3.5 ms of pybind11 TypeError overhead (the measuring trick), so
  subtract that baseline.

### High resolution (clear sky, GPU, through the Python API)

| R | points (1-5 micron) | per call |
|---|---|---|
| 1e5 | 182,897 | 6.1 ms |
| 3e5 | 583,333 | 22.5 ms |
| 1e6 | 800,001 | 29.8 ms |

Converting the returned list to numpy adds roughly 25 ms at 800k points (estimate). The opacity tables are sampled at
0.01 cm^-1, so 1-5 micron has at most ~800k points. A cloud array at that size (99 x 800k values) would take seconds
per call. The BeAR paper's ~1 ms per model is for BeAR's own retrieval path, where everything (clouds, instrument
convolution, likelihood) stays on the GPU and only the likelihood returns to Python.

### Injection result (GPU run)

All 7 parameters recovered within 1.7 sigma (ctp +1.5, refP +1.7: the refP-ctp-abundance degeneracy); lnZ = -2143.0.
Results: tests/Analysis/BeARInjection_free_truth-bear_gpu/recovery_summary.txt.

## 4. Options considered and decisions

| Option | Decision |
|---|---|
| Upstream BeAR: accept the cloud array as `py::array_t` (and return numpy) | Worth requesting (with the two bugs above), but not in our hands. Alone it would remove only pybind11's part; BeAR's host copies remain (~1 s per call at R = 1e6 with clouds). |
| Grid bottom at the cloud top (no cloud array) | Not pursued: user prefers no workarounds. |
| One shared spectrum for all instruments | Rejected by the user: keep one spectrum per instrument (instruments can have their own atmosphere parameters and resolutions; the gain would be ~20 % after the extension). If profiling shows a repeated per-instrument cost (e.g., FastChem in equilibrium runs), cache that step instead. |
| Several sampler processes sharing one GPU | Works with MPS; implemented (section 6). |
| Own C++/CUDA extension ("Level 2") | Approved and implemented (section 5). |
| BeAR's own retrieval path (`bear.Retrieval(...).computeLikelihood`) | Planned as a new code mode (section 8). |

## 5. chatak's BeAR extension (implemented; occultations added in version 3, section 8f)

### Design

- Sources in bear_ext/ (bear_ext.cpp, cloud_kernels.cu, cloud_kernels_cpu.cpp, cloud_kernels.h, CMakeLists.txt,
  build.sh). The module is `chatak/_bear_ext*.so`.
- It compiles against an unmodified BeAR: BeAR's headers and the static libraries of BeAR's Python build
  (libbear_for_py.a, libbear_cuda_for_py.a or libbear_cpu_stubs_for_py.a, libfastchem_lib_for_py.a, libdisortpp.a,
  libadding_doubling(_cuda).a) and BeAR's pybind11. It is self-contained (it does not use the `bear` module at runtime).
- `ChatakTransmissionModel` subclasses BeAR's `TransmissionModel` (its members are protected) and repeats BeAR's
  `calcSpectrum`: `setAtmosphericStructure`, `opacity_calc.calculateGPU`, `calcTransitDepthGPU` (or the CPU path with
  `cloud_extinction` and `calcTransmissionSpectrum`). Only the cloud optical depths are set by chatak:
  `tau[l, w] = grey[l] + sum_s haze_coeff[l, s] * sigma_s[w]`, written by our CUDA kernel straight into BeAR's
  `cloud_optical_depths_dev` (layer-major, wavenumber order). Arrays go in and out as numpy blocks.
- Our own kernel (not BeAR's `GreyCloudModel`) so that both backends compute the same deck (opaque at levels with
  P > ctp, the pRT rule) and the haze (haze factor x Rayleigh scattering of the Rayleigh species). BeAR's transmission
  GPU path merges Rayleigh into the total extinction, so the haze could not be done by scaling BeAR's output.
- Python side (chatak/bear_model.py): clouds are computed as two small terms in `_cloud_terms` (grey per layer; haze
  coefficients per layer and Rayleigh species); the Python backend expands them into the array
  (`_cloud_optical_depths`), the extension takes them directly.
- `bear_settings['backend']`: 'auto' (default: the extension if built, and with CUDA if use_gpu; otherwise the
  Python module), 'extension', or 'python'. Occultations always use the Python module. chatak warns if BeAR's
  checkout has moved on since the extension was built (`bu.bear_checkout_commit` vs `_bear_ext.bear_commit`).
- Helpers: `bear_utils.import_bear_ext()`, `bear_utils.bear_checkout_commit()`, `bear_model.select_backend()`.

### Build

    BEAR_PATH=$HOME/BeAR bash bear_ext/build.sh

It reads BeAR's compilers and GPU architecture (SM) from BeAR's CMake cache; on macOS it uses the system and Homebrew
tools (conda's cctools break Python modules). It needs CMake >= 3.18. tests/cluster/setup_bear.sh now runs it after
building BeAR. Rebuild the extension after every rebuild of BeAR.

### Validation status

- Laptop (CPU): identical to BeAR's Python module (0 ppm) for clear, deck, haze, deck + haze, a deep deck, and
  FastChem with a deck, through chatak.load / chatak.model (tests/cluster/check_bear_ext.py --no-gpu), and directly
  against `bear.TransmissionModel` with constant and variable gravity.
- GPU (V100, tests/cluster/submit_bear_ext_check.lsf): passed. 0 ppm against BeAR's Python module on the GPU, and
  31-33x faster than the Python module with clouds.
- Extension version 2 (2026-12-10): the constructor takes a list of wavelength ranges (section 7). chatak treats a
  version-1 build as missing (falls back to the Python module, with a warning for backend='auto'), so rebuild the
  extension after updating chatak.
- tests/Retrieval_bear_injection.py has `--backend auto|extension|python`.

## 6. Several sampler processes on one GPU

- The GPU jobs asked for 4 cores but used one: `--gpu` sets nthreads = 1, and chatak refuses use_gpu with
  nthreads > 1 (chatak.py, fit `__init__`).
- `mode=exclusive_process` allows only one process (CUDA context) on the GPU. Spawned workers are still separate
  processes, so it does not help; spawn only avoids the fork-after-CUDA problem. Threads do not help either: BeAR's
  calls hold the GIL during the conversion. Ways out: MPS (`-gpu "num=1:mode=exclusive_process:mps=yes"`) or
  `mode=shared`.
- Test: tests/cluster/bear_gpu_sharing.py + submit_bear_gpu_sharing.lsf (BeAR's Python module, cloud array),
  N = 1, 2, 4, 8 spawned processes, each with its own GPU model. Results (V100):
  - `exclusive_process` without MPS: the second process fails ("CUDA-capable device(s) is/are busy or unavailable").
  - MPS: 6.1x the single-process throughput with 8 processes.
  - `mode=shared`: 5.8x with 8 processes.
  `--extension` runs the same test with chatak's extension (`SHARING_ARGS="--extension --calls 2000"`).
- Implemented: fit accepts nthreads > 1 with use_gpu. The workers start with 'spawn' (LikelihoodPool
  `start_method`). Before that, `bear_utils.gpu_sharing_problem()` reads the compute mode with nvidia-smi and
  refuses `Prohibited`, and `Exclusive_Process` unless MPS runs (`CUDA_MPS_PIPE_DIRECTORY` set or an
  `nvidia-cuda-mps` process). submit_bear_retrievals_gpu.lsf now asks for
  `-gpu "num=1:mode=exclusive_process:mps=yes"` and `-n 8`.
- Each worker holds its own opacity tables on the GPU: small at R = 2000, a limit at R ~ 1e6.

### Where the time goes in the GPU retrievals

- Free chemistry: 1.48 M likelihood calls in 1.56 h = 3.8 ms per call: 4 spectra x ~0.7 ms on the GPU, ~1 ms of
  chatak Python per call, and dynesty's own bookkeeping. Shared spectra (section 7) and several workers (above)
  address the first two.
- Equilibrium chemistry: ~0.67 s per call, almost all FastChem on the CPU (laptop: mean 262 ms over the prior, tail
  up to 1.8 s, slowest at logZ 2-3; the cluster cores are ~2.5x slower). chatak already computes the chemistry once
  for all instruments. bear-native would not help (BeAR calls the same FastChem on the CPU). Ways out: several
  workers (MPS), chatak's FastChem grid mode, or a smaller FastChem network.

### Bimodal posteriors (free retrieval)

- Cause: the grey deck snaps to the pressure levels (100 levels over 8 dex = 0.081 dex). Two modes: deck top at
  log P = -2.929 with refP -2.00 (truth), and -2.848 with refP -1.92 and abundances 0.06 dex lower; max lnL -2104.29
  against -2104.09.
- pRT does the same (opacity += 1e99 at the levels with P > ctp), and so does BeAR's own grey cloud (index-based,
  `cloudPosition`, on CPU and GPU). Not a chatak bug. To confirm: BeAR seems to make the layer containing the cloud
  top cloudy, while chatak and pRT leave it clear (matters for bear-native).

## 7. One spectrum shared by several instruments (implemented)

- Setting: `load(..., share_spectra=True)` (default). Instruments whose atmosphere is the same share one model
  spectrum, which is then cut, convolved and binned for each instrument. Older setup.txt files (without the key)
  restore with sharing off, so old runs reproduce exactly.
- Grouping (`load._spectrum_groups`): instruments are in one group when the spectrum settings (`_SPECTRUM_SETTINGS`:
  T-P profile, species, clouds, haze, opacity mode, ...), the resolution and the instrument-specific atmosphere
  priors are the same. Priors that do not change the spectrum (offset, sigma, GP, theta, stellar contamination) are
  ignored. pRT: the group is split further into sets with overlapping wavelength ranges (pRT computes one continuous
  range, so a gap costs time). BeAR: one group per key, whatever the ranges, because the extension computes only on
  the requested ranges (`SpectralGrid::sampleSpectralGrid`).
- `model._native_spectrum` computes the group's spectrum once per likelihood call; `model._instrument_spectrum`
  cuts the instrument's part (BeAR: plus the grid points closest to the edges), convolves it (padding 5/R inside the
  containing range), rebins it (pRT), converts it (transmission: (R/R*)^2 in ppm, then stellar contamination;
  occultation: Fp/Fs) and applies the band kernel. Stellar contamination stays per instrument.
- BeAR extension v2: `TransmissionEngine(use_gpu, resolution, wavelength_ranges, ...)`. chatak merges the ranges
  first (`bear_model.merge_wavelength_ranges`), because BeAR does not join ranges that start at the same
  wavelength (strict `<`) and then builds two interleaved point sets. Candidate for an upstream report.
- Validation (laptop, CPU, against the code before this change):
  - share_spectra=False: identical (0 ppm) for both codes, binned, unbinned and convolved.
  - pRT, shared: binned and unbinned identical; convolved spectra differ by up to 0.55 ppm at the edges;
    occultations by 4e-5 ppm. 251 -> 155 ms per likelihood (4 NIRCam modes).
  - BeAR, shared: identical when the ranges do not overlap. Where ranges are joined, the grid points move, and the
    spectra differ by up to ~430 ppm, within the opacity-sampling noise (next point).
  - BeAR timing (CPU): free 14 -> 9 ms, eq 17 -> 11 ms per likelihood.
  - Forward mode, contribution spectra (`plots.contribution_spectra`), spawn pickling and restoring: checked.
- Opacity sampling noise: at R = 2000, BeAR's binned NIRCam spectra differ from R = 20,000 by 40-80 ppm rms (up to
  300 ppm), well above the data errors. The shared spectrum is as accurate or slightly better (F322W2: 68 against
  75 ppm rms). For real data, use a higher model resolution. Cluster check:
  tests/cluster/check_shared_spectra.py + submit_shared_spectra_check.lsf (rebuilds the extension; times both
  settings on the GPU at R = 2000 and 20,000 and compares them with R = 100,000; summary in
  tests/Analysis/SharedSpectraCheck/summary.txt).
- Cluster results (2026-12-10, V100, one process, time per likelihood of the 4 instruments):

  | case, R | per instrument | shared | rms error vs R = 100,000 |
  |---|---|---|---|
  | free, 2000 | 3.84 ms | 1.19 ms (x3.2) | 40-81 ppm |
  | free, 20000 | 4.43 ms | 1.65 ms (x2.7) | 12-20 ppm |
  | eq, 2000 | 130 ms | 128 ms | 38-43 ppm |
  | eq, 20000 | 133 ms | 128 ms | 10-12 ppm |

  Only F322W2 and F150W2-F444 change: their grid start moves. Sharing is as accurate or slightly better there
  (F322W2 at R = 2000: 66 against 74 ppm). With eq, FastChem (~125 ms) dominates. On the GPU, R = 20000 costs only
  ~40% more than R = 2000 and cuts the sampling noise ~4x, close to the data errors (7-25 ppm after ERROR_SCALE).
- Caution: a checkpoint or synthetic data made before shared spectra existed (per-instrument grids) doesn't match the
  shared model. The eq GPU retrieval (job 30686109) resumed such a checkpoint and failed at its first new iteration:
  the live points' stored lnL were from the old model, so the slice sampler couldn't find any point above loglstar,
  even the starting one ("Slice sampler has failed to find a valid point"). Delete the output folder before
  rerunning; RESTART=1 alone keeps the old synthetic data.
- Without the extension (backend 'python'), sharing still works: BeAR's Python module gets one continuous range
  (shortest to longest wavelength, gap included), so it is slower (CPU, R = 2000: 20 ms shared, 29 ms per instrument;
  extension 9 and 14 ms). Its grid differs from the extension's where ranges are joined (F150W2: 64 ppm rms,
  sampling noise); per instrument the two backends are identical.
- NIRCam ranges, for reference: F150W2-F322 and F150W2-F444 are both short-wavelength data at ~0.99-2.02 um,
  F322W2 is 2.39-4.09 um, F444W 3.82-5.02 um. pRT makes two groups; BeAR one spectrum with a 2.02-2.39 um gap.

## 8. `code='bear-native'` (BeAR's own retrieval path; implemented; occultations in section 8f)

Implemented on 2026-12-10, in chatak/bear_native.py. It uses BeAR's `Retrieval` built without a config folder,
with chatak's front end, priors and sampler: chatak passes only physical values. Every BeAR prior is
uniform(-1e300, 1e300), since BeAR doesn't check the bounds. The two routes are chosen with
`bear_settings['likelihood']`:

- `'chatak'` (default, route M): `computeModel` returns the binned spectra, one BeAR spectrum binned per
  observation. chatak adds its own noise model: offsets, jitter, LM/NLM and GP.
- `'bear'` (route L): `computeLikelihood`. Offsets go through `shift_const`. sigma_w becomes BeAR's error exponent,
  log10(sigma^2), and is only allowed with one instrument. LM, NLM and GP raise errors.

**Structure:**
- `load.init_models` creates `NativeRetrieval(data, pressures)`, with no chatak models and no chemistry backend.
- `NativeRetrieval` turns the settings into BeAR's config and a list of terms. Each term maps chatak parameters to
  one BeAR parameter: value, pow10, log10, planet radius, log g from the mass, cloud top, stellar, shift, and so on.
- The opacity list comes from `bear_model.BeARSpectralModel`.
- The BeAR object is built lazily once per process (pid), and isn't pickled, so spawned workers rebuild it.
- `model.generate_forward_models` calls `_bear_native_spectra`. `fit.loglike` calls `native_loglike` in route L.
- `get_atmosphere` and `current_atmosphere` read BeAR's own atmosphere.
- Outputs (`cube_parameters.dat`, FastChem parameter file) go to `pout/bear_native/`.

**Translations:**
- Chemistry:
  - free chemistry maps to isoprofiles plus BeAR's H2He background. Any other H2/He ratio raises an error.
  - FastChem: `fc_metallicity = 10**logZ`, and C/O becomes an "O/C" ratio of 1/CtoO, since BeAR's C/O moves C.
    `XtoY` becomes "X/Y"; when Y is H, it's divided by the solar X/H of the abundance file. Ratios are applied in
    `chem.order_element_ratios` order.
- T–P profiles: isothermal maps to `const`; tcs to `cubicbspline` (points reversed, at least 5 points); tls to
  `poly` (degree n-1, points reversed).
- Grey deck: BeAR's grey cloud makes the layer containing its cloud top cloudy. Setting
  `ctp_bear = P[k] * (1 + 1e-4)` reproduces chatak's level rule (opaque at P > ctp) to about 0.1 ppm, where k is
  the first chatak level with P > ctp. The optical depth is 1e10 and the bottom is far below the grid.
- Stellar contamination uses BeAR's `grid` module. logg and [M/H] come from `bear_settings`, or default to the
  grid's first values. Validity checks use chatak's `tlse.StellarContamination.check`.
- refP must be fixed (BeAR's reference pressure is in the config), and rprs is fitted.

**Unsupported (errors at load time):**
- occultations; response functions, photometric data and stellar weighting; `convolve`;
- haze; cloud species;
- more than one atmosphere or spectrum group;
- clr/dirichlet composition priors; `filling_line`;
- FastChem modes other than `'direct'`, condensation, logPquench, hybrid free species;
- T–P profiles other than isothermal, tcs and tls;
- per-instrument stellar contamination priors;
- contribution spectra (in plots).

**Validation (laptop, CPU):**

| Check | Result |
|---|---|
| Native vs `code='bear'`, R = 20000 | free 0.9–1.5 ppm rms, eq 0.67, tls 0.8–1.2, tcs 0.8–1.35 |
| Stellar contamination epsilon | identical to 3e-7 |
| lnL, route L vs route M | equal to about 1e-11 (≤ 6e-9 on large values) |
| Spawned workers, pin rerun, two instruments, forward mode | OK |
| `bear` and `petit` regression | 0.0 ppm |
| Time per likelihood (CPU, 2 instruments) | about the same for all routes (~85–130 ms) |

The remaining differences between native and bear come from the grids. BeAR's own grid includes the data bin edges,
so the two codes sample the opacities at different wavenumbers. For R ≈ 250 bins, the opacity-sampling noise is
about 75 ppm per sampling at R = 2000 and about 24 ppm at R = 20000. Two unaligned grids differ by √2 times that.

**Sampling noise and the injection tests.** The scaled M1 errors (ERROR_SCALE = 0.5) are about 7–25 ppm, so at
R = 2000 the sampling noise is several times the data error. The injection tests inject and retrieve on the same
grid (same code and resolution), which hides this. A local test of check_bear_native.py illustrates it: with data
injected at R = 4000, the R = 2000 models give chi2/N ≈ 30–75 at the truth. For real data, use R ≳ 20000, or check
the retrieval against a higher-resolution model.

**Cluster files** (not run yet):
- `tests/cluster/check_bear_native.py` + `submit_bear_native_check.lsf`: native GPU vs CPU, native vs bear (GPU
  extension), routes L vs M, and timings, for free and eq at R = 2000 and 20000, against an R = 100000 reference.
- `submit_bear_native_retrievals_gpu.lsf`: injection retrievals (truth bear-native), free and eq, routes M and L,
  using MPS with `-n 8`.

**GPU check results** (job 30686801, V100; data injected with code='bear' at R = 100000):

| | free, R=2000 | free, R=20000 | eq, R=2000 | eq, R=20000 |
|---|---|---|---|---|
| Spectra, GPU - CPU, at the truth | 0.003 ppm rms | 0.009 | 0.002 | 0.006 |
| Spectra, native - bear | 54-112 ppm rms | 0.9-1.5 (F3/F4), 20 (F150W2) | 54-68 | 0.7 (F3/F4), 18 (F150W2) |
| lnL, route L - route M | 7e-12 | 4e-12 | 7e-12 | 7e-12 |
| lnL, GPU - CPU (20 points) | max 82 | max 79 | max 120 | max 127 |
| ms per likelihood: bear / native M / native L | 1.19 / 0.60 / 0.33 | 1.64 / 0.83 / 0.56 | 129 / 127 / 127 | 129 / 127 / 127 |
| ms, native M on the CPU | 106 | 1002 | 238 | 1171 |
| chi2/N at the truth (native M) | 50 | 4.8 | 23.6 | 2.7 |

- Native and bear are equally accurate against R = 100000; they differ by the sampling noise of their different
  grids (largest in the F150W2 range).
- On the GPU, bear-native is about 2x (route M) to 3.6x (route L) faster than code='bear' with shared spectra.
- eq: FastChem dominates (~125 ms, in BeAR's own FastChem with the full 539-species network as well).
- Even R = 20000 leaves chi2/N = 2.7-4.8 against R = 100000 data with the scaled errors.
- **GPU vs CPU between temperature nodes:** the spectra agree at the truth (900 K, a node of the opacity grid), but
  the lnL differ by up to ~100 at perturbed values. Likely cause, from BeAR's source: the CPU interpolates each
  bracketing temperature in pressure with that temperature's own nodes (calcAbsorptionCrossSections), whereas the GPU
  applies one pressure factor computed from the lower temperature's nodes to both (prepareCrossSectionMetadata). The
  two agree only if every temperature of a species has the same pressure nodes. The local DACE CO (Li2015) tables
  don't (20-30 of 34 pressures per temperature, 263 holes); H2O, CO2 and CH4 do. This affects code='bear' on the GPU
  as well (same BeAR opacity code). Check job: tests/cluster/check_gpu_opacity_interpolation.py +
  submit_gpu_opacity_interpolation_check.lsf.
- **Confirmed** (job 2026-12-10): GPU - CPU is <= 0.02 ppm at the nodes (900, 1000 K) and without CO at all
  temperatures; with CO between nodes it grows towards the upper node: F444W rms 0.9 / 2.2 / 3.8 ppm (max 2.9 / 6.9
  / 12.6) at 925 / 950 / 975 K, 0.13 ppm rms at 1050 K. Irregular folders on the cluster: 12C-16O_Li2015,
  14N2-16O_HITEMP2019, 16O2_HITRAN2020, 1H2-32S_AYT2. Not a chatak bug; fixes: complete-grid line lists, a load-time
  check, or a filled copy of the folder; report upstream.
- Implemented (2026-12-10, user's choice: a warning, not an error): bear_model.read_filelist returns 'regular' (same
  pressure nodes at all temperatures); with use_gpu, BeARSpectralModel._check_opacity_data warns once per irregular
  folder (code='bear' and 'bear-native').
- **CO since 2026-12-27:** the cluster also has 12C-16O_4thplus (ExoMol LXX, Tao et al. 2026: infrared X-X and UV A-X
  lines, ExoMol's recommended CO list) and 12C-16O_HITEMP2019. tests/cluster/bear_env.sh now chooses 4thplus for all
  BeAR jobs, to avoid the irregular Li2015 grid (no warning about CO in the job output = regular grid). All results in
  this note up to 2026-12-14 used Li2015: do not resume those runs or reuse their synthetic data with the new CO.

**Injection retrievals, free case** (GPU, truth bear-native, R = 2000): all parameters within 1.2 sigma for both
routes; lnZ -2146.66 (route M) and -2146.64 (route L). Run time with 8 processes on one V100 (MPS): 314 s (route M) and
285 s (route L) for ~1.5M likelihood calls; the free code='bear' GPU run before the v2 extension and shared spectra
took 1.56 h for 1.48M calls. Route L shows the known second mode of the discrete deck
(log ctp ~ -2.9, here with rprs shifted instead of refP, since refP is fixed).

**Injection retrievals, eq case** (GPU, R = 2000, logZ = 2, C/O = 0.45, 900 K; finished 2026-12-10):

| run | logZ | C/O | T (K) | refP or rprs | lnZ | max lnL | calls |
|---|---|---|---|---|---|---|---|
| bear (truth bear, rerun with shared spectra) | 2.009 +- 0.013 (0.68 sigma) | 0.457 +- 0.009 (0.71) | 904.5 +- 4.4 (1.01) | log refP -1.999 +- 0.010 (0.10) | -2128.62 | -2105.61 | 659k |
| bear-native, route M | 1.998 +- 0.010 (-0.21) | 0.448 +- 0.008 (-0.23) | 900.9 +- 3.7 (0.24) | rprs 0.099995 +- 6e-6 (-0.85) | -2131.00 | -2105.61 | 700k |
| bear-native, route L | 1.998 +- 0.011 (-0.21) | 0.448 +- 0.008 (-0.21) | 900.9 +- 3.6 (0.24) | rprs 0.099995 +- 6e-6 (-0.83) | -2130.76 | -2105.60 | 689k |

All within ~1 sigma, single-mode posteriors (no cloud deck in this case). The injected model has lnL = -2106.92 on these
data (chi^2 = 517.5 over 553 bins), so the best fits improve on it by 1.3, as expected for 4 parameters: no model
mismatch. Routes M and L agree (lnZ within 1.1 lnZerr ~ 0.21; posteriors identical). The bear and bear-native lnZ are
not comparable (different parameters and priors: refP fitted vs rprs fitted, response functions vs none). Run times
not recorded here (logs not copied); with FastChem at ~127 ms per call and 8 processes, ~3 h expected.

**Feature inventory against BeAR's modules** (updated):

| chatak feature | bear-native |
|---|---|
| Free chemistry (line-log, H2/He filling) | yes (BeAR's H2He ratio only) |
| FastChem logZ, C/O, element ratios | yes (`direct` mode, no condensation) |
| logPquench | no |
| T–P isothermal, tcs, tls | yes (tcs at least 5 points) |
| T–P Guillot, Madhusudhan-Seager | not yet (BeAR has them; check conventions) |
| T–P isosurf, powerlaw, tgrad | no |
| Grey deck (ctp) | yes (level mapping above) |
| Haze (hazefac × Rayleigh) | no |
| Stellar contamination | yes: one set for all instruments |
| Mass fit, Rp, Rs | yes |
| Free refP | no |
| Instrument offsets | yes |
| Per-instrument jitter, LM/NLM, GP | route M only |
| Occultations, response functions, convolution | not yet |
| Ground-based high resolution | planned (section 9) |

Later: extensions (response functions, convolution, Guillot/Madhusudhan profiles, occultations, contribution
spectra); optionally sending BeAR's stdout to a log file, since it prints every data point at set-up.

## 8b. Stellar spectrum grid: resolution and speed (implemented 2026-12-10)

- PHOENIX HiRes (Husser et al. 2013): resolving power R = 5000-30000 at 0.05-0.3 micron (0.1 Angstrom steps),
  500,000 at 0.3-2.5 micron, 100,000 at 2.5-5.5 micron. The wavelength points are about twice as dense (R ~ 0.5-1
  million below 2.5 micron, ~200,000 beyond).
- `bear_utils.build_phoenix_grid`: default now R = 100,000 over 0.3-30 micron (was R = 10,000 over 0.1-30;
  1.8 MB per spectrum). `resolution=None` keeps PHOENIX's own points (1.7 million, 6.9 MB per spectrum over 0.3-30
  micron; for high resolution). A warning names the ranges where the requested R exceeds PHOENIX's resolving power
  (`phoenix_resolving_power`). Checked with downloaded spectra: the band-averaged flux is conserved to <= 2.4e-6, and
  the native grid reproduces PHOENIX exactly (float32).
- Speed: stellar contamination needs the stellar flux, averaged over the model bins, at new Tspot/Tfac in every
  likelihood call. Before, each call interpolated the full stellar spectrum in Teff and averaged it (0.3 / 2.6 /
  10 ms per temperature for grids at R = 1e4 / 1e5 / native). Now `StellarSpectra.binned` averages each grid
  spectrum once per set of bins (cached) and interpolates the averaged spectra: ~12 us per call at any grid
  resolution, equal to the old result to 5e-11 (both operations are linear). `StellarGrid` keeps at most 4 full
  spectra in memory (`max_loaded`), and bracketing uses bisect on pre-sorted axes.
- Regression: the stellar contamination comparison (bear vs bear-native) and an occultation forward model give the
  same results as before.
- BeAR itself (bear-native, BeAR's grid module) samples each grid spectrum at the model points once, so its cost does
  not depend on the grid's resolution either; but it samples instead of averaging (fine when the model is at least as
  fine as the stellar grid, as in high resolution).

## 8c. Finite gray cloud deck (implemented 2026-12-10, all codes)

- Priors: `ctp` (top, bar) with `tauc` (total vertical optical depth of the cloud, linear), and optionally the bottom as
  `cbp` (pressure, bar) or `cth` (thickness in scale heights, P_bottom = ctp e^cth). Without either, the cloud is one
  scale height thick (cth = 1, P_bottom = e ctp; BeAR's own `fb` option, P_bottom from the scale height at the top, is
  not used). `ctp` alone is still the opaque deck, unchanged (regression: 0 ppm difference for bear, petit, bear eq,
  shared or not). Errors at load time: tauc without ctp, cbp or cth without tauc, cbp together with cth. Invalid values
  (cbp <= ctp, cth <= 0, tauc < 0) make the model invalid.
- The cloud follows BeAR's grey cloud model (GreyCloudModel::opticalProperties, cloudPosition) in all three codes
  (chatak/clouds.py): whole layers, from the layer containing P_top down to the layer containing P_bottom (excluded),
  at least two layers, tau_c shared equally among them. Checked against a line-by-line port of cloudPosition: 0
  mismatches in 50,000 random clouds. The spectrum changes in steps as ctp, cbp, or cth cross a level.
- code='bear': layer optical depths into the extension's grey term (no rebuild). code='bear-native': BeAR's grey cloud
  with cloud_optical_depth = tauc, cloud_top_pressure, cloud_bottom_fraction = P_bottom / P_top. code='petit':
  `additional_absorption_opacities_function` (clouds.GrayCloudOpacity, picklable), with level opacities scaled so
  that pRT's trapezoid vertical optical depth is tauc (the edges spread over half a layer; uses the reference gravity).
- Checks (CPU, R = 20000, free chemistry, 4 NIRCam instruments):
  - tauc = 1e10 over the layers of the opaque deck reproduces the opaque deck exactly (0 ppm) in all three codes, at
    ctp = 3e-4 to 0.3 bar;
  - bear-native vs bear, rms per instrument F322W2 / F444W / F150W2 (x2): 0.4-1.0 / 0.9-1.5 / 9-23 ppm for finite
    decks (tauc 0.1-10; default, cth = 2.5, cbp), the same as for the opaque deck (0.5-0.9 / 0.9-1.5 / 9-20) and clear
    sky (1.2 / 1.7 / 36): opacity sampling, not the cloud;
  - petit (c-k) vs bear: 9-20 / 18-30 / 6-15 ppm, the same as for the opaque deck (11-20 / 21-31 / 8-12);
  - default bottom = cth 1 = cbp e ctp exactly; invalid values give the reasons above in all codes; a cloud top above
    the grid is kept inside it (finite spectra).
- BeAR bug (6th): GreyCloudModel::cloudPosition sets top_index = n - 1 for a cloud top above the grid, and the loop
  then writes the optical depth of layer n - 1, past the end of the arrays. chatak passes clamped pressures, so it is
  never reached. (This also confirms the open point of section 6: BeAR makes the layer containing the cloud top cloudy.)
- Plots: the atmosphere plots shade the cloud between top and bottom.

## 8d. High-resolution injection test (written 2026-12-10; all runs done)

- tests/Retrieval_bear_injection.py: `--truth-resolution` (synthetic data, default R = 100,000) and `--resolution`
  (retrieval, default now R = 20,000, was 2000). Both are in the output folder's name
  (BeARInjection_<case>_truth-<code>_R<truth>-<retrieval>[_native][_gpu]; 'ck' for --truth-code petit), so earlier
  folders are not resumed. The earlier LSF scripts now pass `--resolution 2000 --truth-resolution 2000`.
- Job: tests/cluster/submit_bear_highres_injection_gpu.lsf (6 configurations: free/eq with code='bear' at R = 20,000
  and 50,000, and free/eq with code='bear-native' at 20,000; all with R = 100,000 data).
- Expected from forward models at the injected values (code='bear', CPU): the binned model at lower R differs from the
  R = 100,000 model by opacity-sampling noise (mean ~0), against uncertainties of 5.5 / 7.0 / 16 / 12.5 ppm (median;
  F322W2, F444W, F150W2 x2):

  | R | rms difference (ppm), free | delta chi^2, free / eq (553 bins) |
  |---|---|---|
  | 50,000 | 7 / 7 / 5 / 5 | 307 / 166 |
  | 20,000 | 18 / 20 / 12 / 12 | 2079 / 936 |
  | 2,000 | 66 / 81 / 39 / 39 | 28030 / 10661 |

  So at R = 20,000 the retrieval must absorb delta chi^2 ~ 1000-2000 (biases and too-narrow posteriors likely; the
  R = 100,000 data are themselves ~4 ppm from the converged spectrum, which does not matter here).
  Correction (checked against R = 200,000): R = 100,000 is 1.9 / 3.9 / 1.0 ppm rms from it (delta chi^2 38 over 553
  bins, free), R = 50,000 is 6.5 / 7.6 / 5.4 ppm (287): the noise falls faster than R^-1/2 above 50,000.

**Results, free case** (same noise realization as the R = 2000 runs; (median - injected) / sigma):

| run | H2O | CO2 | CH4 | CO | T | ctp | refP / rprs | best-fit chi^2 |
|---|---|---|---|---|---|---|---|---|
| bear, 100k -> 20k | +8.9 | +10.3 | +11.7 | +13.3 | -11.3 (833 K) | -1.4 | +2.8 | 2414 |
| bear-native, 100k -> 20k | +8.5 | +10.6 | +11.0 | +12.9 | -12.9 (826 K) | +0.9 | +10.7 | 2389 |
| bear, 100k -> 50k | +2.4 | +2.5 | +2.2 | +2.8 | -3.2 (883 K) | -0.4 | -1.1 | 776 |
| bear, 200k -> 100k | -0.5 | -0.3 | -1.1 | +0.9 | -1.2 (893 K) | +1.35 | +1.75 | 555.5 |
| bear-native, 2k -> 2k (section 8) | +0.5 | +0.3 | -0.5 | +0.3 | -0.2 | +1.1 | +0.1 | 515 |

(The injected model has chi^2 = 517.5 on these data. 200k -> 100k: its own data, same noise; best fit 555.5 ~ the truth on the R = 100k grid (517.5 + ~38), i.e. the retrieval found nothing to exploit; four modes from the deck's level snapping (log ctp -3.06 / -2.98 / -2.89 / -2.81 with refP -2.08 / -2.00 / -1.92 / -1.84), the truth in the second strongest; 1.48M calls in 0.86 h with 4 processes on a V100-SXM2-32GB, i.e. ~8 ms per call per process.) At R = 20,000 the abundances are 0.3-1.1 dex too high and T
70 K too low, in both codes (they sample the same opacities on nearly the same grid, so their sampling noise is
nearly the same). At R = 50,000 the posterior has three modes from the deck's level snapping (log ctp ~ -2.98,
-3.06, -3.14, with refP), all with T ~ 883 K.

Diagnostic (forward models, chi^2 against the R = 100,000 data; truth / R = 20k medians / R = 50k medians):

| model grid R | truth | med 20k | med 50k |
|---|---|---|---|
| 19,000 | 3264 | 3064 | 3067 |
| 20,000 | 2644 | 2417 | 2616 |
| 21,000 | 2523 | 2632 | 2452 |
| 50,000 | 791 | 1002 | 799 |
| 100,000 | 517 | 806 | 561 |

The R = 20k medians beat the truth on the 20,000 and 19,000 grids but not on 21,000, and are worse by delta chi^2 289 on
the converged spectrum: the retrieval fits the sampling noise of its particular grid (deterministic, so it behaves like
a systematic error, not like white noise). Conclusion: with these uncertainties (M1 x 0.5: 5.5-7 ppm), BeAR's opacity
sampling needs R ~ 100,000. Next: configurations 7 and 8 (R 200,000 -> 100,000). Alternatives for lower R: a
per-instrument jitter (sigma_w free) to absorb the sampling noise (inflates the posteriors), or larger uncertainties
(real M1 errors: chi^2 excess / 4).

**Results, eq case** ((median - injected) / sigma; excess chi^2 = best fit - injected model on the same data; the
predicted delta chi^2 from check_sampling, section 8e):

| run | logZ | C/O | T | refP / rprs | excess chi^2 | predicted delta chi^2 |
|---|---|---|---|---|---|---|
| bear, 100k -> 20k | +4.37 | +4.50 | +3.66 | refP +4.71 | 1043 | 936 |
| bear-native, 100k -> 20k | +4.73 | +4.98 | +3.86 | rprs +5.16 | 926 | 919 |
| bear, 100k -> 50k | -0.28 | -0.51 | -0.10 | refP -0.69 | 131 | 166 |
| bear, 200k -> 100k | +0.56 | +0.64 | +0.97 | refP -0.10 | 10 | - |

(Free case, the same quantity: 1896 / 1872 / 258 / 38.) check_sampling predicts the delta chi^2 well; its linear bias
estimate is right at 50k and underestimates the bias by 1.4-1.8x at 20k (nonlinear). Consequence: R = 100,000 is now
the default for code='bear' and 'bear-native' (section 8g).

## 8e. Opacity-sampling check (implemented 2026-12-11)

- chatak/sampling.py, `model.check_sampling(parameter_values, resolutions=None, reference_resolution=None, ...)`
  (code='bear' and 'bear-native'): the binned model (spectrum + offsets + LM/NLM) at R against a reference (default:
  the table limit, R = 1e6 / lambda_min[micron], where BeAR takes every point of its 0.01 cm^-1 tables), at one or
  several parameter sets. Reports per instrument: model points per bin, mean/rms/max difference (ppm), rms / sigma,
  delta chi^2; the bound sqrt(delta chi^2) on any bias; and the linear bias estimate (J^T W J)^-1 J^T W e with J by
  central differences at R, in units of the Fisher sigma. The cloud deck pressures (ctp, cbp, cth) are differentiated
  over one pressure-level spacing (+- half a level); with them the abundances' Fisher sigma match the posteriors (within
  10 % at R = 50k and 100k). Warns above 0.5 sigma. Report in <pout>/sampling_check.txt. Copies of the data object with
  another resolution (`model_at_resolution`, own pout under <pout>/sampling_check/).
- Validation (free case, predicted vs actual (median - injected)/sigma): 50k vs 100k data: H2O/CO2/CH4/CO/T
  +2.3/+2.5/+2.4/+1.3/-1.9 vs +2.4/+2.5/+2.2/+2.8/-3.2; 100k vs 200k: <= 0.4 (actual <= 1.75, noise); 20k vs 100k:
  +5 to +9 / -8 vs +9 to +13 / -11 (nonlinear regime, underestimated ~1.5x).
- Cost on the laptop (M4 Pro, CPU): 20 s and 5.2 GB peak for R = 20k, 50k, 100k against the table limit (R = 1.01e6),
  four NIRCam instruments, four species. R = 100k against the table: delta chi^2 37.6 (= against R = 200k).
- Predictions for the eq runs still running (reference R = 100k, as their data): bear R = 20k: logZ +2.65, C/O +2.77,
  T +1.74, refP +3.82 sigma (delta chi^2 936); bear R = 50k: -0.70, -1.00, -0.88, -0.47 (166); bear-native R = 20k:
  +3.10, +3.38, +2.04, rprs +4.26 (919).

## 8f. Occultations: bear-native and the extension (implemented 2026-12-11)

bear-native (chatak/bear_native.py):
- BeAR's `OccultationModel` inside its retrieval (`forward_model_type = 'secondary_eclipse'`, `bear.OccultationConfig`,
  radiative transfer `scm`). All instruments must be transmission or all occultation (one BeAR model).
- Parameters: log_g, radius_ratio, the stellar model `grid` (star_t_eff, star_log_g, star_metallicity, as constant
  terms) from bear_settings['stellar_grid'] (Teff, log g, [M/H] are checked against the grid: BeAR clamps silently);
  refP must be fixed or absent; no stellar contamination.
- Temperature profiles: isothermal, guillot (BeAR's isotropic Guillot with f = 0.25 and temp_irr = sqrt(2) Teq, which is
  chatak's global average), madhu (BeAR's madhusudhan_seager with beta = 0.5 only: b1 and b2 must be fixed at 0.5;
  temp_t0 is chatak's temperature at the top, so log10Pset works), tcs and tls as before. Checked against chatak's
  profiles: max |dT| <= 7e-13 K.
- BeAR returns no temperatures or mixing ratios for occultations (`atmosphere()` handles it).
- Flux ratio convention: BeAR bins both fluxes and then divides; chatak (code='bear') divides at each model point and
  then bins. Measured difference < 0.2 ppm at R = 400k; no change.
- bear-native vs code='bear' (CPU, R1e5 stellar grid, Teff 3050 K, binned, rms ppm per instrument F322W2 / F444W /
  F150W2-F322 / F150W2-F444): Guillot clear 100k 0.20 / 0.23 / 0.48 / 0.48 (20k: 9-12, sampling); madhu 0.41 / 0.37 /
  0.35 / 0.34; opaque deck 0.18 / 0.21 / 0.09; finite deck 0.18 / 0.20 / 0.05; eq clear 0.19 / 0.22 / 0.40; guillot at
  400k 0.06 / 0.16 / 0.01. FastChem grid mode is not possible in bear-native (BeAR runs FastChem, direct mode).

Extension (bear_ext/bear_ext.cpp, version 3; `EXT_VERSION = 3` in bear_model.py):
- `ChatakEmissionModel` (subclass of BeAR's EmissionModel, standalone constructor, `scm`): atmosphere, opacities, and
  radiative transfer are BeAR's; the gray deck is written per layer into BeAR's cloud buffer (GPU: our
  cloudOpticalDepthGPU kernel into `cloud_optical_depths_dev`, the layout the SCM kernel reads; CPU:
  `cloud_optical_depths[w][l]`). Output: planet surface flux in W m^-2 micron^-1 (changeSpectrumUnits), constant
  gravity, radius = distance = 1, as bear.EmissionModel.calcSpectrum. `EmissionEngine` (pybind) shares the grid code
  with `TransmissionEngine` (class GridEngine).
- Linking: the emission model pulls in BeAR's GPU radiative transfer, which calls cuBLAS, so CUDA builds now link
  CUDA::cublas (first cluster build failed at import: undefined symbol cublasSetStream_v2). Rebuild on the cluster with
  tests/cluster/rebuild_bear_ext.sh (interactive; lists missing CUDA symbols if the import fails); built 2026-12-11.
- bear_model.py: occultations use the extension when it is available ('auto'); 'python' stays as fallback. With gaps in
  the grid (instruments sharing one model), the stellar flux is binned per contiguous part.
- Checks (laptop, CPU): extension vs Python module 0 ppm (exact) for clear, opaque deck, finite deck, FastChem
  (tests/cluster/check_bear_ext.py; transmission cases unchanged, also exact). In chatak's injection setup the
  shared model has a gap at 2.02-2.39 micron: F322W2 and F444W are identical to the Python module; the F150W2 part
  differs by sampling noise (0.09 ppm rms at 100k), since BeAR's gapped grid puts the short segment's points elsewhere.
  Time per spectrum at R = 100k: extension 0.4 s, Python module 1.2 s with a cloud deck (CPU).

Injection cases (tests/Retrieval_bear_injection.py):
- `free-occ`: free chemistry as `free`, no clouds, Guillot (Teq = 1400 K, kappaIR = 0.01, gamma = 0.4 fitted; Tint =
  200 K fixed), rprs and refP fixed, star Teff = 4500 K (a grid node; `--star-teff`). Depths 76-500 ppm (F150W2) and
  0.8-2.4 x 10^3 ppm (F322W2, F444W) at Teff 3000 K locally.
- `eq-occ`: FastChem at logZ = 2, C/O = 0.45 in grid mode, with fixed grid axes (logZ -1..3 in 21, C/O 0.1..1.5 in 29;
  EQ_OCC_GRID) so the injected values are nodes; the retrieval copies the synthetic-data step's grid
  (`share_fastchem_grid`). code='bear' only. Checked: at the injected values the retrieval model equals the synthetic
  data (0 ppm).
- Sampling-check predictions (laptop, Teff 3000 K): free-occ R = 100k vs 200k: delta chi^2 2.5 over 553 bins, all
  biases <= 0.05 sigma; R = 20k vs 100k: delta chi^2 467, biases up to 3.1 sigma (H2O -3.1, kappaIR -2.5, CH4 -1.8).
  eq-occ R = 100k vs 200k: delta chi^2 0.9, biases <= 0.08 sigma. (check_sampling's resolution copies now reuse the
  FastChem grid of the model, instead of computing it again in their own folders.)
- FastChem grid cost: about 4.4 s per (logZ, C/O) node on the laptop (50 T x 100 P), so the eq-occ grid (609 nodes)
  takes about 45 min on one core, 10-20 min with -n 4.
- Jobs: tests/cluster/submit_bear_occ_check.lsf (builds the v3 extension; extension vs Python module CPU/GPU at R = 2000
  and 100k; bear-native free-occ GPU vs CPU and vs code='bear' at 20k and 100k against a 200k reference), then
  tests/cluster/submit_bear_occ_injection_gpu.lsf (1 free-occ bear, 2 eq-occ bear, 3 free-occ bear-native; all
  200k -> 100k).

### Cluster results (2026-12-12)

- Extension check (submit_bear_occ_check.lsf, V100, BeAR 2ca46442): ALL OK at R = 2000 and 100k; extension vs Python
  module exactly 0 ppm for all occultation cases on CPU and GPU (transmission: 0, GPU haze 0.002 ppm). GPU time per
  spectrum at R = 100k: occultation clear 4.0 ms (Python module 12.3 ms), with a deck 4.4 ms (Python module 1515 ms,
  x343); transmission 3.3-3.7 ms.
- bear-native check (free-occ): native vs code='bear' (both GPU) 0.015 / 0.052 / 0.005 ppm rms at 100k (F322W2 /
  F444W / F150W2); routes L and M agree to 7e-12 in lnL. Native GPU vs CPU: 0.7 ppm rms (1.9 max) in F444W, ~0.01 ppm
  elsewhere; lnL GPU - CPU up to 568 at the perturbed points (transmission check: up to 80-127). This is bug #5 (GPU
  opacity pressure interpolation, CO Li2015 has irregular pressure nodes), not the occultation code: the Guillot
  profile spans more temperatures than the isothermal transmission case. GPU-only retrievals with GPU data are
  self-consistent; for real data, use a CO line list with a full P-T grid or wait for the BeAR fix.
  Time per likelihood (GPU): bear 5.2 ms, native M 1.8 ms, native L 1.4 ms at 100k; native CPU 5.3 s.
- Injection retrievals (200k -> 100k, (median - injected)/sigma):
  free-occ bear: H2O -0.85, CO2 -1.70, CH4 -0.93, CO -0.72, Teq -0.72, kappaIR -0.80, gamma +0.26 (0.90 h);
  free-occ native: -0.83, -1.71, -0.91, -0.69, -0.71, -0.79, +0.24 (0.45 h; same noise, so the same offsets: the two
  codes agree to 0.04 sigma);
  eq-occ bear: logZ -0.12, C/O -0.78, Teq +1.15, kappaIR -0.20, gamma -0.82 (0.66 h).
  The offsets are noise: the best fit beats the injected model by 2 dlnL = 5.5 (free, 7 parameters) and 3.1 (eq, 5
  parameters), as expected from chi^2 with 7 and 5 degrees of freedom (chi^2 of the noise at the truth: 517.5 / 553).
- The eq-occ FastChem grid (609 nodes) took about 1.7 h with 4 processes on the cluster (job 2.5 h in total), much
  longer than the laptop estimate (10-20 min); it is cached for reruns.

## 8g. Production defaults, response functions and convolution in bear-native (implemented 2026-12-14)

- Default `resolution` (load): 100,000 for code='bear' and 'bear-native' (constant BEAR_DEFAULT_RESOLUTION), 'c-k' for
  petit (the argument's default is now None). A warning for any R < 50,000 (BEAR_WARN_RESOLUTION) points to
  `model(data).check_sampling(parameter_values)`.
- bear-native, response functions (BeAR's filter_response, photon or energy detectors): BeAR normalises the filter
  over the whole filter file, not over each bin, and does not divide by the bin width; for transmission its binned
  value is (integral of R w over the bin / N) x the weighted mean (factor 0.0006-0.017 for NIRCam). chatak divides by
  BeAR's binned value of a constant spectrum (a flat_line Retrieval with the same observations, computed once at
  setup; its grid is checked to be identical), which gives the response-weighted mean of the bin. Occultations need
  nothing (planet and star are filtered alike, N cancels). Route L (BeAR's likelihood) with transmission and a
  response function raises an error (BeAR's likelihood would use the unnormalised values). Photometric data and
  stellar_weighting: NotImplementedError in bear-native.
- bear-native, convolution: the user gives `resolving_power` as before; chatak sets BeAR's instrument_profile_fwhm =
  lambda / R at each bin centre (BeAR interpolates it linearly between bin centres; lambda / R is linear in lambda, so
  this is exact for a constant R). BeAR leaves the outer half bins unconvolved (FWHM zero outside the outermost
  centres), so chatak adds one padding bin at each end (data 0, error 1, likelihood_weight 0, which removes it exactly
  from BeAR's likelihood) and drops it from the binned spectra. The high-resolution spectrum of bear-native is not
  convolved (BeAR convolves only for the binning).
- Per-point resolving power: `resolving_power = {ins: array with one value per data point}` in bear-native; petit and
  bear raise NotImplementedError (one value per instrument).
- Tests (CPU, free and free-occ cases, R = 100k, scratch scripts):
  - Response functions, native vs code='bear': the effect of the response function (0.07-0.16 ppm rms in transmission,
    0.4 in occultation) agrees to 0.002 ppm rms (transmission) and 0.012 (occultation); routes L and M agree to 1e-9
    (occultation with response).
  - Convolution at R_inst = 1000: native's convolution equals an exact Gaussian convolution of its own spectrum (FWHM =
    lambda / R, normalised) binned over the bins to 0.014-0.04 ppm rms. Native vs code='bear': 0.16-0.3 ppm rms in
    F322W2/F444W; 1.4 ppm rms (6 max) in F150W2. The F150W2 part is opacity sampling, not the convolution: BeAR's grid
    of the 1.0-2.0 micron part starts at the first observation edge, which the 5-sigma margin of the convolution moves;
    the shifted grid shares 173 of 74,700 points with the unconvolved one, and the binned raw spectra of the two grids
    differ by 1.5 ppm rms without any convolution (chi^2 of the difference 1.05 over 160 bins, sigma ~16 ppm). The
    2.4-5 micron grid is unchanged (identical spectra).
  - Per-point R: a constant array gives exactly the scalar result; a stepped R (400 / 3000 / 400 in thirds) gives
    exactly the constant-R models in the plateaus (F150W2 middle: 3.5 ppm, again the grid shift).
  - Routes L and M with convolution only: 5e-7 in lnL (transmission). The flat-line division is applied only to
    instruments with a response function (BeAR's convolution of a constant is 1 - 1e-6, which the zero test data
    amplified to 464 in lnL when it was divided out in route M only).
  - Response + convolution together: the response effect agrees with code='bear' to 0.03 ppm rms.
- Fix in chatak (all codes, occultations with convolve=True): chatak convolved the occultation depth (Fp/Fs) and then
  binned it weighted with the unconvolved stellar flux; it now convolves the planet flux (depth x Fs) and the stellar
  flux separately, as the instrument (and BeAR) does, and bins conv(Fp) / conv(Fs). For a 3000 K star the old order
  was off by 28 ppm rms (depth 2700 ppm, R_inst = 1000); for a 5800 K star (petit, c-k) by 0.02 ppm. Native vs
  code='bear' occultations with convolution: 14-23 ppm rms before, 0.3-0.5 after (edges up to 3.8 ppm, see below).
  Same fix in bear_model.calculate_spectrum(convolve=True).
- Open items: per-point R for code='petit' and 'bear', and an exact convolution for code='bear' (done, section 8h);
  GPU check of the bear-native filter and convolution paths (job written, section 8h).

## 8h. Per-point resolving power and exact convolution for code='petit' and 'bear' (implemented 2026-12-14)

- One implementation for both codes, in chatak (utils.instrument_fwhm, gaussian_convolution_blocks /
  gaussian_convolution_matrix): a Gaussian in wavelength with FWHM = lambda / R, or, for a resolving power per data
  point, FWHM = c / R at the bin centres c, linear in wavelength between them, and lambda / R of the end points beyond
  the half bin outside the outermost centres (the same profile as bear-native gives BeAR). Each output point:
  trapezoidal integral of the Gaussian-weighted spectrum over +-5 sigma, normalised by that of the Gaussian (a
  constant is kept exactly). Exact on any grid; replaces gaussian_filter1d with one pixel sigma (bear) and pRT's
  SpectralModel.convolve (petit) for scalar R too (decision 2026-12-14). bear_model.calculate_spectrum(convolve=True)
  (standalone use) still uses convolve_constant_resolution.
- Convolution and band integration are one sparse matrix per instrument (band kernel x convolution, bins x window),
  built at the first call and cached (the model grid does not change); the full convolution matrix (output points x
  window) is kept if it has <= 2e7 entries, otherwise applied block by block (rebin=False, pRT's rebinning, and the
  transit light source effect, which multiplies the convolved spectrum before the binning).
- Transit depths are convolved (petit: pRT's radius is converted to the depth first; before, pRT's radius was
  convolved and then squared: 0.65 ppm mean, 0.74 rms, 1.8 max difference at R_inst = 1000, 3.0-3.6 micron, lbl
  R = 1e5); occultations: planet and stellar fluxes separately (section 8g).
- Model range: with convolve=True, model() extends each instrument's model range (load.model_range: wav_min / wav_max,
  and conv_min / conv_max) to 5 sigma beyond the outer bin edges (load.extend_model_ranges; the ranges only grow, and
  the models are set up again if one grows: pRT loads its opacities again, the FastChem grid comes from its cache).
  So code='bear''s grid (and its opacity sampling) depends on the outermost FWHM, as bear-native's does.
- resolving_power = {ins: number or array (one value per data point)} for all codes; forward runs: a number.
- Tests (CPU, laptop; forward models):
  - petit lbl (R = 1e5, 3.0-3.6 micron, F322W2 bins): convolved depth vs gaussian_filter1d of the depth (constant-R
    grid): 0.004 ppm rms; occultation vs conv(d S) / conv(S): 0.008 ppm rms; constant array = scalar (1e-12); stepped
    plateaus exact.
  - bear (NIRCam, R = 100k, R_inst = 1000) vs bear-native: F322W2 0.044, F444W 0.10 ppm rms (before: 0.28, 0.16; F444W
    edge 0.3 ppm, before 3.8); F150W2 1-2 ppm rms (the 1-2 micron grids of the two codes share only ~24 of 74,600
    points: opacity sampling; 2.45-5 micron: bear's grid is a subset of native's). Occultation: 0.2 ppm rms (as
    without convolution). R_inst = 100: 0.03-0.07 ppm rms in all instruments.
  - bear: constant array = scalar (4e-12); stepped plateaus exact (same data object, same grid); band kernel x
    (rebin=False convolution) = the combined matrix (4e-11).
  - Time per model (CPU, bear, R = 100k): 0.42 s convolved vs 0.50 s without (the combined matrix is cheaper than
    gaussian_filter1d + binning); one-time set-up 2.6 s (R_inst = 1000) and 17-18 s (R_inst = 100, ~5000 grid points
    per kernel).
- GPU check: tests/cluster/check_bear_convolution.py + submit_bear_convolution_check.lsf (both codes, free and
  free-occ, R = 100k: response, convolution, both, per-point R constant and stepped; GPU vs CPU, native vs bear, routes,
  normalisation, timing incl. R_inst = 100). CPU run on the laptop: all exact checks pass.
- First GPU run (job 30766464, V100, 2026-12-14): case free complete, all 14 checks PASS (response effect native vs
  bear 0.002 ppm rms, under convolution 0.024; array = scalar; bear plateaus ~4e-12; routes L - M ~4e-12; flat-line
  normalisation GPU / CPU 2.6e-5). GPU time per likelihood: native 2.1 ms (plain) / 2.4 ms (conv), bear 4.0 / 5.1 ms;
  bear-native set-up with convolution ~110 s (BeAR's own; 7 s without). The job then ended in the R_inst = 100 timing
  of bear-native: bug #6 (below); free-occ not run. The script now writes the summary after each case and runs the
  timing last.
- Full GPU run (job 30768496, V100, 54 min, 2026-12-14): all 28 checks PASS (free and free-occ). Native - bear
  (GPU): F322W2 / F444W 0.03-0.11 ppm rms with convolution (max 0.34; occultation with response + convolution: 0.54 ppm
  in the F444W edge bins, 0.09 inside); F150W2 2.3 ppm rms, max 11.6 (free) and 0.7 / 2.9 (free-occ) with convolution,
  0.06 without: opacity sampling (the two 1-2 micron grids differ once convolved; F150W2 errors 12-16 ppm, so ~0.15
  sigma rms; 2.45-5 micron: bear's grid is a subset of native's). Native stepped inner plateau in F150W2: 3.4 / 1.2 ppm
  (native's grid follows the outermost FWHM; expected). Native GPU - CPU: <= 0.03 ppm rms except bug #5 (free-occ
  F444W 1.27 rms, 3.5 max; lnL +1.4 at the truth). lnL native - bear with convolution: mean -3.3 (free), +7.4 (occ),
  max 16-44 over the 10 points (F150W2 sampling). GPU time per likelihood: native 1.7-3.2 ms, native L 1.5-3.0, bear
  3.7-7.1 ms; bear at R_inst = 100: 8.2 / 13.0 ms (set-up and first model 47 s); native at R_inst = 100 refused by the
  guard (bug #6; the driver query gave 98,304 bytes).
- F150W2 sampling check (local CPU, 2026-12-14; scratch script, free case, 4 parameter sets): both codes at R = 100k
  against code='bear' at the table limit (R = 1.01e6, every table point), same convolution and binning. Reproduces the
  cluster's native - bear exactly (2.29 rms, 11.61 max at 1.8754 micron). Each code vs the reference in F150W2: plain
  1.04-1.15 ppm rms (both), convolved bear 1.14-1.32, native 1.24-1.49 (max 5.5-6.8; 0.06-0.10 sigma rms). The 11.6
  ppm bin is where both codes have their largest error, with opposite signs (-6.05 native, +5.55 bear). Convolution
  barely changes the accuracy; the two grids just sample the line forest differently. Total delta chi^2 29-44, mostly
  F444W (3.4-4.1 ppm rms, 0.51-0.60 sigma) and F322W2 (1.6-2.1 ppm, ~0.3 sigma); linear biases <= 0.47 sigma (native,
  convolved), F150W2's share <= 0.12 sigma. Conclusion: R = 100k is enough for F150W2; F444W sets the required R.
  152 s, 8 GB peak.
- Bug #6 (BeAR, GPU convolution, src/CUDA_kernels/convolution_kernels.cu:241): when an instrument's shared-memory
  tile needs 48-96 KB, BeAR sets cudaFuncAttributeMaxDynamicSharedMemorySize to exactly 96 KB; with the kernel's 8 bytes
  of static shared memory that exceeds the V100's opt-in limit (98,304 bytes in all), cudaFuncSetAttribute returns
  "invalid argument" and gpuErrchk ends the process. The tile depends on BeAR's grid and R_inst: at BeAR R = 100k
  (NIRCam), R_inst = 100 gives 41 KB (F150W2) and 50.7 / 51.4 KB (F322W2 / F444W), R_inst = 400 15 KB, 1000 7 KB.
  Affects V100 (and T4, 64 KB); A100 / H100 / A10 / A40 have more. Only code='bear-native' (code='bear': chatak
  convolves; the extension uses no BeAR convolution). Fix (upstream): request shared_bytes, or the device's opt-in limit
  minus the kernel's static size. Not reported yet.
  Guard (implemented 2026-12-14): bear_native.NativeRetrieval._check_gpu_convolution, after BeAR builds its grid and
  before the first model (the flat-line normalisation): BeAR's tiles from its grid (bear_convolution_tiles, a port of
  its window and tile code; the index search agrees with a literal port of findClosestIndex on 20,914 values) and the
  GPU's opt-in limit from the CUDA driver (ctypes, cuDeviceGetAttribute 97); raises BeARNativeError if a tile needs
  48-96 KB and the GPU allows less than 96 KB + 8 bytes (or cannot be asked). Skipped if BeAR's source next to its
  module no longer requests the fixed 96 KB. Checked on the CPU with BeAR's real grids (R_inst = 100: same 177,164
  points as job 30766464): flags F322W2 and F444W at R_inst = 100 for a V100, nothing at 400 / 1000 / 3000 / stepped,
  nothing on an A100.
- Open: petit occultations without response functions are rebinned by pRT as the ratio Fp/Fs (not Fp and Fs
  separately, as the band integration does), and petit transmission without convolution rebins the radius before
  squaring (both second order; not changed, to be decided).

## 9. Planned: ground-based high resolution

- In bear-native first (BeAR has high-resolution observations, model transforms, GPU likelihood kernels, velocity and
  phase-resolved broadening modules).
- Later, a code-independent high-resolution module in chatak (Doppler shifts per exposure with Kp, v_sys and
  barycentric velocity; broadening; processing the model like the data, PCA/SysRem; likelihood) for code='petit'
  (line-by-line) and code='bear': an independent check of bear-native, and all chatak features in high resolution;
  10-100x slower than bear-native.
- Design the high-resolution data format and front end once, for all codes.

## 10. Order of work

1. Done: GPU sharing test (MPS works); nthreads > 1 with use_gpu implemented.
2. Done: extension GPU check (passed). Done: shared spectra (cluster check pending). Next: rerun the GPU retrievals
   with the v2 extension, shared spectra and several workers.
3. Done: occultations in the extension and in bear-native; GPU check and injection retrievals passed (section 8f).
4. Done: bear-native for low resolution (both routes), compared against code='bear'; GPU check and the free and eq
   injection retrievals passed (section 8).
5. High-resolution data format and front end; high resolution in bear-native.
6. Code-independent high-resolution module for petit and bear.

Other open items: the petit rebinning questions of section 8h; the transmission stellar weighting of the
convolution (conv(F* delta) / conv(F*), section 8g discussion, later); report the BeAR bugs (sections 2, 7, 8, 8c: occultation observations reference, calcFluxGPU, sampleSpectralGrid merge, stellar grid path, GPU opacity pressure interpolation, grey cloud top above the grid) and the numpy-buffer request upstream; the 6.79 ppm GPU-CPU difference of
the occultation check; the pRT Chrome error in the occultation/spot comparisons of tests/Check_bear.py.

## 11. Installing with pip (question for later)

Goal: `pip install chatak`, with a simple build of the extension. Constraint: the extension depends on the user's own
BeAR build (static libraries, CUDA version, GPU architecture), and BeAR is not pip-installable, so the extension
cannot be shipped in a PyPI wheel. Options:

Decision (2026-12-09): the first option. chatak stays a pure-Python package; after installing it (and building
BeAR), the user builds the extension with one command. To be implemented after the extension passes the GPU check.

- (Chosen) chatak stays a pure-Python wheel; the extension sources ship inside the package, and one command after
  building BeAR builds it, e.g. `chatak-build-bear-ext --bear-path ~/BeAR`. The module goes into a user folder keyed
  by Python version and BeAR commit (so several builds can coexist), and chatak finds it there. CMake and pybind11
  from pip (no dependence on the cluster's CMake).
- Build at pip install time (scikit-build-core, `BEAR_PATH=~/BeAR pip install chatak`): only from source, harder to
  debug inside pip, and a reinstall after every BeAR rebuild.
- chatak fetches and builds BeAR itself: long and fragile installs (CUDA, Fortran).
- If BeAR upstream accepts numpy buffers (and a grey-cloud input), the extension may no longer be needed.

## 12. Files from this work

- chatak/bear_model.py (backends, cloud terms, EmissionModel occultations), chatak/bear_utils.py
  (import_bear_ext, bear_checkout_commit, gpu_sharing_problem), chatak/chatak.py (bear_settings documentation).
- bear_ext/ (extension sources and build).
- tests/cluster/: bear_cloud_timing.py (cloud-array timing; `--clear-only`, `--wmin`, `--wmax`),
  bear_occultation_debug.py, bear_gpu_sharing.py (`--extension`) + submit_bear_gpu_sharing.lsf,
  check_shared_spectra.py + submit_shared_spectra_check.lsf, check_bear_ext.py +
  submit_bear_ext_check.lsf, setup_bear.sh (builds the extension), bear_install.py.
- chatak/bear_native.py (code='bear-native').
- tests/cluster/check_bear_native.py + submit_bear_native_check.lsf, submit_bear_native_retrievals_gpu.lsf.
- chatak/clouds.py (finite gray cloud deck, section 8c).
- chatak/sampling.py (opacity-sampling check, section 8e).
- tests/cluster/submit_bear_highres_injection_gpu.lsf (section 8d).
- tests/cluster/submit_bear_occ_check.lsf and submit_bear_occ_injection_gpu.lsf (section 8f); occultation cases in
  check_bear_ext.py and check_bear_native.py (`--star-teff`).
- chatak/bear_native.py: response functions, convolution, per-point R (section 8g).
- chatak/utils.py (instrument_fwhm, gaussian_convolution_*), chatak/chatak.py (model._set_convolution,
  _convolution, _convolved_kernel; load.model_range, extend_model_ranges) (section 8h).
- tests/cluster/check_bear_convolution.py + submit_bear_convolution_check.lsf (section 8h).
- tests/Retrieval_bear_injection.py (defaults now `--resolution 100000 --truth-resolution 200000`; `--truth-resolution`, `--backend`, `--code`, `--likelihood`; `--truth-code bear-native`).
