# BeAR in chatak: GPU speed, the compiled extension, and plans (notes, December 2026)

Notes from the work on `code='bear'` after the first cluster runs: why the first GPU retrieval was slow, what was
measured, what was decided, what was built, and what is still open. File and function names refer to the repository
as of 2026-12-09.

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
| Several sampler processes sharing one GPU | Being tested (section 6). |
| Own C++/CUDA extension ("Level 2") | Approved and implemented (section 5). |
| BeAR's own retrieval path (`bear.Retrieval(...).computeLikelihood`) | Planned as a new code mode (section 7). |

## 5. chatak's BeAR extension (implemented, transmission only)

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
- GPU: not yet tested. Job: tests/cluster/submit_bear_ext_check.lsf (builds the extension, then compares the backends
  on CPU and GPU; results in tests/Analysis/BeARExtCheck/summary.txt). Expected: differences well below 1 ppm
  (float32) and ~0.5 ms instead of ~18 ms per cloudy spectrum.
- tests/Retrieval_bear_injection.py has `--backend auto|extension|python`.

## 6. Several sampler processes on one GPU

- The GPU jobs asked for 4 cores but used one: `--gpu` sets nthreads = 1, and chatak refuses use_gpu with
  nthreads > 1 (chatak.py, fit `__init__`).
- `mode=exclusive_process` allows only one process (CUDA context) on the GPU. Spawned workers are still separate
  processes, so it does not help; spawn only avoids the fork-after-CUDA problem. Threads do not help either: BeAR's
  calls hold the GIL during the conversion. Ways out: MPS (`-gpu "num=1:mode=exclusive_process:mps=yes"`) or
  `mode=shared`.
- Test: tests/cluster/bear_gpu_sharing.py + submit_bear_gpu_sharing.lsf, submitted three times (exclusive_process,
  MPS, shared), N = 1, 2, 4, 8 spawned processes, each with its own GPU model. Results pending.
- If sharing works: allow nthreads > 1 with use_gpu, start the workers with 'spawn', drop `exclusive_process` (or use
  MPS). Each worker holds its own opacity tables on the GPU (small at R = 2000, a limit at R ~ 1e6). Check how many
  cores per GPU the queue allows.

## 7. Planned: `code='bear-native'` (BeAR's own retrieval path)

- New code mode (name to be decided) that uses `bear.Retrieval(config, TransmissionModelConfig, observations,
  priors).computeLikelihood(params)` whatever the data, with chatak's front end, priors and sampler (chatak passes
  only physical parameter values, so all chatak prior types are kept). Everything is computed on the GPU.
- Joint fits: per-instrument choice of route (e.g. `bear_route={'NIRSpec': 'chatak'}`). Suggested implementation of
  the chatak route inside bear-native: a second `Retrieval` with only those instruments returns their binned spectra
  (`computeModel`), and chatak adds its own noise model (offsets, jitter, LM/NLM, GP). The atmosphere is then the same
  for all instruments. (Check that `computeModel` runs on the GPU.)
- Feature inventory against BeAR's modules:

| chatak feature | BeAR native path |
|---|---|
| Free chemistry (line-log, H2/He filling) | yes: isoprofile + background (check the H2/He filling) |
| FastChem logZ, C/O | yes: eq |
| logPquench, element ratios | no |
| T-P isothermal, Guillot, Madhusudhan-Seager | yes (check conventions) |
| T-P isosurf, powerlaw, tgrad, tcs, tls | no (BeAR has B-spline, PCHIP, polynomial, Milne) |
| Grey deck (ctp) | yes: grey cloud model |
| Haze (hazefac x Rayleigh) | no (power_law cloud is different physics) |
| Stellar contamination | yes: module with temperature offsets (convert chatak's absolute Tspot/Tfac) |
| Mass fit, Rp, Rs | yes, by translation (g = GM/Rp^2) |
| Free refP | no: BeAR's reference pressure is fixed in the config |
| Instrument offsets | yes: shift_const |
| Per-instrument jitter, LM/NLM, GP | only through computeModel + chatak's likelihood (BeAR has one global error inflation) |
| Different atmospheres per instrument | no (one atmosphere per Retrieval) |
| Ground-based high resolution | yes, on the GPU |

- Parameter translation example (free case): log10(surfgrav) -> log g; rprs x rst -> R_p (at the fixed reference
  pressure); rst -> R_*; isotemp -> const T; line-log X -> isoprofile abundances; log10(ctp) -> grey cloud top (fixed
  large optical depth, bottom of the grid); offset_<ins> -> shift_const; Tspot, Tfac -> offsets from Tphot.
- Confirm that BeAR does not apply prior bounds inside `computeLikelihood`.

## 8. Planned: ground-based high resolution

- In bear-native first (BeAR has high-resolution observations, model transforms, GPU likelihood kernels, velocity and
  phase-resolved broadening modules).
- Later, a code-independent high-resolution module in chatak (Doppler shifts per exposure with Kp, v_sys and
  barycentric velocity; broadening; processing the model like the data, PCA/SysRem; likelihood) for code='petit'
  (line-by-line) and code='bear': an independent check of bear-native, and all chatak features in high resolution;
  10-100x slower than bear-native.
- Design the high-resolution data format and front end once, for all codes.

## 9. Order of work

1. GPU sharing test (results pending).
2. Extension GPU check (results pending); then rerun the GPU retrieval with the extension (and several workers, if
   sharing works).
3. Occultations in the extension (subclass of EmissionModel), after transmission is validated.
4. bear-native for low resolution, compared against code='bear'.
5. High-resolution data format and front end; high resolution in bear-native.
6. Code-independent high-resolution module for petit and bear.

Other open items: report the two BeAR bugs and the numpy-buffer request upstream; the 6.79 ppm GPU-CPU difference of
the occultation check; the pRT Chrome error in the occultation/spot comparisons of tests/Check_bear.py.

## 10. Installing with pip (question for later)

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

## 11. Files from this work

- chatak/bear_model.py (backends, cloud terms, EmissionModel occultations), chatak/bear_utils.py
  (import_bear_ext, bear_checkout_commit), chatak/chatak.py (bear_settings documentation).
- bear_ext/ (extension sources and build).
- tests/cluster/: bear_cloud_timing.py (cloud-array timing; `--clear-only`, `--wmin`, `--wmax`),
  bear_occultation_debug.py, bear_gpu_sharing.py + submit_bear_gpu_sharing.lsf, check_bear_ext.py +
  submit_bear_ext_check.lsf, setup_bear.sh (builds the extension), bear_install.py.
- tests/Retrieval_bear_injection.py (`--backend`).
