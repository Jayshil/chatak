#!/bin/bash
# One-time setup of BeAR (code='bear') on the cluster: build the ORIGINAL upstream BeAR (NewStrangeWorlds/BeAR) with
# CUDA, build chatak's BeAR extension against it (bear_ext/build.sh), and build chatak's PHOENIX stellar grid in BeAR's
# format (for occultations and stellar contamination).
#
# Upstream BeAR needs, at build time: nvcc (a CUDA toolkit module, not only the driver), a C++17 compiler, gfortran
# (for MultiNest), CMake >= 3.15, and the Python of the environment chatak runs in. Run it with bash (not sh) on a GPU
# node of the type the jobs will use, e.g.:
#     bsub -q gpudtuspace -gpu "num=1:mode=exclusive_process" -n 4 -W 1:00 -R "rusage[mem=8GB]" -Is bash
#     module avail cuda gcc            # pick the modules (names differ between clusters)
#     module load cuda/12.9.1          # CUDA 12 (not 13: CUDA 13 dropped V100 / Volta, sm_70, support)
#     module load gcc/13.4.0-binutils-2.44   # host compiler supported by CUDA 12.9, with gfortran
#     source ~/miniforge3/bin/activate && conda activate /work2/lbuc/japa/env/prtest/
#     bash tests/cluster/setup_bear.sh
# Options (environment variables):
#     BEAR_DIR          where BeAR is cloned and built (default: $HOME/BeAR)
#     BEAR_REF          git branch/tag/commit to build (default: master, i.e. upstream BeAR without modifications)
#     BEAR_SM           CUDA compute capability without the dot: 70 (V100), 80 (A100), 90 (H100). Default: detected
#                       from the GPU of the node (upstream BeAR would otherwise build for sm_75, which cannot run on a
#                       V100). A build for 70 also runs on newer GPUs (the PTX is compiled for them at the first run).
#     BEAR_STELLAR_GRID where the PHOENIX grid is written (default: $HOME/BeAR_stellar_grid)
#
# The opacity data (DACE / HELIOS-K format, folders <isotopologue>__<line list> with filelist.dat; CIA in CIA/H2-H2,
# CIA/H2-He) are not downloaded here: copy them to the cluster (e.g. with download_dace_opacities.py) and set
# BEAR_OPACITY_PATH (or BEAR_MOLECULE_PATH, BEAR_ATOM_PATH, BEAR_CIA_PATH) in the job scripts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BEAR_DIR="${BEAR_DIR:-$HOME/BeAR}"
BEAR_REF="${BEAR_REF:-master}"
BEAR_STELLAR_GRID="${BEAR_STELLAR_GRID:-$HOME/BeAR_stellar_grid}"

fail() { echo "ERROR: $*" >&2; exit 1; }

# ---- Build requirements (checked before anything is built) ----
command -v nvcc >/dev/null 2>&1 || fail "nvcc not found: load a CUDA toolkit module (e.g. 'module avail cuda', then
       'module load cuda/12.9.1'; not cuda/13.* for V100). nvidia-smi only shows the driver; the compiler comes with the toolkit."
command -v gfortran >/dev/null 2>&1 || fail "gfortran not found (upstream BeAR compiles MultiNest): load a GCC module
       with Fortran (e.g. 'module avail gcc'), or install gfortran into the conda environment
       ('conda install -c conda-forge gfortran')."
command -v python >/dev/null 2>&1 || fail "python not found: activate the conda environment used for chatak."
NVCC_VERSION="$(nvcc --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')"
NVCC_MAJOR="${NVCC_VERSION%%.*}"

if [ -z "${BEAR_SM:-}" ]; then
    command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi not found: run this on a GPU node, or set BEAR_SM (e.g. 70 for V100)."
    BEAR_SM="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
    [ -n "$BEAR_SM" ] || fail "Could not detect the GPU's compute capability: set BEAR_SM (70 for V100, 80 for A100)."
fi
if [ "$NVCC_MAJOR" -ge 13 ] && [ "$BEAR_SM" -lt 75 ]; then
    fail "nvcc $NVCC_VERSION cannot compile for sm_$BEAR_SM (CUDA 13 dropped Volta/V100 and older GPUs): load a CUDA 12.x
       module instead."
fi
echo "nvcc $NVCC_VERSION ($(command -v nvcc)); gfortran $(gfortran -dumpversion); GPU architecture sm_$BEAR_SM;"\
     "python $(command -v python)"

# ---- Clone and build upstream BeAR ----
if [ ! -d "$BEAR_DIR" ]; then
    git clone https://github.com/NewStrangeWorlds/BeAR.git "$BEAR_DIR"
fi
cd "$BEAR_DIR"
git fetch origin
git checkout "$BEAR_REF"
git pull --ff-only origin "$BEAR_REF" || true

# A failed configuration leaves its results (e.g. compilers not found) in the CMake cache: start from a clean folder.
rm -rf build
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" \
    -DCMAKE_Fortran_COMPILER="$(command -v gfortran)" \
    -DSM="$BEAR_SM" \
    -DPython3_EXECUTABLE="$(command -v python)"
make -j "${LSB_DJOB_NUMPROC:-4}"
ls "$BEAR_DIR"/python/lib/bear*.so

# Import test (chatak finds the module through BEAR_PATH).
export BEAR_PATH="$BEAR_DIR"
python -c "import sys; sys.path.insert(0, '$SCRIPT_DIR/../..'); from chatak import bear_utils as bu; bear = bu.import_bear(); print('bear module:', bear.__file__)"

# chatak's BeAR extension (chatak/_bear_ext*.so; bear_settings['backend']): compiled against this BeAR build.
# Rebuild it after every rebuild of BeAR: BEAR_PATH=$BEAR_DIR bash bear_ext/build.sh
BEAR_PATH="$BEAR_DIR" bash "$SCRIPT_DIR/../../bear_ext/build.sh"

# PHOENIX grid (Husser et al. 2013) at log g = 4.5, [M/H] = 0, 2300-7000 K, R = 100000 over 0.3-30 micron
# (build_phoenix_grid's default; about 300 MB of downloads, 90 MB written). For high-resolution models, PHOENIX's own
# wavelengths instead: resolution=None (about 330 MB written).
python -c "
import sys; sys.path.insert(0, '$SCRIPT_DIR/../..')
from chatak import bear_utils as bu
bu.build_phoenix_grid('$BEAR_STELLAR_GRID', teff_range=(2300., 7000.), keep_raw=False)
"
echo "Done. In the job scripts, load the same modules, and set BEAR_PATH=$BEAR_DIR and BEAR_STELLAR_GRID=$BEAR_STELLAR_GRID"
echo "(and BEAR_OPACITY_PATH). The GPU code is built for sm_$BEAR_SM."
