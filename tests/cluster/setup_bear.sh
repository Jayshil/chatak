#!/bin/bash
# One-time setup of BeAR (code='bear') on the cluster: build the ORIGINAL upstream BeAR (NewStrangeWorlds/BeAR) with
# CUDA, and build chatak's PHOENIX stellar grid in BeAR's format (for occultations and stellar contamination).
#
# Run it on a GPU node (the CUDA compiler and the GPU architecture are detected there), with the conda environment used
# for chatak activated, e.g.:
#     bsub -q gpua100 -gpu "num=1:mode=exclusive_process" -n 4 -W 1:00 -R "rusage[mem=8GB]" -Is bash
#     module load cuda/12.4            # (edit: a CUDA module of the cluster)
#     source ~/miniforge3/bin/activate && conda activate /work2/lbuc/japa/env/prtest/
#     bash setup_bear.sh
# Options (environment variables):
#     BEAR_DIR          where BeAR is cloned and built (default: $HOME/BeAR)
#     BEAR_REF          git branch/tag/commit to build (default: master, i.e. upstream BeAR without modifications)
#     BEAR_SM           CUDA compute capability without the dot, e.g. 80 (A100) or 70 (V100); default: BeAR's choice
#     BEAR_STELLAR_GRID where the PHOENIX grid is written (default: $HOME/BeAR_stellar_grid)
#
# The opacity data (DACE / HELIOS-K format, folders <isotopologue>__<line list> with filelist.dat; CIA in CIA/H2-H2,
# CIA/H2-He) are not downloaded here: copy them to the cluster (e.g. with download_dace_opacities.py) and set
# BEAR_OPACITY_PATH in the job scripts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BEAR_DIR="${BEAR_DIR:-$HOME/BeAR}"
BEAR_REF="${BEAR_REF:-master}"
BEAR_STELLAR_GRID="${BEAR_STELLAR_GRID:-$HOME/BeAR_stellar_grid}"

if [ ! -d "$BEAR_DIR" ]; then
    git clone https://github.com/NewStrangeWorlds/BeAR.git "$BEAR_DIR"
fi
cd "$BEAR_DIR"
git fetch origin
git checkout "$BEAR_REF"
git pull --ff-only origin "$BEAR_REF" || true

mkdir -p build && cd build
SM_FLAG=""
if [ -n "${BEAR_SM:-}" ]; then SM_FLAG="-DSM=$BEAR_SM"; fi
cmake .. -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$(which python)" $SM_FLAG
make -j "${LSB_DJOB_NUMPROC:-4}"
ls "$BEAR_DIR"/python/lib/bear*.so

# Import test (chatak finds the module through BEAR_PATH).
export BEAR_PATH="$BEAR_DIR"
python -c "import sys; sys.path.insert(0, '$SCRIPT_DIR/../..'); from chatak import bear_utils as bu; bear = bu.import_bear(); print('bear module:', bear.__file__)"

# PHOENIX grid (Husser et al. 2013) at log g = 4.5, [M/H] = 0, 2300-7000 K, R = 10000 (about 300 MB of downloads).
python -c "
import sys; sys.path.insert(0, '$SCRIPT_DIR/../..')
from chatak import bear_utils as bu
bu.build_phoenix_grid('$BEAR_STELLAR_GRID', teff_range=(2300., 7000.), keep_raw=False)
"
echo "Done. In the job scripts, set BEAR_PATH=$BEAR_DIR and BEAR_STELLAR_GRID=$BEAR_STELLAR_GRID (and BEAR_OPACITY_PATH)."
