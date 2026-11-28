#!/bin/bash
# One-time setup of FastChem on the cluster: build pyfastchem from source with -O3 (the PyPI wheel is ~10x slower),
# and keep FastChem's input data (element abundances, logK files), which the pip package does not include.
#
# Usage (with the conda environment used for chatak activated):
#     bash setup_fastchem.sh
# Options (environment variables):
#     FASTCHEM_DIR   where FastChem is cloned (default: $HOME/FastChem)
#     FASTCHEM_REF   git tag/commit to build (default: v4.0.4, the version used for development)
#
# Afterwards, set FASTCHEM_INPUT_PATH=$FASTCHEM_DIR/input in the job scripts (submit_eq_retrievals.slurm does this).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FASTCHEM_DIR="${FASTCHEM_DIR:-$HOME/FastChem}"
FASTCHEM_REF="${FASTCHEM_REF:-v4.0.4}"

if [ ! -d "$FASTCHEM_DIR" ]; then
    git clone https://github.com/NewStrangeWorlds/FastChem.git "$FASTCHEM_DIR"
fi
cd "$FASTCHEM_DIR"
git fetch --tags
git checkout "$FASTCHEM_REF"

# Build and install pyfastchem into the active Python environment.
# On Linux, setup.py enables OpenMP when the compiler supports it; chatak runs FastChem single-threaded inside each
# sampler process, so jobs should set OMP_NUM_THREADS=1.
CFLAGS="-O3" CXXFLAGS="-O3" python -m pip install . --force-reinstall --no-deps

OMP_NUM_THREADS=1 python "$SCRIPT_DIR/check_fastchem_speed.py" --input "$FASTCHEM_DIR/input"
echo "Done. Use FASTCHEM_INPUT_PATH=$FASTCHEM_DIR/input"
