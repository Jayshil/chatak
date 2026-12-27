# Environment for chatak with BeAR (code='bear') on the cluster: modules, conda environment, and the BeAR, opacity,
# stellar grid, and FastChem locations. Source it (do not run it), in an interactive shell or in a job script:
#     source tests/cluster/bear_env.sh
# All BeAR job scripts (submit_bear_*.lsf) source this file, so the locations are only edited here.

# ---- Modules and Python: the same as for building BeAR (setup_bear.sh) ----
# CUDA 12 (CUDA 13 has no V100 support); the CUDA-built BeAR module needs these libraries on CPU nodes as well.
module load cuda/12.9.1
module load gcc/13.4.0-binutils-2.44
source ~/miniforge3/bin/activate
conda activate /work2/lbuc/japa/env/prtest/

# ---- BeAR and its data ----
export BEAR_PATH=$HOME/BeAR                              # BeAR (python/lib/bear*.so), see setup_bear.sh
export BEAR_MOLECULE_PATH=/work3/lukfe/Molecules         # molecular opacities (<isotopologue>_<line list> folders)
export BEAR_CIA_PATH=/work3/lukfe/CIA                    # CIA opacities (folders H2-H2, H2-He)
# Choice where several folders hold the same species (species=folder, comma-separated). CO: ExoMol's 4thplus (infrared and
# UV lines); 12C-16O_Li2015 has irregular pressure nodes, which BeAR interpolates wrongly on the GPU.
export BEAR_OPACITY_FOLDERS="CH4=12C-1H4_HITEMP2020,CO=12C-16O_4thplus"
export BEAR_STELLAR_GRID=$HOME/BeAR_stellar_grid         # PHOENIX grid in BeAR's format, see setup_bear.sh
export FASTCHEM_INPUT_PATH=$HOME/FastChem/input          # FastChem's input/ folder, see setup_fastchem.sh

# ---- MultiNest library built with BeAR (for pymultinest; otherwise only the MultiNest sampler is unavailable) ----
_bear_multinest="$(find "$BEAR_PATH" -maxdepth 4 -name 'libmultinest.so' -print -quit 2>/dev/null)"
if [ -n "$_bear_multinest" ]; then
    export LD_LIBRARY_PATH="$(dirname "$_bear_multinest")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
unset _bear_multinest

# One process per core (samplers use multiprocessing): keep numpy and BeAR's OpenMP single-threaded in each process.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
