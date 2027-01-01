#!/bin/bash
# Common part of submit_highres_retrievals_gpu.lsf and submit_highres_retrievals_gpudtuspace.lsf: runs the configuration LSB_JOBINDEX of
# Retrieval_highres.py (the list is explained in the first of them). Do not submit this file.
set -eo pipefail

# Environment (modules, conda, BeAR/opacity locations): edit cluster/bear_env.sh
source /work2/lbuc/japa/Codes/chatak/tests/cluster/bear_env.sh
if [ ! -f "$BEAR_PATH/WASP-77Ab_highres/WASP-77Ab_IGRINS_em.dat" ]; then
    echo "The WASP-77 A b data are not in $BEAR_PATH/WASP-77Ab_highres (they are in BeAR's repository)."; exit 1
fi

CONFIGS=(
    "--data wasp77 --likelihood chatak"
    "--data wasp77 --likelihood bear --phase-function dayside"
    "--data wasp77 --likelihood chatak --components 8"
    "--data wasp77 --likelihood chatak --resolution 125000"
    "--data injection --track -200 -20"
    "--data injection --track -150 50"
    "--data white --track -200 -20"
    "--data injection --track -200 -20 --joint"
    "--data wasp77 --likelihood bear --phase-function dayside --slices 40"
    "--data wasp77 --likelihood chatak --slices 40"
    "--data wasp77 --likelihood chatak --phase-function none"
    "--data wasp77 --likelihood bear --phase-function none"
    "--data injection --track -200 -20 --joint --noise-factor 2"
    "--transit --data white"
    "--transit --data injection --noise-factor 2"
    "--transit --data injection --joint --noise-factor 2"
)
INDEX="${LSB_JOBINDEX:-1}"
CONFIG="${CONFIGS[$((INDEX - 1))]}"
EXTRA=""
if [ "${RESTART:-0}" = "1" ]; then EXTRA="--restart"; fi

MEMORY="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1)"
if [ -z "${NPROC:-}" ]; then
    NPROC=$(( (MEMORY - 2000) / 4600 ))
    if [ "$NPROC" -gt 8 ]; then NPROC=8; fi
    if [ "$NPROC" -lt 1 ]; then NPROC=1; fi
fi

echo "Host: $(hostname); GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader), $MEMORY MiB; configuration $INDEX: $CONFIG; processes: $NPROC"
CMD="python -u /work2/lbuc/japa/Codes/chatak/tests/Retrieval_highres.py --gpu $CONFIG --nthreads $NPROC $EXTRA"
echo "Running: $CMD"
$CMD
