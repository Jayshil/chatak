#!/bin/bash
# Rebuild chatak's BeAR extension (chatak/_bear_ext*.so, sources in bear_ext/) on the cluster, in an interactive
# session, then check that the new module loads, has CUDA, and is the version chatak needs. Run it after changing the
# extension's sources (e.g., a git pull that changes bear_ext/) or after rebuilding BeAR; new wavelength ranges,
# instruments, or data do NOT need a rebuild (the spectral grid is built when a model is created).
#
#     bash tests/cluster/rebuild_bear_ext.sh
#
# A GPU is not needed to compile (nvcc only needs the CUDA module of bear_env.sh), so any interactive node works.
# Do not rebuild while jobs that use the extension are starting: the module file is replaced during the build.
set -eo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

# 'module' is not always defined in a non-login bash
if ! type module >/dev/null 2>&1; then
    source /etc/profile
fi
source "$HERE/bear_env.sh"

command -v nvcc >/dev/null || { echo "ERROR: nvcc not found (is the CUDA module of bear_env.sh loaded?)" >&2; exit 1; }

bash "$ROOT/bear_ext/build.sh"

python - <<EOF
import sys
sys.path.insert(0, '$ROOT')
from chatak import _bear_ext as ext
from chatak.bear_model import EXT_VERSION
print(f'chatak._bear_ext: {ext.__file__}')
print(f'version {ext.version} (chatak needs {EXT_VERSION}), CUDA: {ext.cuda}, BeAR commit: {ext.bear_commit[:10]}')
problems = []
if ext.version < EXT_VERSION:
    problems.append(f'version {ext.version} < {EXT_VERSION}')
if not ext.cuda:
    problems.append('built without CUDA')
if not hasattr(ext, 'EmissionEngine'):
    problems.append('no EmissionEngine (occultations)')
if problems:
    sys.exit('ERROR: ' + '; '.join(problems))
print('OK: the extension is ready (submit the check job with BUILD_EXT=0 or its default).')
EOF
