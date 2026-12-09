#!/bin/bash
# Build chatak's BeAR extension (chatak/_bear_ext*.so) against a built, unmodified BeAR. Run it with the Python of the
# environment chatak runs in active, after BeAR has been built (tests/cluster/setup_bear.sh on the cluster), and with
# the same modules loaded as for BeAR (CUDA, GCC). Rebuild it after rebuilding BeAR.
#     BEAR_PATH=$HOME/BeAR bash bear_ext/build.sh
# It uses BeAR's compilers and GPU architecture (from BeAR's CMake cache), so that both are compiled alike.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BEAR_PATH="${BEAR_PATH:-$HOME/BeAR}"
PYTHON="$(command -v python)"
BUILD="$HERE/build"
CACHE="$BEAR_PATH/build/CMakeCache.txt"

[ -f "$CACHE" ] || { echo "ERROR: $CACHE not found: build BeAR first (with its Python module)." >&2; exit 1; }
cache_value() { sed -n "s/^$1:[A-Z]*=//p" "$CACHE" | head -n 1; }

ARGS=(-DBEAR_PATH="$BEAR_PATH" -DPython_EXECUTABLE="$PYTHON" -DCMAKE_BUILD_TYPE=Release)
for var in CMAKE_C_COMPILER CMAKE_CXX_COMPILER CMAKE_CUDA_COMPILER; do
    value="$(cache_value "$var")"
    [ -n "$value" ] && ARGS+=("-D$var=$value")
done
SM="$(cache_value SM)"
[ -n "$SM" ] && [ "$SM" != "0" ] && ARGS+=("-DBEAR_SM=$SM")
[ -z "$SM" ] || [ "$SM" = "0" ] && ARGS+=("-DBEAR_SM=75")     # BeAR's default architecture

if [ "$(uname)" = "Darwin" ]; then
    # conda's cctools (ld, strip) break Python modules on macOS: use the system and Homebrew tools
    export PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
    ARGS+=(-DBLA_VENDOR=Apple)
fi

rm -rf "$BUILD"
cmake -S "$HERE" -B "$BUILD" "${ARGS[@]}"
cmake --build "$BUILD" -j "${LSB_DJOB_NUMPROC:-4}"

"$PYTHON" -c "import sys; sys.path.insert(0, '$HERE/..'); from chatak import _bear_ext as e; print('chatak._bear_ext:', e.__file__, '| CUDA:', e.cuda, '| BeAR commit:', e.bear_commit)"
