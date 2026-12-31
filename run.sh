#!/usr/bin/env bash
# Reconstruct directly from the unpacked, calibrated observations.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd -P)"
if [[ "$#" != 2 ]]; then
    echo 'Usage: bash run.sh /path/to/SimplePlatter /path/to/new-output' >&2
    exit 2
fi
for binary in g++ realpath; do
    command -v "$binary" >/dev/null || { echo "Missing $binary" >&2; exit 2; }
done
export CUT_PYTHON="$(command -v "${CUT_PYTHON:-python3}")"
export PYTHONDONTWRITEBYTECODE=1
export CUT_AUTO_JOBS="${CUT_AUTO_JOBS:-8}" BLADE_JOBS="${BLADE_JOBS:-8}"
for n in "$CUT_AUTO_JOBS" "$BLADE_JOBS"; do
    [[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo 'Worker counts must be positive integers' >&2; exit 2; }
done
"$CUT_PYTHON" -c 'import numpy, cv2, scipy, sys; assert (3,10) <= sys.version_info[:2] < (3,14), "Use CPython 3.12 for this release"'
for d in board inputs poses semantic hands depth_check; do
    [[ -d "$1/$d" ]] || { echo "Missing $1/$d" >&2; exit 2; }
done
exec bash "$here/src/hl_cut/joint/run.sh" "$1" "$2"
