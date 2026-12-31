#!/usr/bin/env bash
# All writes, including compiled libraries, stay under the chosen output root.
export S="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export EGO="$(cd "$S/../.." && pwd -P)"
D="$(realpath -m -- "${CUT_RUN:?Specify a fresh output directory}")" || return 2
export D
if [[ "$D" == / || "$D" == "$EGO" ]]; then echo 'Invalid output path' >&2; return 2; fi
umask 077
mkdir -p "$D"/{cache,logs,release} || return 2
export PY="${CUT_PYTHON:-python3}"
export PYTHONPATH="$S:$S/runtime:$EGO/src"
export TMPDIR="$D/cache" XDG_CACHE_HOME="$D/cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
unset CUT_WEARABLE CUT_RAWPOSE
cd "$S" || return 2
