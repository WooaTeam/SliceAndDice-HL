#!/usr/bin/env bash
set -eo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
CUT_RUN="$(mktemp -d "${TMPDIR:-/tmp}/slicedice-test.XXXXXXXX")"
export CUT_RUN
test_root="$CUT_RUN"
trap 'rm -rf -- "$test_root"' EXIT
source "$here/src/core/env.sh"
export PYTHONPATH="$PYTHONPATH:$here/src/hl_cut:$S/toolknife:$here/src/hl_cut/blade_fit"
"$PY" -m unittest -v hl_cut.joint.test_joint hl_cut.policy.test_compact
