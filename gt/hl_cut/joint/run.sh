#!/usr/bin/env bash
# Calibrated five-camera inputs -> continuous automatic decisions, fruit and knife poses.
set -eo pipefail
umask 077
if (( $# < 2 || $# > 3 ));then
    echo "Usage: bash run.sh PREPROCESSED FRESH_DEST [RAW_BLADE_OBSERVATIONS]" >&2
    exit 2
fi
root="$(cd "$(dirname "$0")" && pwd -P)"
src="$(realpath -e -- "$1")"
target="$(realpath -m -- "$2")"
obs="$(realpath -e -- "${3:-$src}")"
test -s "$src/registration.json" || { echo "Missing registration.json in $src" >&2; exit 2; }
if [[ -e "$target" || -L "$target" || "$target/" == "$src/"* || "$target/" == "$obs/"* ]];then
    echo "Select a fresh output directory outside the inputs" >&2
    exit 2
fi
export CUT_RUN="$target" BLADE_JOBS="${BLADE_JOBS:-14}"
jobs="${CUT_AUTO_JOBS:-16}"
unset OLD_RUN FRUIT BASE_FIXED
source "$root/../../agent_cut/env.sh" || exit 2
AUT="$root/../auto"
BL="$root/../blade_fit"
export PYTHONPATH="$PYTHONPATH:$root/..:$root/../replay:$S/toolknife:$BL:$root/../platter"
for part in board inputs poses semantic hands depth_check;do
    test -d "$src/$part"
    ln -s "$src/$part" "$D/$part"
done
for part in registration.json split.json;do
    if [[ -f "$src/$part" ]];then cp "$src/$part" "$D/";fi
done
mapfile -t clips < <("$PY" -c 'from cutbase import IDs; print(*IDs, sep="\n")')
(( ${#clips[@]} > 0 )) || exit 2
mkdir -p "$D"/{cloud,visual_input,knife}
for s in "${clips[@]}";do
    echo "$s preparing observations"
    if [[ -f "$src/visual_input/$s.npz" ]];then
        cp "$src/visual_input/$s.npz" "$D/visual_input/"
    else
        (cd "$AUT"; "$PY" detect_visual.py "$s") > "$D/logs/observe_$s"
    fi
    if [[ -d "$src/cloud/$s" ]];then
        ln -s "$src/cloud/$s" "$D/cloud/$s"
    else
        (cd "$AUT"; "$PY" cloud.py "$s" "$jobs") > "$D/logs/cloud_$s"
    fi
    if [[ -f "$obs/knife/$s/observed.npz" && -f "$obs/knife/$s/scene.npz" ]];then
        mkdir "$D/knife/$s"
        cp "$obs/knife/$s"/{scene,observed}.npz "$D/knife/$s/"
    else
        (cd "$BL"; "$PY" observe_blade.py --workers "$BLADE_JOBS" "$s") > "$D/logs/detect_$s"
    fi
done
# No events exist at the input to visual_free. No fitted trajectories are copied.
solve_knife_modes() {
    (cd "$BL"
     "$PY" solve_blade.py --workers "$BLADE_JOBS" --modes "$@"
     "$PY" polish.py "$@") > "$D/logs/$1"
}
echo "Solving independent knife poses"
solve_knife_modes visual_free
"$PY" "$root/events.py" "${clips[@]}" | tee "$D/logs/events"
for s in "${clips[@]}";do
    args=()
    if "$PY" -c 'import sys; from cutbase import config; sys.exit(config(sys.argv[1]).get("fruit") != "custom")' "$s";then
        args+=(--mixed)
    fi
    echo "$s tracking live parents and fitting fruit"
    PYTHONPATH="$AUT:$PYTHONPATH" CUT_PARALLEL_POSES=1 "$PY" "$root/route.py" "$s" "${args[@]}" > "$D/logs/follow_$s"
    "$PY" reconstruct.py gt "$s" --jobs "$jobs" --refine-contacts > "$D/logs/fit_$s"
    "$PY" grade.py gt "$s" > "$D/logs/grade_$s"
done
echo "Refining knife poses"
solve_knife_modes track
(cd "$BL"; "$PY" export_blade.py)
if [[ "${CUT_DROPOUT:-0}" == 1 ]]; then
    solve_knife_modes hide hide_free
fi
echo "Finished $D"
