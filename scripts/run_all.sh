#!/bin/zsh
# Rebuild everything after the wind and SDK results: heat, checks, comparison, figures, web export, key scan.
# usage: scripts/run_all.sh [--main-only] [case ...]     default: every case with a 3D wind field on disk
#   --main-only  skip the sensitivity runs (K, heat flux)
# No paid calls: the keys are removed and Python cannot open a connection to another computer (tests/guard).
# A failed physics check does not stop the rebuild, because it is a result, but the last line and the exit code say it.
set -uo pipefail
REPO=${0:A:h:h}; cd $REPO; PY=$REPO/.venv/bin/python; ROOT=${HEATVOL_ROOT:-$REPO}
for k in ${(k)parameters[(I)INFRARED_*]}; do unset $k; done
export HEATVOL_GUARD=network HEATVOL_GUARD_REPO=$REPO PYTHONPATH=$REPO/tests/guard:$REPO/src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg
main_only=; cases=()
for a in "$@"; do case $a in --main-only) main_only=1;; -*) print -u2 "unknown option $a"; exit 2;; *) cases+=$a;; esac; done
warn=()
step() { local n=$1; shift; print -P "%B== $n%b"; local t=$SECONDS; "$@"; local r=$?; print "   ($((SECONDS-t)) s)"; return $r }
must() { step "$@" || { print -u2 "STOPPED at: $1. Later files are older than this step."; exit 1 } }

# Which heat runs exist: every site case with its own 3D wind on disk, plus `cool`, which uses the wind of `base`.
# mirror and rot90 test the wind only. twobox has no SDK wall temperatures, so all its fluxes are mocked on purpose.
runs=$($PY - $ROOT $cases <<'P'
import pathlib, re, sys
root, want = pathlib.Path(sys.argv[1]), sys.argv[2:]
for case in ("base", "base-mast", "gap", "tower", "cool", "twobox"):
    wind = root / "results" / ("base" if case == "cool" else case) / "wind"
    if want and case not in want: continue
    for f in sorted(wind.glob("field3d_*.bin.gz")):
        if m := re.fullmatch(r"field3d_(\d+)\.bin\.gz", f.name): print(case, int(m[1]))
P
) || { print -u2 "cannot read the list of 3D runs"; exit 1 }
[[ -n $runs ]] || { print -u2 "no 3D wind on disk for: ${cases:-any case}. This script never starts a paid run."; exit 1 }

heat() { must "heat $*" $PY -m heatvol.transport "$@" }
for r in ${(f)runs}; do
  read -r case dir <<<$r
  if [[ $case == twobox ]]; then
    if [[ -n $main_only ]]; then heat $case $dir --mocked; else heat $case $dir --mocked --K 2 1 5 mixing; heat $case $dir --mocked --scheme upwind; fi
    continue
  fi
  if [[ -n $main_only ]]; then heat $case $dir; continue; fi
  heat $case $dir --K 2 1 5 mixing
  heat $case $dir --level low; heat $case $dir --level high; heat $case $dir --exchange all
  [[ $case == cool ]] && { heat $case $dir --cut low; heat $case $dir --cut high }
done
checked=(${cases:#cool})
if (( ! ${#cases} )); then for c in twobox base base-mast gap tower mirror rot90; do [[ -d $ROOT/results/$c/wind ]] && checked+=$c; done; fi
(( ${#checked} )) && { step "physics checks" $PY -m heatvol.checks --case $checked || warn+="physics checks" }
must "web export" $PY -m heatvol.webexport $cases
must "comparison" $PY -m heatvol.compare
must "figures" $PY -m heatvol.figures
must "key scan" $PY scripts/keyscan.py
(( ${#warn} )) && { print "rebuilt, but NOT green: ${(j:, :)warn}"; exit 1 }
print "rebuilt, all green"
