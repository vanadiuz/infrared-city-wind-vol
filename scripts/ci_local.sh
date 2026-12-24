#!/bin/zsh
# What GitHub Actions would run, on this Mac, without a push and without a key. Writes only into a temporary folder.
# usage: scripts/ci_local.sh [--clean]      --clean: test a copy without the git-ignored files, as a fresh checkout would be
# HEATVOL_PYTHON=/path/to/python uses another environment, for example one made only from scripts/requirements.txt
set -uo pipefail
REPO=${0:A:h:h}; PY=${HEATVOL_PYTHON:-$REPO/.venv/bin/python}; T=$(mktemp -d); trap 'rm -rf $T' EXIT; BASE=$REPO
for k in ${(k)parameters[(I)INFRARED_*]}; do unset $k; done
mkdir $T/share; (cd $REPO && git ls-files -co --exclude-standard -z | tar --null -T - -cf - 2>/dev/null) | tar xf - -C $T/share
if [[ ${1:-} == --clean ]]; then cp -cR $T/share $T/checkout; BASE=$T/checkout; fi
cd $BASE; fail=()
step() { local n=$1; shift; local t=$SECONDS; if "$@" >$T/log 2>&1; then print "PASS  $n  $((SECONDS-t)) s"; tail -1 $T/log | sed 's/^/      /'
         else print "FAIL  $n"; tail -${LINES_SHOWN:-30} $T/log | sed 's/^/      /'; fail+=$n; fi }
export PYTHONPATH=$BASE/src HEATVOL_ROOT=$T/root MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
mkdir -p $T/root; for d in data results runs; do [[ -d $BASE/$d ]] && cp -cR $BASE/$d $T/root/; done
step "syntax" $PY -c "import ast,pathlib; [ast.parse(p.read_text(), str(p)) for d in ('app','scripts','src','tests') for p in pathlib.Path(d).rglob('*.py')]"
step "tests, one part per lane" $PY scripts/test_lanes.py
[[ -d $T/root/results/twobox/wind ]] && step "web export, two boxes" $PY -m heatvol.webexport twobox
if [[ -s $REPO/.env ]]; then step "key scan" $PY $REPO/scripts/keyscan.py $BASE; else print "SKIP  key scan, no .env to compare with"; fi
if (( $+commands[gitleaks] )); then step "gitleaks" gitleaks dir --no-banner --no-color --redact $T/share; else print "SKIP  gitleaks, not installed"; fi
(( ${#fail} )) && { print "failed: ${(j:, :)fail}"; exit 1 }
print "all green"
