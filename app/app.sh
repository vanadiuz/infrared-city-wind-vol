#!/bin/zsh
# usage: app.sh start | stop | status | export [case ...]       serves http://127.0.0.1:8042
# status exit codes: 0 all current, 1 stale or missing data, 3 down. HEATVOL_PORT is for tests.
set -uo pipefail
HERE=${0:A:h}; REPO=${HERE:h}
export HEATVOL_ROOT=${HEATVOL_ROOT:-$REPO} HEATVOL_PORT=${HEATVOL_PORT:-8042} PYTHONPATH=$REPO/src
PY=$REPO/.venv/bin/python; URL=http://127.0.0.1:$HEATVOL_PORT
RUN=$HEATVOL_ROOT/results/web; PIDF=$RUN/.app-$HEATVOL_PORT.pid; LOG=$RUN/.app-$HEATVOL_PORT.log

ours() { [[ -s $PIDF ]] && [[ "$(ps -p "$(<$PIDF)" -o command= 2>/dev/null)" == *"$HERE/server.py"* ]] }   # never kill a recycled pid

start() {
  mkdir -p $RUN
  if ours; then print "already running: $URL (pid $(<$PIDF))"; return 0; fi
  local other=$(lsof -nP -tiTCP:$HEATVOL_PORT -sTCP:LISTEN 2>/dev/null | head -1)
  if [[ -n $other ]]; then
    print -u2 "port $HEATVOL_PORT is busy: pid $other, $(ps -p $other -o command=). Not touched. Stop it, then start again."; return 1
  fi
  # env -i: the server never sees a key, whatever its name
  env -i PATH=$PATH HOME=$HOME PYTHONPATH=$PYTHONPATH HEATVOL_ROOT=$HEATVOL_ROOT HEATVOL_PORT=$HEATVOL_PORT \
    nohup $PY $HERE/server.py >$LOG 2>&1 </dev/null &
  print $! >$PIDF; disown
  for i in {1..100}; do
    if ! ours && (( i > 5 )); then print -u2 "server died:"; tail -5 $LOG >&2; rm -f $PIDF; return 1; fi
    if curl -sf -m 2 $URL/health >/dev/null; then print "up: $URL (pid $(<$PIDF))"; status; return 0; fi
    sleep .1
  done
  print -u2 "no answer after 10 s, see $LOG"; stop; return 1
}
stop() {
  if ! ours; then print "not running"; rm -f $PIDF; return 0; fi
  local p=$(<$PIDF); kill $p
  for i in {1..50}; do kill -0 $p 2>/dev/null || break; sleep .1; done
  kill -0 $p 2>/dev/null && kill -9 $p
  rm -f $PIDF; print "stopped"
}
status() {
  if ! ours; then print "down"; return 3; fi
  curl -s -m 20 $URL/api/status | $PY -c 'import json,sys
s=json.load(sys.stdin); print("data:", "ok" if s["ok"] else "NOT OK", "" if s["viewer"] else "(viewer page missing)")
for c,v in s["cases"].items(): print("  %-8s %s heat=%s " % (c, v["directions"], v["has_heat"]), "STALE "+"; ".join(v["stale_why"]) if v["stale"] else "MISSING "+", ".join(v["missing"]) if v["missing"] else "current")
if s["not_exported"]: print("  not exported:", ", ".join(s["not_exported"]))
sys.exit(not s["ok"])'
}
case ${1:-} in
  start) start;; stop) stop;; status) status;; export) shift; $PY -m heatvol.webexport "$@";;
  *) print -u2 "usage: app.sh start|stop|status|export [case ...]"; exit 2;;
esac
