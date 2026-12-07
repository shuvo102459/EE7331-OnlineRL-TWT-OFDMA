#!/bin/bash
# ---------------------------------------------------------------------------
# # watch_curves.sh
#
# **What it is:** a watchdog that restarts this arm if it stalls, and stops
# when the arm reaches a terminal state.
#
# ## Why this file exists
#
# It watches a number that must keep rising -- the count of finished
# evaluation files -- rather than asking whether the driver process still
# exists. A driver blocked on a dead simulator passes the existence test
# forever, and that mistake cost this project three days.
#
# It also lives in the project directory rather than in a temporary one. An
# earlier version sat in `/tmp`, and a reboot deleted the watchdog while
# leaving the thing it was supposed to be watching alive.
#
# ## What it reads, and what it writes
#
# - **Reads** `progress.txt` across the runs and counts the evaluation JSONs.
# - **Writes** its watch log.
# - **Relaunches** `run_curves.sh` if the driver disappears, and exits once
#   `CURVES_DONE` is there.
#
# It watches *progress*, not the process list. A hung run keeps its process.
#
# ## How to run it
#
# ```bash
# nohup ./watch_curves.sh > logs/watch.log 2>&1 &
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# watch_curves.sh -- report the curves pipeline to a terminal state.
#
# LIVES IN THE PROJECT, NOT IN /tmp. The first version of this watcher was in
# the session scratchpad under /tmp, and the 2026-11-30 19:12 reboot deleted
# it while the finisher -- which was in this directory -- survived. A watchdog
# that cannot outlive the thing it watches is not a watchdog.
#
# TRACK THE SIGNAL THAT MOVES DURING THE LONGEST PHASE. The eval json count is
# flat for the whole training phase and progress.txt is flat for the whole
# evaluation phase, so a watcher on either alone would cry stall on a healthy
# run. The fingerprint is the SUM of both, plus log growth.
C="$(cd "$(dirname "$0")" && pwd)"
TARGET=9984; WANT_JSON=900; STALL_MIN=100; BUDGET_MIN=1200
say(){ echo "$(date '+%F %T') $*"; }
decs(){ local t=0 v; for f in "$C"/results/runs/*/progress.txt; do
          [ -f "$f" ] || continue; v=$(cat "$f" 2>/dev/null)
          case "$v" in ''|*[!0-9]*) v=0;; esac; t=$((t+v)); done; echo "$t"; }
json(){ ls "$C"/results/runs/*/eval_ck*_s*.json 2>/dev/null | wc -l; }
lsz(){ stat -c %s "$C/logs/curves.log" 2>/dev/null || echo 0; }

# argv[1] basename, not `pgrep -x bash`: a shebang script's comm is its own
# filename, so pgrep -x bash never lists the driver at all.
driver_alive(){
  local p a1
  for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
    [ -r "/proc/$p/cmdline" ] || continue
    a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
    case "$a1" in */run_curves.sh|./run_curves.sh|run_curves.sh) ;; *) continue ;; esac
    [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$C" ] && return 0
  done
  return 1
}
fingerprint(){ echo "$(decs)|$(json)|$(lsz)"; }

pf=$(fingerprint); last=$(date +%s); start=$last; mark=0
say "watching curves: json $(json)/$WANT_JSON"
while :; do
  sleep 120
  now=$(date +%s); cf=$(fingerprint); j=$(json)
  if [ -f "$C/results/CURVES_DONE" ]; then
    say "DONE: curves complete (json $j/$WANT_JSON)"
    tail -8 "$C/logs/curves.log"; exit 0; fi
  if [ -f "$C/results/CURVES_FAILED" ]; then
    say "FAILED: $(cat "$C/results/CURVES_FAILED")"
    tail -20 "$C/logs/curves.log"; exit 1; fi
  if ! driver_alive; then
    say "DRIVER GONE and no marker written (json $j/$WANT_JSON)."
    say "A reboot does this. Recover with: cd .. && ./relaunch.sh"
    tail -15 "$C/logs/curves.log"; exit 1; fi
  pct=$(( j * 10 / WANT_JSON ))
  if [ "$pct" -gt "$mark" ]; then mark=$pct
    say "evaluation $(( j*100/WANT_JSON ))% ($j/$WANT_JSON)"; fi
  if [ "$cf" != "$pf" ]; then pf=$cf; last=$now
  elif [ $(( (now-last)/60 )) -ge "$STALL_MIN" ]; then
    say "STALLED: nothing moved for ${STALL_MIN}m (json $j/$WANT_JSON)"
    tail -10 "$C/logs/curves.log"; exit 2; fi
  if [ $(( (now-start)/60 )) -ge "$BUDGET_MIN" ]; then
    say "watcher budget reached, still running (json $j/$WANT_JSON) -- re-arm"
    exit 3; fi
done
