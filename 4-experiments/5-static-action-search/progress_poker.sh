#!/bin/bash
# # progress_poker.sh
#
# ## Purpose
# Keep the static search progress marker current when new episodes finish.
#
# ## Connections
# Reads the growing output from `run_bandit.sh` so `watch_bandit.sh` can
# distinguish work from a stall.
#
# ## Expected result
# An updated progress marker and a monitoring log.
#
# ## Invocation notes
# ```bash
# nohup ./progress_poker.sh > logs/poker.log 2>&1 &
# ```
#

# progress_poker.sh -- write results/progress.txt at EPISODE cadence.
#
# WHY THIS EXISTS. run_bandit.sh writes progress.txt only at the end of a
# retry PASS (after `wait`). R1's pass is 380 episodes ~ 3 h, but the watchdog's
# stall threshold is 5400 s (90 min), so the progress signal was GUARANTEED to
# look frozen mid-pass and the watchdog was guaranteed to kill a healthy driver.
# It did exactly that at 2026-12-04 15:06 ("STALLED at 'episodes=5' for 5401s")
# while 290 episodes had in fact completed in that window. The checkpoint
# cadence was coarser than the stall threshold -- the same defect class as the
# 2,560-decision first checkpoint that relivelocked the online grid.
#
# WHY A SEPARATE FILE AND NOT A FIX IN PLACE. bash reads a script incrementally
# by byte offset. Editing run_bandit.sh or watch_bandit.sh while either is
# executing shifts the offsets under the running interpreter, which resumes
# mid-token. Both are running right now, so neither can be touched until the
# run ends. This process is additive and touches nothing that is executing.
#
# IT DOES NOT WEAKEN THE WATCHDOG. What it publishes is the count of COMPLETED
# episodes on disk. On a real hang that count stops changing, the same value
# keeps being written, the watchdog's value-changed test still fails, and it
# still fires after STALL seconds. Only the cadence changes: 60 s, not 3 h.
#
# After a reboot, from this directory:
#     setsid nohup ./progress_poker.sh >> logs/poker.nohup 2>&1 &
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="$HERE/logs/poker.log"
PROG="$HERE/results/progress.txt"
EVDIR="$HERE/results/evals"
PERIOD="${PERIOD:-60}"

mkdir -p "$HERE/logs" "$HERE/results"
log(){ echo "$(date '+%F %T') [poker] $*" | tee -a "$LOG"; }

# Single instance: match argv[1]'s basename and confirm the cwd. `pgrep -x bash`
# never lists a script with a shebang, and `pgrep -f` counts any subshell whose
# command line merely mentions the file.
me=$$
for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
  [ "$p" = "$me" ] && continue
  [ -r "/proc/$p/cmdline" ] || continue
  a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
  case "$(basename "$a1" 2>/dev/null)" in progress_poker.sh) ;; *) continue ;; esac
  if [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ]; then
    log "another poker is already running (pid $p) -- exiting"; exit 0
  fi
done

log "poking progress.txt every ${PERIOD}s (episode cadence, not pass cadence)"
last=-1
while true; do
  [ -f "$HERE/results/BANDIT_DONE" ]   && { log "BANDIT_DONE -- exiting";   exit 0; }
  [ -f "$HERE/results/BANDIT_FAILED" ] && { log "BANDIT_FAILED -- exiting"; exit 1; }
  n=$(ls "$EVDIR" 2>/dev/null | grep -c '^a[0-9]*_w[0-9]*\.json$')
  # Atomic: the driver also writes this file with `>`, and the watchdog reads
  # it on its own clock. A rename means no reader ever sees a half-written line.
  printf '%s episodes=%s\n' "$(date '+%F %T')" "$n" > "$PROG.poke.$$"
  mv -f "$PROG.poke.$$" "$PROG"
  if [ "$n" != "$last" ]; then log "episodes=$n"; last="$n"; fi
  sleep "$PERIOD"
done
