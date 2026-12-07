#!/bin/bash
# ---------------------------------------------------------------------------
# # progress_poker.sh
#
# **What it is:** writes the progress file once per finished episode, so
# the watchdog can tell slow work from a hang.
#
# ## Why this file exists
#
# A small file that fixes a guaranteed false alarm. The driver wrote
# progress only at the end of a round, and the first round takes about
# three hours -- but the watchdog's patience is ninety minutes. The
# progress signal was therefore certain to look frozen mid-round, and the
# watchdog was certain to kill a perfectly healthy run. It did exactly
# that, reporting a stall while 290 episodes had in fact completed during
# the window.
#
# It was added as a separate file rather than folded into the driver
# because bash reads a running script from disk as it executes, so editing
# a live script corrupts the run.
#
# The general lesson: a progress signal has to be written more often than
# its consumer's patience, and it must be counted in the unit the consumer
# measures.
#
# ## What it reads, and what it writes
#
# - **Reads** the count of evaluation files in `results/evals/`.
# - **Writes** nothing; it nudges the driver when the count stops moving and
#   exits on `BANDIT_DONE`.
#
# Counting *files* rather than checking for a live process is the point: a
# stalled run still has a process.
#
# ## How to run it
#
# ```bash
# nohup ./progress_poker.sh > logs/poker.log 2>&1 &
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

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
