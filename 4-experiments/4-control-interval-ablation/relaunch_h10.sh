#!/bin/bash
# # relaunch_h10.sh
#
# ## Purpose
# Restart the coarse-control experiment using its existing progress.
#
# ## Connections
# Consults `alive_h10.sh` and relaunches the original hold-10 supervisor
# or driver.
#
# ## Expected result
# A background run that can resume, or a message that it is already
# active.
#
# ## Invocation notes
# ```bash
# ./relaunch_h10.sh
# ```
#

# relaunch_h10.sh -- the one command to restart the hold=10 ablation after a
# reboot. Idempotent: a no-op if it is already running, because the guard is a
# process check over /proc and not an inherited flock (an orphaned flock on an
# inherited descriptor blocks every later launch, invisibly).
#
#   cd .../wifi6-twt-online/hold10 && ./relaunch_h10.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HERE/logs"
log() { echo "$(date '+%F %T') [relaunch-h10] $*" | tee -a "$HERE/logs/relaunch.log"; }

if "$HERE/alive_h10.sh" --quiet; then
  log "ALREADY RUNNING -- nothing to do"
  "$HERE/alive_h10.sh" | sed 's/^/  /'
  exit 0
fi
if [ -f "$HERE/results/HOLD10_DONE" ]; then
  log "HOLD10_DONE -- the ablation is finished. Remove it to re-run."
  exit 0
fi
if [ -f "$HERE/results/HOLD10_FAILED" ]; then
  log "clearing HOLD10_FAILED: $(cat "$HERE/results/HOLD10_FAILED")"
  rm -f "$HERE/results/HOLD10_FAILED"
fi
log "handing over to run_hold10.sh"
exec setsid nohup "$HERE/run_hold10.sh" >> "$HERE/logs/hold10_stdout.log" 2>&1
