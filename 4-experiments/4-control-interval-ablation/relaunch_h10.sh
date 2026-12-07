#!/bin/bash
# ---------------------------------------------------------------------------
# # relaunch_h10.sh
#
# **What it is:** the one command to restart this arm after a reboot. Safe
# to run twice.
#
# ## Why this file exists
#
# Idempotent because the guard is a process check rather than a lock file.
# A lock held on a descriptor inherited by an orphaned child blocks every
# later launch without any visible sign of why.
#
# ## What it reads, and what it writes
#
# - **Reads** `results/HOLD10_DONE`.
# - **Writes** `logs/hold10_stdout.log`.
# - **Restarts** `run_hold10.sh` if it is gone and the arm is unfinished.
#
# ## How to run it
#
# ```bash
# ./relaunch_h10.sh
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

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
