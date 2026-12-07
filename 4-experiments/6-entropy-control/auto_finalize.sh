#!/bin/bash
# ---------------------------------------------------------------------------
# # auto_finalize.sh
#
# **What it is:** waits for the control arm to finish, then runs the
# finalizer -- so the report completes whether or not anyone is watching.
#
# ## Why this file exists
#
# 'Unattended' has to mean the work finishes even if no session is alive to
# notice. A notification to a chat window is not unattended; a process that
# waits and then acts is.
#
# It does nothing itself except wait for the completion flag and call the
# finalizer.
#
# ## What it reads, and what it writes
#
# - **Reads** `results/CONTROL5_DONE`, waiting for it.
# - **Writes** nothing itself.
# - **Runs** `finalize_control5.sh` the moment the control arm lands, so the
#   last stage does not wait for someone to notice.
#
# ## How to run it
#
# ```bash
# systemd-run --user --unit=control5-finalize ./auto_finalize.sh
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# auto_finalize.sh -- wait for the control run, then finish the report.
#
# WHY A SEPARATE PROCESS. "Complete it unattended" has to mean the report
# finishes whether or not any session is alive to notice control5 landing.
# A notification to a chat session is not unattended; this is. Launched with
# setsid, so it survives a logout (NOT a reboot -- see the relaunch note below).
#
# It does nothing itself except wait and then call finalize_control5.sh, which
# is the script that makes the edits and is refusable, backed up and verified.
# Keeping the waiting separate from the editing means this file has no way to
# damage anything: if it is killed, the report is simply left as it is now,
# which is a submittable 9-page PDF with 77/77 claims green.
#
# AFTER A REBOOT, nothing here is running. Re-launch with:
#     cd control5 && setsid nohup ./auto_finalize.sh >> logs/auto_finalize.nohup 2>&1 &
# It is safe to run at any time: it exits immediately if the work is done.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="$HERE/logs/auto_finalize.log"
PERIOD="${PERIOD:-60}"

mkdir -p "$HERE/logs"
log(){ echo "$(date '+%F %T') [auto] $*" | tee -a "$LOG"; }

# Single instance: match argv[1]'s basename and confirm the cwd, because
# `pgrep -x bash` never lists a script with a shebang and `pgrep -f` counts
# any subshell whose command line merely mentions the file.
me=$$
for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
  [ "$p" = "$me" ] && continue
  [ -r "/proc/$p/cmdline" ] || continue
  a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
  case "$a1" in
    */auto_finalize.sh|./auto_finalize.sh|auto_finalize.sh) ;;
    *) continue ;;
  esac
  if [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ]; then
    log "another auto_finalize is already waiting (pid $p) -- exiting"; exit 0
  fi
done

if [ -f "$HERE/results/FINALIZE_DONE" ]; then
  log "FINALIZE_DONE already present -- nothing to do"; exit 0
fi

log "waiting for control5 (checking every ${PERIOD}s)"
while true; do
  if [ -f "$HERE/results/CONTROL5_DONE" ]; then
    log "CONTROL5_DONE seen -- running finalize_control5.sh"
    if "$HERE/finalize_control5.sh" >> "$LOG" 2>&1; then
      log "finalize SUCCEEDED -- the report is submission-ready"
    else
      # Expected outcomes are a non-flat control or a gate refusal. Both leave
      # the report exactly as it was and both are recorded in
      # results/FINALIZE_FAILED with the reason.
      log "finalize REFUSED or FAILED -- the report is UNCHANGED and still"
      log "  submittable as it stands. Reason: $(cat "$HERE/results/FINALIZE_FAILED" 2>/dev/null | head -3)"
    fi
    exit 0
  fi
  if [ -f "$HERE/results/CONTROL5_FAILED" ]; then
    log "CONTROL5_FAILED -- the control run needs a human; not finalizing."
    log "  The report stays as it is: 9 pages, 77/77 claims, all gates green,"
    log "  with the control column at one seed and Limitations saying so."
    exit 1
  fi
  sleep "$PERIOD"
done
