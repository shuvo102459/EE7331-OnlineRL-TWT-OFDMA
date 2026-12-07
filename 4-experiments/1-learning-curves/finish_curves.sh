#!/bin/bash
# ---------------------------------------------------------------------------
# # finish_curves.sh
#
# **What it is:** carries this arm across the finish line without a human
# present: waits for it to end, then builds the figures and rebuilds the
# report.
#
# ## Why this file exists
#
# Everything after the last training stage is mechanical, so it should not
# wait for someone to be awake. This waits for a completion flag, applies
# one fix that could not be applied while the run was live, copies the
# finished figures into the report folder and rebuilds the PDF.
#
# The fix had to wait because bash reads a running script from disk as it
# goes, so editing a script while it is running corrupts the run.
#
# ## What it reads, and what it writes
#
# - **Reads** `results/CURVES_DONE`, waiting for it to appear.
# - **Writes** the rebuilt report and its `build.log`.
# - **Runs** after `run_curves.sh`, re-armed by `2-training/relaunch.sh` if the
#   machine restarts before the curves finish.
#
# ## How to run it
#
# ```bash
# nohup ./finish_curves.sh > logs/finish.log 2>&1 &
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# finish_curves.sh -- carry the curves run across the finish line, unattended.
#
# Everything after the pipeline's last stage is mechanical, so it should not
# wait on a human being awake:
#   1. wait for results/CURVES_DONE (or CURVES_FAILED, or a vanished driver)
#   2. apply curves/PENDING_FIX.md, which could not be applied during the run
#      because bash reads a running script lazily
#   3. copy Fig1/Fig2 into report/ and rebuild report.pdf
#   4. re-check every claim and the page limit
#
# Writes curves/results/FINISH_LOG. Safe to run twice: each step is guarded by
# what it has already done, not by a flag.
set -u
C="$(cd "$(dirname "$0")" && pwd)"
ONLINE="$(dirname "$C")"
LOG="$C/results/FINISH_LOG"
say(){ echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

# ---- 1. wait --------------------------------------------------------------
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
say "finisher armed; waiting for the pipeline"
while :; do
  [ -f "$C/results/CURVES_DONE" ] && { say "CURVES_DONE seen"; break; }
  [ -f "$C/results/CURVES_FAILED" ] && {
      say "CURVES_FAILED: $(cat "$C/results/CURVES_FAILED")"; exit 1; }
  if ! driver_alive; then
      say "driver is gone and no marker was written -- stopping"; exit 1; fi
  sleep 120
done

# The driver writes the marker before it exits. Editing run_curves.sh while
# even one byte of it may still be read would corrupt execution, so wait for
# the process itself, not just the marker.
for _ in $(seq 1 60); do driver_alive || break; sleep 5; done
if driver_alive; then say "driver still running after the marker -- not touching the script"; fi

# ---- 2. apply the staged guard fix ----------------------------------------
if driver_alive; then
  say "SKIP guard fix (driver alive)"
elif grep -q 'pgrep -x bash' "$C/run_curves.sh"; then
  python3 - "$C/run_curves.sh" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
old = """for p in $(pgrep -x bash 2>/dev/null); do
  [ "$p" = "$me" ] && continue
  [ -r "/proc/$p/cmdline" ] || continue
  # exact argv match: argv[1] must BE this script's absolute path, so a shell
  # that merely mentions the filename is not mistaken for the driver
  a1=$(tr '\\0' '\\n' < "/proc/$p/cmdline" | sed -n '2p')
  if [ "$a1" = "$HERE/run_curves.sh" ]; then
    log "another driver is already running (pid $p) -- exiting"; exit 0
  fi"""
new = """# A script with a shebang gets comm = run_curves.sh and exe = /usr/bin/bash,
# so `pgrep -x bash` never lists the driver and this guard always fell
# through. Scan /proc instead, match argv[1]'s basename in all three
# spellings, and confirm the cwd so a copy elsewhere is not mistaken for it.
for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
  [ "$p" = "$me" ] && continue
  [ -r "/proc/$p/cmdline" ] || continue
  a1=$(tr '\\0' '\\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
  case "$a1" in
    */run_curves.sh|./run_curves.sh|run_curves.sh) ;;
    *) continue ;;
  esac
  if [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ]; then
    log "another driver is already running (pid $p) -- exiting"; exit 0
  fi"""
if old not in s:
    print("GUARD-FIX: pattern not found; left unchanged"); sys.exit(2)
open(p, "w").write(s.replace(old, new))
print("GUARD-FIX: applied")
PY
  rc=$?
  bash -n "$C/run_curves.sh" && say "guard fix applied, syntax ok (rc=$rc)" \
      || say "GUARD FIX BROKE SYNTAX -- inspect run_curves.sh"
else
  say "guard fix already applied"
fi

# ---- 3. figures into the report, rebuild ----------------------------------
say "syncing generated artefacts into report/"
"$ONLINE/comparison/sync_to_report.sh" 2>&1 | tee -a "$LOG"
cd "$ONLINE/report" || exit 1
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex > build.log 2>&1
rc=$?
pages=$(pdfinfo report.pdf 2>/dev/null | awk '/^Pages/{print $2}')
over=$(grep -c Overfull build.log)
say "report rebuilt: exit=$rc pages=$pages overfull=$over"
[ "${pages:-0}" -gt 8 ] && say "WARNING: $pages pages exceeds the 8-page limit"

# ---- 4. re-check -----------------------------------------------------------
"$ONLINE/venv/bin/python" "$ONLINE/comparison/check_report_claims.py" 2>&1 \
    | grep -v '^\[Reward\]' | tee -a "$LOG"
if [ -f "$C/check_claims_curves.py" ]; then
  "$ONLINE/venv/bin/python" "$C/check_claims_curves.py" 2>&1 \
      | grep -v '^\[Reward\]' | tail -25 | tee -a "$LOG"
fi
say "FINISHED"
