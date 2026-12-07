#!/bin/bash
# ---------------------------------------------------------------------------
# # pipeline_alive.sh
#
# **What it is:** answers one question -- is anything currently driving the
# pipeline? -- and exits 0 for yes, 1 for no.
#
# ## Why this file exists
#
# Every relaunch script needs this check, otherwise a second launch can
# start a duplicate run on top of a healthy one and corrupt its
# bookkeeping.
#
# It identifies the driver by looking at the actual process table, matching
# the program and its first argument and the directory it was started from.
# An earlier version matched a substring of the command line, which counted
# an unrelated shell that merely mentioned the filename, and a version
# before that used `pgrep -x bash`, which never matches a script with a
# shebang at all.
#
# ## What it reads, and what it writes
#
# - **Reads** the process table, matching against the exact paths of the five
#   pipeline scripts.
# - **Writes** nothing. It prints what is running; `--quiet` makes it answer
#   with its exit status alone.
# - **Used by** `run_ppo_first.sh` and `relaunch.sh` before they start anything.
#
# The matching is deliberately strict -- executable, first argument, absolute
# path -- because a loose `pgrep -f` once counted a `bash -c` that merely
# *mentioned* a filename as three separate running jobs, and a watcher whose
# own command line contained a script's name counted itself.
#
# ## How to run it
#
# ```bash
# ./pipeline_alive.sh            # print a verdict and exit with it
# ./pipeline_alive.sh --quiet    # exit status only
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# =============================================================================
# pipeline_alive.sh -- is the online pipeline already being driven?
# =============================================================================
#   exit 0  something is DRIVING it  -> a relaunch must do nothing
#   exit 1  nothing is driving it    -> a relaunch is correct
#
#   ./pipeline_alive.sh            report, then exit with that status
#   ./pipeline_alive.sh --quiet    status only
#
# WHY THIS EXISTS. The documented recovery after a reboot is "run the launch
# line again", which is also what a cautious operator types when unsure whether
# the run survived. That has to be harmless. It was not:
#
#   run_ppo_first.sh does `flock -u 7` before `exec`ing run_rounds.sh, so the
#   launcher lock is FREE for ~99% of the pipeline's life. A second launch
#   sails past it, re-runs stages 1-2 and execs a SECOND driver. run_rounds.sh
#   takes no lock of its own, and its supervisor call hits
#   supervise_online.sh's `flock -n 9 || exit 0`, returning 0 INSTANTLY -- which
#   the driver reads as "the round did not complete". It retries 3x and then
#   writes results/PIPELINE_FAILED, the one file that is supposed to mean "a
#   real problem, not a blip", while the real run is perfectly healthy. Worse,
#   each attempt runs `rm -f results/runs/*/RUN_DONE`, deleting the LIVE
#   supervisor's completion markers.
#
# WHAT COUNTS AS DRIVING: the launcher, the round driver, the supervisor, the
# evaluation stage. NOT bare trainers or evaluators: those are orphans after a
# partial crash, and relaunching over them is safe and desirable -- the
# supervisor's per-cell busy check skips a cell whose trainer is alive, and
# train_online.py resumes from its own manifest. Refusing because an orphan
# exists would make a crash unrecoverable without manual cleanup.
#
# ── WHY THE MATCH IS EXACT AND NOT A SUBSTRING ──────────────────────────────
# The obvious implementation -- look for the script name anywhere in each
# /proc/*/cmdline -- was written first and MEASURED WRONG. A decoy
#
#     bash -c 'sleep 10; : run_rounds.sh supervise_online.sh eval_online.py'
#
# was counted as driver, supervisor AND evaluator simultaneously. That is the
# ruinous direction of error: after a reboot, any shell that merely MENTIONS
# these filenames -- a `tail -f`, an editor, a monitoring one-liner, the
# operator's own shell history -- would make this guard refuse a legitimate
# relaunch, and the pipeline would stay dead with a reassuring message. A false
# positive here is worse than the bug being fixed.
#
# So a process counts only if ALL THREE hold:
#   1. its /proc/<pid>/exe really is a shell or python (not tail, cat, grep);
#   2. argv[1] exists and does not begin with "-" (this is what excludes
#      `bash -c '...'`, whose argv[1] is "-c", and `tail -f x`, whose argv[1]
#      is "-f");
#   3. argv[1], resolved against the process's cwd, is EXACTLY the absolute
#      path of the component inside THIS directory.
# Verified against the live chain, whose argv is uniform:
#   /bin/bash  <HERE>/run_rounds.sh
#   venv/bin/python  <HERE>/code/train_online.py  --algo ...
#
# ── AND WHY NO PATTERN IS EVER PASSED TO A CHILD ────────────────────────────
# run_eval_stage.sh counts live evaluators by looking for `eval_online.py` in
# every /proc cmdline. Any process whose command line merely CONTAINS that
# string is counted and waited on forever -- that already cost 15 minutes of a
# finished sweep sitting idle. The match strings here live in the file, never on
# a command line: nothing is handed to pgrep, grep or sed. Do not "simplify"
# this to `pgrep -f`.
# =============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"

# component -> the exact absolute argv[1] that identifies it
DRIVER_PATHS="$HERE/run_ppo_first.sh:launcher
$HERE/relaunch.sh:relaunch
$HERE/run_rounds.sh:driver
$HERE/supervise_online.sh:supervisor
$HERE/run_eval_stage.sh:eval-stage"
WORKER_PATHS="$HERE/code/train_online.py:trainer
$HERE/code/eval_online.py:evaluator"

# self + every ancestor, as :pid:pid: -- self-exclusion alone is not enough,
# because the shell that invoked this check is an ancestor, not self.
_keep=":"; _p=$$
while [ -n "$_p" ] && [ "$_p" -gt 1 ]; do
  _keep="$_keep$_p:"
  _p=$(awk '{print $4}' "/proc/$_p/stat" 2>/dev/null) || break
  case "$_p" in ''|*[!0-9]*) break;; esac
done

found_drivers=""; found_workers=""
for q in /proc/[0-9]*; do
  pid=${q#/proc/}
  case "$_keep" in *":$pid:"*) continue;; esac

  exe=$(readlink "$q/exe" 2>/dev/null) || continue
  case "${exe##*/}" in
    bash|sh|dash|python|python3|python3.*) ;;
    *) continue;;
  esac

  cl=$( { tr '\0' '\n' < "$q/cmdline"; } 2>/dev/null ) || continue
  case "$cl" in *$'\n'*) ;; *) continue;; esac     # no argv[1] at all
  rest=${cl#*$'\n'}; a1=${rest%%$'\n'*}
  [ -z "$a1" ] && continue
  case "$a1" in -*) continue;; esac                # `bash -c`, `tail -f`, ...

  case "$a1" in
    /*) full="$a1";;
    *)  cwd=$(readlink "$q/cwd" 2>/dev/null) || continue; full="$cwd/${a1#./}";;
  esac

  while IFS=: read -r path name; do
    [ -z "$path" ] && continue
    [ "$full" = "$path" ] && found_drivers="$found_drivers $name:$pid"
  done <<< "$DRIVER_PATHS"
  while IFS=: read -r path name; do
    [ -z "$path" ] && continue
    [ "$full" = "$path" ] && found_workers="$found_workers $name:$pid"
  done <<< "$WORKER_PATHS"
done

if [ "${1:-}" != "--quiet" ]; then
  echo "drivers:${found_drivers:- none}"
  echo "workers:${found_workers:- none}"
fi
[ -n "$found_drivers" ] && exit 0
exit 1
