#!/bin/bash
# ---------------------------------------------------------------------------
# # run_hold10.sh
#
# **What it is:** re-trains all three algorithms at the coarser control
# interval the offline data was logged at -- the fairness check on the
# whole comparison.
#
# ## Why this file exists
#
# The offline dataset was recorded holding each action for ten decisions,
# while the online agents re-decide every decision. That gives the online
# side a finer interface, and if the finer interface is doing the work then
# the headline comparison is unfair.
#
# This arm removes the advantage and re-measures. The answer is
# unfavourable and the report says so: the winning agent degrades by 39
# percent and stops being competitive with the offline method.
#
# It lives in its own folder because the run directory names carry no
# interval tag. Pointing a coarse-interval run at the main results
# directory would silently overwrite the finished grid.
#
# ## What happens when it runs, step by step
#
# 1. Re-trains PPO, A2C and DQN at the coarser interval on a matched
#    decision budget.
# 2. Scores them on the same fifty evaluation worlds.
# 3. Compares against the fine-interval runs world by world, as paired
#    differences.
# 4. Checks its own claims against the report.
#
# ## What it reads, and what it writes
#
# - **Reads** `results/ROUNDS_DONE` in the main pipeline and waits for it --
#   this arm needs the GPU-free simulator to itself.
# - **Writes** `logs/supervisor.log`, `logs/eval_stage.log` and finally
#   `results/HOLD10_DONE`.
# - **Runs** `supervise_h10.sh`, then `run_eval_h10.sh`, then
#   `compare_h1_h10.py`.
#
# This arm re-trains all three algorithms at the coarser control interval the
# offline data was logged at. It is the check on whether the headline survives
# the interface the comparison is supposed to share -- and the answer is that
# it does not, which the report says.
#
# ## How to run it
#
# ```bash
# ./run_hold10.sh
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# run_hold10.sh -- the hold=10 ablation, start to finished report, unattended.
#
# WHY THIS LIVES IN ITS OWN FOLDER
# The run directory name carries no hold tag:
#     jobdir(){ echo "$RUNS/${1}_${2}_s${3}"; }
# and the main scripts hardcode RUNS="$HERE/results/runs" with no env override.
# Pointing a hold=10 run at that root would overwrite the model.zip and
# manifest.json of the finished 60-cell hold=1 grid -- silently, because the
# filenames are identical. So hold10/ keeps its own stage scripts, its own
# results root, its own logs and its own locks. $BASE is used for exactly two
# things, venv/ and code/, and the Python workers are the UNMODIFIED originals
# (they already take --hold and --outdir). Nothing in the parent is edited.
#
# WHAT IT MEASURES
# Eq.(1) only, 3 algos x 3 seeds = 9 cells, hold=10, matched on DECISIONS
# (3,328) because that is the budget axis every arm in the paper is matched on.
#
# THE CONFOUND, STATED UP FRONT
# At a matched decision budget, hold=10 also means 10x fewer gradient updates
# (333 vs 3,328). So a degradation here CANNOT be attributed to the hold alone
# -- it is "the hold, or the update count, or both". A null result is the
# strong one: it would say the hold does not matter. Anything else needs the
# matched-update arm (33,280 decisions, ~71 h) to disambiguate, which is not
# run here. The report says this too; do not let it get lost.
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
BASE="$(cd "$HERE/.." && pwd)"
PY="$BASE/venv/bin/python"
LOG="$HERE/logs/hold10.log"       # log() writes here; the launcher redirects stdout to hold10_stdout.log so lines are not doubled
mkdir -p "$HERE/logs" "$HERE/results/tables" "$HERE/run"

log() { echo "$(date '+%F %T') [h10] $*" >> "$LOG"; }
fatal() { log "REFUSING: $*"; exit 1; }

# ---------------------------------------------------------------- 1. guard
# A process check, not a lock: a flock on an inherited descriptor survives in
# grandchildren, so an orphan can hold it forever and block every relaunch.
if [ -x "$HERE/alive_h10.sh" ] && "$HERE/alive_h10.sh" --quiet; then
  log "ALREADY RUNNING -- refusing to start a second hold=10 driver."
  "$HERE/alive_h10.sh" | sed 's/^/  /' | tee -a "$LOG"
  exit 0
fi

if [ -f "$HERE/results/HOLD10_DONE" ]; then
  log "HOLD10_DONE exists -- nothing to do. Remove it to re-run."
  exit 0
fi
rm -f "$HERE/results/HOLD10_FAILED"

# ------------------------------------------------- 2. wait for the main grid
# Two conditions, both required: the main plan finished (ROUNDS_DONE) AND its
# chain is gone. ROUNDS_DONE alone is not enough -- the driver touches it and
# then still has work to unwind, and starting now would put 8 trainers on an
# 8-core box. Chain-gone alone is not enough either: it is also what a reboot
# looks like, and the right response to that is to relaunch the MAIN pipeline,
# not to start the ablation on top of an unfinished grid.
log "waiting for the main pipeline to finish (ROUNDS_DONE + chain gone)"
waited=0
while :; do
  done_marker=0; chain_up=0
  [ -f "$BASE/results/ROUNDS_DONE" ] && done_marker=1
  "$BASE/pipeline_alive.sh" --quiet 2>/dev/null && chain_up=1
  if [ "$done_marker" = 1 ] && [ "$chain_up" = 0 ]; then
    log "main pipeline complete and idle -- starting"
    break
  fi
  if [ $((waited % 30)) -eq 0 ]; then
    log "  still waiting: ROUNDS_DONE=$done_marker chain_up=$chain_up" \
        "json=$(ls "$BASE"/results/runs/*/eval_h1_s*.json 2>/dev/null | wc -l)/3000"
  fi
  waited=$((waited + 1))
  [ "$waited" -gt 2880 ] && fatal "waited 48h for the main pipeline; giving up"
  sleep 60
done

# ------------------------------------------------------------ 3. pre-flight
[ -x "$PY" ] || fatal "no interpreter at $PY"
"$PY" -c 'import stable_baselines3' 2>/dev/null || fatal "stable_baselines3 not importable"
for f in "$HERE/supervise_h10.sh" "$HERE/run_eval_h10.sh" \
         "$HERE/check_claims_h10.py" "$BASE/code/train_online.py" \
         "$BASE/code/eval_online.py" "$BASE/code/aggregate_all.py"; do
  [ -f "$f" ] || fatal "missing $f"
done
free_mb=$(df -Pm "$HERE" | awk 'NR==2{print $4}')
[ "${free_mb:-0}" -ge 2048 ] || fatal "only ${free_mb}MB free, need 2048"
log "pre-flight ok (disk ${free_mb}MB free)"

# Stale segments from the main pipeline's last workers would be inherited as
# live by ours. Safe now: we only get here once the main chain is gone.
rm -f /dev/shm/on* /dev/shm/ev* 2>/dev/null
log "cleared stale /dev/shm segments"

# ------------------------------------------------------------- 4. the plan
export ALGOS="ppo a2c dqn"
export REWARDS="eq1"
export SEEDS="42 43 44"
export TARGET=3328          # DECISIONS, matched to every other arm
export HOLD=10
export K=4
export NO_BUILD=1
export STALL_MIN=90         # one hold=10 step spends 10 decisions; be patient
export MAX_PASSES=500
log "plan: $ALGOS x $REWARDS x $SEEDS  target=$TARGET decisions  hold=$HOLD K=$K"

# ------------------------------------------------------------- 5. training
ok=0
for attempt in 1 2 3; do
  log "--- training attempt $attempt ---"
  rm -f "$HERE"/results/runs/*/RUN_DONE 2>/dev/null
  "$HERE/supervise_h10.sh" >> "$HERE/logs/supervisor.log" 2>&1
  rc=$?
  if [ -f "$HERE/results/ONLINE_STAGE_DONE" ]; then
    log "training complete (supervisor rc=$rc)"; ok=1; break
  fi
  log "training attempt $attempt did not complete (rc=$rc)"
done
[ "$ok" = 1 ] || { echo "training never completed" > "$HERE/results/HOLD10_FAILED"; fatal "training never completed"; }

# ----------------------------------------------------------- 6. evaluation
export HOLD_TAG=h10
export EVAL_HOLD=10
export EVAL_MIN_DEC=3328
export EVAL_K=4
export EVAL_MAX_DRY_MIN=180
log "--- evaluating at hold=$EVAL_HOLD, tag=$HOLD_TAG ---"
"$HERE/run_eval_h10.sh" >> "$HERE/logs/eval_stage.log" 2>&1
rc=$?
nev=$(ls "$HERE"/results/runs/*/eval_h10_s*.json 2>/dev/null | wc -l)
log "evaluation returned rc=$rc with $nev/450 episodes"
if [ "$nev" -lt 450 ]; then
  echo "evaluation incomplete: $nev/450" > "$HERE/results/HOLD10_FAILED"
  fatal "evaluation incomplete ($nev/450)"
fi

# ------------------------------------------------- 7. table, gates, report
T="$HERE/results/tables/table_h10_eq1_3328.json"
log "--- building $T ---"
"$PY" "$BASE/code/aggregate_all.py" \
      --online-runs "$HERE/results/runs" \
      --hold-tag h10 --out "$T" >> "$LOG" 2>&1 \
  || { echo "aggregate failed" > "$HERE/results/HOLD10_FAILED"; fatal "aggregate_all.py failed"; }

log "--- gates ---"
if ! "$PY" "$HERE/check_claims_h10.py" --target 3328 >> "$LOG" 2>&1; then
  "$PY" "$HERE/check_claims_h10.py" --target 3328 | tail -20 | tee -a "$LOG"
  echo "gates failed" > "$HERE/results/HOLD10_FAILED"
  fatal "gates failed -- the ablation is NOT reportable"
fi
log "all gates passed"

if [ -f "$HERE/compare_h1_h10.py" ]; then
  log "--- report ---"
  "$PY" "$HERE/compare_h1_h10.py" --out "$HERE/results/report_hold10.md" \
      >> "$LOG" 2>&1 && log "wrote results/report_hold10.md"
fi

touch "$HERE/results/HOLD10_DONE"
log "=== HOLD=10 ABLATION COMPLETE: $T ==="
