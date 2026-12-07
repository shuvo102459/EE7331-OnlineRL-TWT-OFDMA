#!/bin/bash
# ---------------------------------------------------------------------------
# # run_budget.sh
#
# **What it is:** tests whether the winning agent stopped improving because
# it ran out of budget or because it ran out of curiosity.
#
# ## Why this file exists
#
# The learning-curve run left a diagnostic behind: A2C's policy entropy had
# fallen to 0.086 of a possible 6.633, meaning more than 99 percent of its
# probability was on a single action out of 760. PPO's, by contrast, had
# barely moved from uniform -- it never committed to anything.
#
# That suggests a test. If the agent has collapsed onto one action it
# cannot use more data, so quadrupling the budget should change nothing,
# and only widening the exploration bonus should help. This arm runs both:
# the same algorithm at four times the budget, once with the published
# bonus and once with it raised tenfold.
#
# The answer turned out to be half right, and the half that failed is the
# more interesting one -- see Section IV-D of the report.
#
# ## What happens when it runs, step by step
#
# 1. Trains A2C at four times the budget with the published entropy bonus --
#    the control.
# 2. Trains A2C at four times the budget with the bonus raised tenfold --
#    the treatment.
# 3. Trains PPO at four times the budget, to check it is not simply short of
#    data.
# 4. Scores every snapshot on the fifty evaluation worlds and summarises the
#    grid.
#
# ## What it reads, and what it writes
#
# - **Reads** `RUN_DONE` and `progress.txt` per cell.
# - **Writes** per-run logs, then `results/BUDGET_DONE` (or `BUDGET_FAILED`).
# - **Runs** `train_budget.py` per cell, then `summarize_budget.py`.
#
# ## How to run it
#
# ```bash
# ./run_budget.sh
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# run_budget.sh -- the 4x-budget / entropy-coefficient experiment.
#
# WHAT IT TESTS. The finished curves run left TensorBoard logs showing A2C's
# policy entropy at 0.086 nats of a possible 6.633 (~99.3% of the probability
# on one action of 760) and PPO's at 6.569 (never left uniform). So:
#   * a2c_ent001 at 4x budget  -- does the collapse simply recur? (control)
#   * a2c_ent010 at 4x budget  -- does a 10x entropy bonus prevent it?
#   * ppo_ent001 at 4x budget  -- does PPO move at all, given more decisions?
#   * dqn        at 4x budget  -- the third algorithm, unchanged.
#
# ISOLATION. Writes ONLY under budget/results. The published curves run, the
# 17-scenario comparison, the figures and report/report.pdf are read-only from
# here; nothing in this pipeline opens them for writing. The presentation can
# be given off the existing PDF while this runs.
#
# NEVER EDIT THIS FILE WHILE IT RUNS -- bash reads a script lazily, so an edit
# is executed from the new bytes at the old offset. Edit a copy, swap it in
# when no driver is running.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$HERE")"
PY="$BASE/venv/bin/python"
RUNS="$HERE/results/runs"
LOG="$HERE/logs/budget.log"

TARGET="${TARGET:-13312}"                                    # 4 x 3,328
SNAPS="${SNAPS:-832,1664,2496,3328,4992,6656,8320,9984,11648}"
EVAL_AT="${EVAL_AT:-1664,3328,6656,9984}"                    # + the final one
EVAL_LO="${EVAL_LO:-90000}"
EVAL_HI="${EVAL_HI:-90049}"
SEED="${SEED:-42}"
KTRAIN="${KTRAIN:-4}"     # 4 cells on 8 cores; 3-way measured zero contention
KEVAL="${KEVAL:-4}"       # 4-way saturates the box; measured, do not raise
TRIES="${TRIES:-6}"       # retries are cheap now: the trainer resumes

# cell-dir:algo:ent_coef   ("-" = the published value, left untouched)
CELLS="${CELLS:-a2c_ent001:a2c:- a2c_ent010:a2c:0.10 ppo_ent001:ppo:- dqn_stock:dqn:-}"

mkdir -p "$RUNS" "$HERE/logs" "$HERE/results"

log(){ echo "$(date '+%F %T') [budget] $*" | tee -a "$LOG"; }
fatal(){ log "FATAL: $*"; exit 1; }

if [ -f "$HERE/results/BUDGET_DONE" ]; then
  log "BUDGET_DONE exists -- nothing to do. Remove it to re-run."; exit 0
fi
rm -f "$HERE/results/BUDGET_FAILED"

# ---- single-instance guard -------------------------------------------------
# A /proc scan, not pgrep and not a flock. `pgrep -x bash` never lists a script
# with a shebang (its comm is the script name); `pgrep -f` counts the pgrep
# itself and any subshell whose command line merely mentions the file; and a
# flock on an inherited fd outlives the process that took it, so it says
# nothing about whether the driver is alive. Match argv[1]'s basename and
# confirm the cwd, so a copy run from elsewhere is not mistaken for this one.
me=$$
for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
  [ "$p" = "$me" ] && continue
  [ -r "/proc/$p/cmdline" ] || continue
  a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
  case "$a1" in
    */run_budget.sh|./run_budget.sh|run_budget.sh) ;;
    *) continue ;;
  esac
  if [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ]; then
    log "another driver is already running (pid $p) -- exiting"; exit 0
  fi
done

[ -x "$PY" ] || fatal "no interpreter at $PY"

log "=== STAGE 1: training, $KTRAIN cells in parallel, target=$TARGET dec ==="
log "cells: $CELLS"

train_one(){
  local spec="$1" w="$2"
  local dir="${spec%%:*}" rest="${spec#*:}"
  local algo="${rest%%:*}" ent="${rest#*:}"
  local d="$RUNS/${dir}_s${SEED}"
  mkdir -p "$d"
  if [ -f "$d/RUN_DONE" ]; then log "  $dir: already trained -- skip"; return 0; fi
  local entarg=""
  [ "$ent" != "-" ] && entarg="--ent-coef $ent"
  local t=1
  while [ "$t" -le "$TRIES" ]; do
    local seen=0
    [ -f "$d/progress.txt" ] && seen=$(cat "$d/progress.txt" 2>/dev/null || echo 0)
    log "  $dir: attempt $t/$TRIES (resuming from $seen decisions)"
    # shellcheck disable=SC2086
    "$PY" "$HERE/train_budget.py" --algo "$algo" --seed "$SEED" \
        --outdir "$d" --target-decisions "$TARGET" --snaps "$SNAPS" \
        --worker "$w" --no-build $entarg >> "$d/stdout.log" 2>&1
    if [ -f "$d/RUN_DONE" ]; then log "  $dir: TRAINED"; return 0; fi
    log "  $dir: attempt $t ended without RUN_DONE"
    t=$((t+1))
  done
  log "  $dir: GAVE UP after $TRIES attempts"
  return 1
}

w=0
for spec in $CELLS; do
  while [ "$(jobs -rp | wc -l)" -ge "$KTRAIN" ]; do sleep 5; done
  train_one "$spec" "$w" &
  w=$((w+1))
done
wait

ok=1
for spec in $CELLS; do
  dir="${spec%%:*}"
  [ -f "$RUNS/${dir}_s${SEED}/RUN_DONE" ] || { log "$dir did not finish"; ok=0; }
done
if [ "$ok" != 1 ]; then
  echo "training incomplete" > "$HERE/results/BUDGET_FAILED"
  fatal "training incomplete -- not proceeding to evaluation"
fi
touch "$HERE/results/TRAIN_DONE"
log "=== STAGE 1 COMPLETE ==="

# The entropy answer needs no evaluation at all -- it is in the TensorBoard
# scalars. Written now so the question is answered even if stage 2 is still
# running, or never runs.
"$PY" "$HERE/summarize_budget.py" --out "$HERE/results/entropy_summary.json" \
  >> "$LOG" 2>&1 && log "wrote results/entropy_summary.json" \
  || log "WARNING: summarize_budget.py failed after training"

log "=== STAGE 2: evaluating selected snapshots on seeds $EVAL_LO-$EVAL_HI ==="
# One process per (snapshot, seed): a second Experiment in the same process
# raises boost::interprocess_exception. Resumable -- an existing json is
# skipped, so a kill costs at most the handful of episodes then in flight.
jobs_run=0
for spec in $CELLS; do
  dir="${spec%%:*}" rest="${spec#*:}" ; algo="${rest%%:*}"
  d="$RUNS/${dir}_s${SEED}"
  [ -f "$d/snapshots.json" ] || { log "  $dir: no snapshots.json"; continue; }
  # Which snapshots to score: the chosen decision counts, plus whichever one
  # the trainer marked final (its exact count lands on an episode boundary and
  # so differs per cell -- it cannot be hard-coded).
  tags=$("$PY" - "$d/snapshots.json" "$EVAL_AT" <<'PY'
import json, sys
want = {int(x) for x in sys.argv[2].split(",") if x.strip()}
for s in json.load(open(sys.argv[1])):
    if int(s["decisions"]) in want or s.get("why") == "final":
        print(s["tag"], s["path"])
PY
)
  while read -r tag path; do
    [ -n "$tag" ] || continue
    [ -f "$path" ] || { log "  $dir/$tag: weights missing -- skipped"; continue; }
    for s in $(seq "$EVAL_LO" "$EVAL_HI"); do
      out="$d/eval_${tag}_s${s}.json"
      [ -f "$out" ] && continue
      while [ "$(jobs -rp | wc -l)" -ge "$KEVAL" ]; do sleep 2; done
      "$PY" "$BASE/code/eval_online.py" --model "$path" --algo "$algo" \
          --outdir "$d" --seed "$s" --hold 1 --tag "$tag" --no-build \
          >> "$d/eval.log" 2>&1 &
      jobs_run=$((jobs_run+1))
      if [ $((jobs_run % 50)) -eq 0 ]; then
        log "  launched $jobs_run evaluations so far (latest $dir/$tag/s$s)"
      fi
    done
  done <<< "$tags"
done
wait
log "=== STAGE 2 COMPLETE: launched $jobs_run evaluation processes ==="

nev=$(ls "$RUNS"/*/eval_ck*_s*.json 2>/dev/null | wc -l)
log "evaluation json on disk: $nev"
touch "$HERE/results/EVAL_DONE"

log "=== STAGE 3: summary ==="
if "$PY" "$HERE/summarize_budget.py" --out "$HERE/results/budget_summary.json" \
     --scores >> "$LOG" 2>&1; then
  log "wrote results/budget_summary.json"
else
  echo "summary failed" > "$HERE/results/BUDGET_FAILED"
  fatal "summarize_budget.py failed -- results are NOT reportable"
fi

touch "$HERE/results/BUDGET_DONE"
log "=== BUDGET RUN COMPLETE ==="
