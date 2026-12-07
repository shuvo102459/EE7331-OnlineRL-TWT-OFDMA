#!/bin/bash
# ---------------------------------------------------------------------------
# # run_curves.sh
#
# **What it is:** re-runs training with instrumentation turned on, to
# produce the learning curves and the energy-cost figure.
#
# ## Why this file exists
#
# The original grid never logged energy during training, and it overwrote
# the model file instead of saving snapshots. That means neither 'joules
# burnt while learning' nor a learning curve could be rebuilt from it
# afterwards, however the data was sliced.
#
# So this arm re-trains the three algorithms with snapshots taken at six
# points and per-episode energy recorded. It is the source of Figure 3 in
# the report, and a lesson worth stating plainly: decide what you will plot
# before you run, because some quantities cannot be recovered later.
#
# ## What happens when it runs, step by step
#
# 1. Trains PPO, A2C and DQN on seed 42, saving a snapshot at six points
#    along the budget.
# 2. Scores every snapshot on all fifty evaluation worlds.
# 3. Builds the figures and the LaTeX table from the resulting JSON.
# 4. Runs its own claim checker so the figures and the report cannot drift
#    apart.
#
# ## What it reads, and what it writes
#
# - **Reads** `RUN_DONE` and `progress.txt` markers to see what is finished,
#   and each run's `snapshots.json` to know what to evaluate.
# - **Writes** `stdout.log` and `eval.log` per run, then
#   `results/TRAIN_STAGE_DONE` and finally `results/CURVES_DONE`.
# - **Runs** `train_curves.py`, then the evaluation, then `make_figures.py`
#   and `emit_table_tex.py`.
#
# `CURVES_DONE` is the switch everything else watches. Delete it to re-run.
#
# ## How to run it
#
# ```bash
# ./run_curves.sh
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# run_curves.sh -- the instrumented re-run that produces the two MISSING figures
# from ROADMAP.md section 5, plus the missing .tex table.
#
# WHY A RE-RUN IS NEEDED AT ALL: training never logged energy, and model.zip was
# overwritten rather than snapshotted (60 model.zip, 0 checkpoints). So neither
# "joules burnt while learning" nor a J/Mb/s learning curve can be rebuilt from
# the finished grid. See curves/train_curves.py's docstring.
#
# ISOLATION IS THE FIRST REQUIREMENT. Everything here writes under curves/ only.
# The published grid (../results/runs, 60 cells / 3,000 eval_h1 json) is read for
# comparison and never written; check_claims_curves.py asserts that at the end.
#
# NEVER EDIT THIS FILE WHILE IT RUNS. bash reads a script lazily, so an edit to a
# running .sh is executed from the new bytes at the old offset. Edit a copy.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$HERE")"
PY="$BASE/venv/bin/python"
RUNS="$HERE/results/runs"
LOG="$HERE/logs/curves.log"

ALGOS="${ALGOS:-ppo a2c dqn}"
SEED="${SEED:-42}"
REWARD="${REWARD:-eq1}"
TARGET="${TARGET:-3328}"
SNAPS="${SNAPS:-640,1280,1920,2560,3200}"
EVAL_LO="${EVAL_LO:-90000}"
EVAL_HI="${EVAL_HI:-90049}"
KTRAIN="${KTRAIN:-3}"      # 3 cells, one per algorithm
KEVAL="${KEVAL:-4}"        # 4-way saturates the box; measured, do not raise
TRIES="${TRIES:-3}"

mkdir -p "$RUNS" "$HERE/logs"

log(){ echo "$(date '+%F %T') [curves] $*" | tee -a "$LOG"; }
fatal(){ log "FATAL: $*"; exit 1; }

if [ -f "$HERE/results/CURVES_DONE" ]; then
  log "CURVES_DONE exists -- nothing to do. Remove it to re-run."; exit 0
fi
rm -f "$HERE/results/CURVES_FAILED"

# ---- single-instance guard -------------------------------------------------
# A /proc check, not an inherited flock: a flock on an inherited fd survives in
# grandchildren, so a lock says nothing about whether the driver is alive.
me=$$
# A script with a shebang gets comm = run_curves.sh and exe = /usr/bin/bash,
# so `pgrep -x bash` never lists the driver and this guard always fell
# through. Scan /proc instead, match argv[1]'s basename in all three
# spellings, and confirm the cwd so a copy elsewhere is not mistaken for it.
for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
  [ "$p" = "$me" ] && continue
  [ -r "/proc/$p/cmdline" ] || continue
  a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
  case "$a1" in
    */run_curves.sh|./run_curves.sh|run_curves.sh) ;;
    *) continue ;;
  esac
  if [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ]; then
    log "another driver is already running (pid $p) -- exiting"; exit 0
  fi
done

log "=== STAGE 1: instrumented training, $KTRAIN cells in parallel ==="
log "algos=[$ALGOS] reward=$REWARD seed=$SEED target=$TARGET snaps=$SNAPS"

train_one(){
  local algo="$1" w="$2" d="$RUNS/${1}_${REWARD}_s${SEED}"
  mkdir -p "$d"
  if [ -f "$d/RUN_DONE" ]; then log "  $algo: already trained -- skip"; return 0; fi
  local t=1
  while [ "$t" -le "$TRIES" ]; do
    log "  $algo: training attempt $t/$TRIES"
    "$PY" "$HERE/train_curves.py" --algo "$algo" --reward "$REWARD" \
        --seed "$SEED" --outdir "$d" --target-decisions "$TARGET" \
        --snaps "$SNAPS" --worker "$w" --no-build >> "$d/stdout.log" 2>&1
    if [ -f "$d/RUN_DONE" ]; then log "  $algo: TRAINED"; return 0; fi
    log "  $algo: attempt $t produced no RUN_DONE"
    t=$((t+1))
  done
  log "  $algo: GAVE UP after $TRIES attempts"
  return 1
}

w=0
for algo in $ALGOS; do
  train_one "$algo" "$w" &
  w=$((w+1))
done
wait

ok=1
for algo in $ALGOS; do
  [ -f "$RUNS/${algo}_${REWARD}_s${SEED}/RUN_DONE" ] || { log "$algo did not finish"; ok=0; }
done
if [ "$ok" != 1 ]; then
  echo "training incomplete" > "$HERE/results/CURVES_FAILED"
  fatal "training incomplete -- not proceeding to evaluation"
fi
touch "$HERE/results/TRAIN_STAGE_DONE"
log "=== STAGE 1 COMPLETE ==="

log "=== STAGE 2: evaluating every snapshot on seeds $EVAL_LO-$EVAL_HI ==="
# One process per (snapshot, seed): a second Experiment in the same process
# raises boost::interprocess_exception, which is why the published evaluator is
# one-episode-per-invocation too. Resumable: an existing json is skipped.
jobs_run=0
for algo in $ALGOS; do
  d="$RUNS/${algo}_${REWARD}_s${SEED}"
  [ -f "$d/snapshots.json" ] || { log "  $algo: no snapshots.json"; continue; }
  tags=$("$PY" -c "
import json,sys
for s in json.load(open('$d/snapshots.json')): print(s['tag'], s['path'])
")
  while read -r tag path; do
    [ -n "$tag" ] || continue
    for s in $(seq "$EVAL_LO" "$EVAL_HI"); do
      out="$d/eval_${tag}_s${s}.json"
      [ -f "$out" ] && continue
      while [ "$(jobs -rp | wc -l)" -ge "$KEVAL" ]; do sleep 2; done
      "$PY" "$BASE/code/eval_online.py" --model "$path" --algo "$algo" \
          --outdir "$d" --seed "$s" --hold 1 --tag "$tag" --no-build \
          >> "$d/eval.log" 2>&1 &
      jobs_run=$((jobs_run+1))
      if [ $((jobs_run % 50)) -eq 0 ]; then
        log "  launched $jobs_run evaluations so far (latest $algo/$tag/s$s)"
      fi
    done
  done <<< "$tags"
done
wait
log "=== STAGE 2 COMPLETE: launched $jobs_run evaluation processes ==="

nev=$(ls "$RUNS"/*/eval_ck*_s*.json 2>/dev/null | wc -l)
log "evaluation json on disk: $nev"
touch "$HERE/results/EVAL_STAGE_DONE"

log "=== STAGE 3: gates ==="
if ! "$PY" "$HERE/check_claims_curves.py" >> "$LOG" 2>&1; then
  "$PY" "$HERE/check_claims_curves.py" | tail -25 | tee -a "$LOG"
  echo "gates failed" > "$HERE/results/CURVES_FAILED"
  fatal "gates failed -- the curves are NOT reportable"
fi
log "all gates passed"

log "=== STAGE 4: figures and table ==="
"$PY" "$HERE/make_figures.py" --out "$HERE/results" >> "$LOG" 2>&1 \
  && log "wrote the figures" || log "WARNING: make_figures.py failed"
"$PY" "$HERE/emit_table_tex.py" \
      --table "$BASE/results/tables/table_all_s5_round_3328.json" \
      --out "$HERE/results/table_online.tex" >> "$LOG" 2>&1 \
  && log "wrote results/table_online.tex" || log "WARNING: emit_table_tex.py failed"

touch "$HERE/results/CURVES_DONE"
log "=== CURVES COMPLETE ==="
