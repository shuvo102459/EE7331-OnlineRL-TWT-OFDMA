#!/bin/bash
# ---------------------------------------------------------------------------
# # run_ppo_first.sh
#
# **What it is:** scores the already-trained PPO runs before continuing
# with the rest of the grid, so there is a complete result early.
#
# ## Why this file exists
#
# At the point this was written PPO's runs were trained but unscored.
# Evaluating them first turned a few hours into a presentable table --
# online PPO against all the baselines and the offline methods -- instead
# of waiting for the other two algorithms to finish training.
#
# Once that is done it hands control to `run_rounds.sh` for the remainder.
# It is kept in the repository because it is part of how the results were
# actually produced.
#
# ## What it reads, and what it writes
#
# - **Reads** the existing run directories to see what is already done.
# - **Writes** its launch log.
# - **Runs** `run_eval_stage.sh`, then hands over to `run_rounds.sh` with
#   `exec`, so there is only ever one driver process.
# - **Checks** `pipeline_alive.sh` first and refuses to start a second copy.
#
# PPO goes first because it is the slowest arm and the one most likely to need
# a second look.
#
# ## How to run it
#
# ```bash
# ./run_ppo_first.sh
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# =============================================================================
# run_ppo_first.sh -- take ONE algorithm all the way to a table, then continue.
# =============================================================================
# WHY. PPO's 12 runs (4 rewards x 3 seeds) are already trained to 3,328
# decisions and are clean. Only their evaluation was missing. Scoring them
# first turns ~6 hours into a complete, presentable result -- online PPO against
# the 9 baselines and the 20 offline arms -- instead of waiting for the other
# two algorithms to finish training.
#
# Then it hands over to run_rounds.sh for the rest of the grid. The handover is
# efficient, not wasteful: eval_online.py skips any seed whose json already
# exists, so round 1's full sweep re-uses all 600 PPO episodes scored here and
# pays only for the 24 new models.
#
# IDEMPOTENT AND RESUMABLE. Every stage skips completed work, so after a reboot
# or a kill this same command continues where it stopped. Re-running it while it
# is already running is a no-op (flock).
#
#   setsid nohup ./run_ppo_first.sh >> logs/ppo_first.log 2>&1 &
#   ./run_ppo_first.sh --status
#   ./run_rounds.sh --stop          # stops whatever stage is running
# =============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HERE/venv/bin/python"
TARGET="${PPO_TARGET:-3328}"
K="${K:-4}"
LOG="$HERE/logs/ppo_first.log"
LOCK="$HERE/run/ppo_first.lock"
mkdir -p "$HERE/logs" "$HERE/run" "$HERE/results/tables"

log(){ echo "$(date '+%F %T') [ppo-first] $*" | tee -a "$LOG"; }

if [ "${1:-}" = "--status" ]; then
  echo "=== stage 1: PPO evaluation (target $TARGET) ==="
  EVAL_GLOB='ppo_*' EVAL_MIN_DEC="$TARGET" "$HERE/run_eval_stage.sh" --status
  echo
  echo "=== stage 2: PPO table ==="
  t="$HERE/results/tables/table_ppo_$TARGET.json"
  [ -f "$t" ] && echo "built: $t" || echo "not built yet"
  echo
  echo "=== stage 3: rest of the grid ==="
  "$HERE/run_rounds.sh" --status
  exit 0
fi

exec 7>"$LOCK"
flock -n 7 || { echo "another ppo-first chain holds $LOCK; nothing to do"; exit 0; }

# ── GUARD: never drive a pipeline that is already being driven ──────────────
# The lock above is NOT sufficient. Stage 3 below does `flock -u 7` before
# `exec`ing run_rounds.sh, so the lock is free for ~99% of the run's life and a
# second launch sails straight past it. The second driver's supervisor call then
# returns 0 instantly (the real supervisor holds its own lock), which
# run_rounds.sh reads as a failed round: 3 retries, then results/PIPELINE_FAILED
# written over a healthy run, with `rm -f results/runs/*/RUN_DONE` on each
# attempt deleting the LIVE supervisor's completion markers.
#
# The lock is still released rather than held across the exec, deliberately: an
# flock on an inherited descriptor outlives the chain if any grandchild keeps
# the fd, and an orphan holding it makes EVERY future relaunch exit silently as
# "already running" -- a permanent, invisible block. A process check cannot be
# orphaned that way, so the check is the guard and the lock stays short-lived.
if [ -x "$HERE/pipeline_alive.sh" ] && "$HERE/pipeline_alive.sh" --quiet; then
  log "ALREADY RUNNING -- refusing to start a second driver. Nothing to do."
  "$HERE/pipeline_alive.sh" | sed 's/^/  /' | tee -a "$LOG"
  exit 0
fi

log "=== start: PPO-first chain, target=$TARGET K=$K ==="

# ── stage 1: score the 12 PPO policies on the 50 reserved evaluation seeds ──
log "stage 1: evaluating PPO (12 models x 50 seeds = 600 episodes)"
EVAL_GLOB='ppo_*' EVAL_MIN_DEC="$TARGET" EVAL_K="$K" \
  "$HERE/run_eval_stage.sh" >> "$LOG" 2>&1
rc=$?
n=$(ls "$HERE"/results/runs/ppo_*/eval_h1_s*.json 2>/dev/null | wc -l)
log "stage 1 finished rc=$rc with $n/600 json"
if [ "$n" -lt 600 ]; then
  log "STOPPING: PPO evaluation is incomplete ($n/600). No table will be built"
  log "  from a partial sweep -- re-run this script to continue from here."
  exit 1
fi

# ── stage 2: the table ──────────────────────────────────────────────────────
log "stage 2: aggregating baselines + offline + online PPO"
"$PY" "$HERE/code/aggregate_all.py" \
    --out "$HERE/results/tables/table_ppo_$TARGET.json" >> "$LOG" 2>&1
rc=$?
if [ "$rc" != 0 ] || [ ! -f "$HERE/results/tables/table_ppo_$TARGET.json" ]; then
  log "STOPPING: aggregation failed rc=$rc"
  exit 1
fi
cp -f "$HERE/results/tables/table_ppo_$TARGET.json" \
      "$HERE/results/tables/table_ppo_latest.json"
log "STAGE 2 COMPLETE: results/tables/table_ppo_$TARGET.json"
log "  ==> a complete PPO result exists from this point on."

# ── stage 3: the rest of the grid, unattended ───────────────────────────────
log "stage 3: handing over to run_rounds.sh for A2C + DQN and later budgets"
flock -u 7
exec setsid "$HERE/run_rounds.sh"
