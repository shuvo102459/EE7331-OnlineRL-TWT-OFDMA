#!/bin/bash
# ---------------------------------------------------------------------------
# # run_rounds.sh
#
# **What it is:** drives the training grid in stages so that an
# interruption always leaves a complete, fair table rather than a
# half-filled one.
#
# ## Why this file exists
#
# A grid that is filled job-by-job is useless if it stops halfway: you end
# up with three seeds of one algorithm and one of another, which cannot
# honestly be compared. This script fills the grid in two nested stages
# instead.
#
# The outer stage adds seeds -- first three for every arm, then five. The
# inner stage brings every run to the same decision count before any run
# goes further. At any moment you can stop and still have every arm trained
# to the same budget on the same number of seeds, which is a reportable
# result.
#
# ## What it reads, and what it writes
#
# - **Reads** every run's `manifest.json` to decide what is already trained.
# - **Writes** its own log, and drives the per-run output indirectly.
# - **Runs** `supervise_online.sh` for training and `run_eval_stage.sh` for
#   scoring, round by round, raising the budget each round.
# - **Started by** `run_ppo_first.sh`, and kept alive by `relaunch.sh`.
#
# Stopping it is safe at any point: all progress lives in the per-run
# manifests, so the next start picks up where this one left off.
#
# ## How to run it
#
# ```bash
# ./run_rounds.sh
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# =============================================================================
# run_rounds.sh -- drive the online grid to completion, unattended.
# =============================================================================
# TWO NESTED STAGINGS, and each one exists so that an interruption at any point
# leaves a COMPLETE, FAIR, PUBLISHABLE table on disk rather than a half-filled
# grid that cannot be reported.
#
#   SEED PHASES (outer)   42 43 44  ->  42 43 44 45 46
#   BUDGET ROUNDS (inner) every run trained to the same decision count
#
# WHY SEED PHASES. The measured result is a seed lottery: at 3,328 decisions
# PPO collapses to a near-deterministic policy and WHICH policy is decided by
# the training seed -- ppo_balanced_s43 reached 105.2 J / 21.80 Mb/s (better
# than the hand-designed controller on both axes) while ppo_balanced_s44
# collapsed to 397.4 J, near the no-TWT baseline. A 3.8x spread inside one
# preset means a 3-seed mean describes none of the three policies, so 5 seeds
# is the minimum defensible n. But a 5-seed grid takes ~31 h longer than a
# 3-seed one, so the 3-seed grid is completed and published FIRST and the two
# extra seeds are added on top. Phase 2 retrains nothing: it only adds the new
# cells, and every score already on disk is reused.
#
# WHY BUDGET ROUNDS. A plain FIFO queue with a large target trains run 1 to the
# target, run 2 to the target, ... and when the clock runs out the last runs
# have zero decisions: the table is unfair (different budgets per cell) and
# incomplete (missing cells). A round raises the target for EVERY run together,
# so at the end of any completed round there is a complete grid at a single
# budget. train_online.py resumes to whatever target it is given, so a round is
# a resume, never a restart.
#
# The 6,656 / 13,312 / 25,600 budget rounds are deliberately NOT in the default
# plan. With a 3.8x seed spread at one budget, a two-point budget curve is
# uninterpretable -- the gap between budgets would be smaller than the noise
# within one. Characterising the distribution at one budget says something
# real; a curve built on three draws per point does not. The machinery is
# unchanged, so a second budget point remains one env var away:
#
#   BUDGETS="3328 6656" ./run_rounds.sh
#
#   ./run_rounds.sh                  # run (blocks; use setsid nohup)
#   ./run_rounds.sh --status
#   ./run_rounds.sh --stop
#
# Measured cost at 1.30 decisions/s aggregate (K=4, 41-launch grid mean) and
# 0.71 min per evaluation episode:
#   phase 1  24 runs to train (16 h) + 1,200 episodes to score (14 h) =  30 h
#   phase 2  24 runs to train (17 h) + 1,200 episodes to score (14 h) =  31 h
# =============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"

# ── the plan ────────────────────────────────────────────────────────────────
# Seed phases, pipe-separated. Each phase is a COMPLETE grid in its own right.
SEED_PHASES="${SEED_PHASES:-42 43 44|42 43 44 45 46}"
# Budget lattice: every value is a MULTIPLE OF 256, PPO's rollout length, so
# `learn()` lands on the target exactly instead of overshooting by up to 255
# decisions -- the budget is this comparison's control variable, so the grid has
# to be able to hit it. A2C (n_steps=5) can still overshoot by <=4 decisions
# (0.1%) and the exact per-run count is recorded in each manifest.
#
# THE KNOB IS `BUDGETS`, AND `ROUNDS` IS DELIBERATELY IGNORED. This script is
# reached by `exec` from run_ppo_first.sh, so it inherits that process's
# environment -- and that environment still carries `ROUNDS=3328 6656 13312`
# from the launch command used before the plan changed. Had the knob stayed
# named `ROUNDS`, the stale exported value would have silently beaten the
# default and committed the machine to two extra budget rounds, about 95 hours
# of training that the schedule has no room for and that a 3.8x seed spread
# makes uninterpretable anyway. An inherited environment variable is not an
# instruction from the operator; it is sediment from an earlier decision. A
# fresh name is the only way to tell those apart, so the old one is read only
# to say out loud that it is being ignored.
BUDGETS="${BUDGETS:-3328}"
STALE_ROUNDS="${ROUNDS:-}"
ROUNDS="$BUDGETS"
export ALGOS="${ALGOS:-ppo a2c dqn}"
export REWARDS="${REWARDS:-eq1 balanced energy throughput}"
export HOLD="${HOLD:-1}"
export K="${K:-4}"
# THESE MUST BE EXPORTED TOO. They are read by supervise_online.sh and
# run_eval_stage.sh; a value set here but not exported is silently replaced by
# the child's own default, and the operator sees no sign of it.
export STALL_MIN="${STALL_MIN:-90}"
export CHECK_MIN="${CHECK_MIN:-10}"
export MAX_PASSES="${MAX_PASSES:-500}"
export NO_BUILD="${NO_BUILD:-1}"
export EVAL_K="${EVAL_K:-$K}"
export EVAL_HOLD="${EVAL_HOLD:-1}"
export EVAL_STALL_MIN="${EVAL_STALL_MIN:-45}"
# A supervisor that comes back without ONLINE_STAGE_DONE gets this many fresh
# attempts before the driver gives up. RETRYING IS THE WHOLE POINT OF RUNNING
# UNATTENDED: a transient failure -- a hung simulator, a stale shm segment, a
# run that tripped the zero-progress breaker once -- used to end the entire
# pipeline, because the driver exited on the first incomplete round. A retry
# clears RUN_BLOCKED and starts the remaining cells again, which is exactly
# what a human would do on seeing the log. Only a failure that survives all
# attempts is a real one.
MAX_SUP_ATTEMPTS="${MAX_SUP_ATTEMPTS:-3}"
LOG="$HERE/logs/rounds.log"
mkdir -p "$HERE/logs" "$HERE/results" "$HERE/results/tables"

nseeds_of(){ echo $1 | wc -w | tr -d ' '; }

case "${1:-}" in
  --status)
    echo "seed phases   : $SEED_PHASES"
    echo "budget rounds : $(cat "$HERE/results/ROUNDS_PLAN" 2>/dev/null || echo "$ROUNDS")"
    [ -f "$HERE/results/CURRENT_PHASE" ] && echo "current phase : $(cat "$HERE/results/CURRENT_PHASE")"
    [ -f "$HERE/results/CURRENT_ROUND" ] && echo "current round : $(cat "$HERE/results/CURRENT_ROUND")"
    [ -f "$HERE/results/ROUNDS_DONE" ] && echo "state         : ALL PHASES COMPLETE"
    [ -f "$HERE/results/PIPELINE_FAILED" ] && echo "state         : FAILED -- $(cat "$HERE/results/PIPELINE_FAILED")"
    echo "tables built  :"
    ls -1 "$HERE"/results/tables/table_all_s*_round_*.json 2>/dev/null |
      sed 's|.*/|                |' || echo "                (none yet)"
    TARGET="$(cat "$HERE/results/CURRENT_ROUND" 2>/dev/null || echo 3328)" \
      SEEDS="$(cat "$HERE/results/CURRENT_PHASE" 2>/dev/null || echo '42 43 44')" \
      "$HERE/supervise_online.sh" --status
    exit 0;;
  --stop)
    touch "$HERE/results/ROUNDS_ABORT"
    "$HERE/supervise_online.sh" --stop
    # kill this driver too, by /proc, excluding self and ancestors
    SELF=$$; KEEP=":$SELF:"; pp=$PPID
    while [ -n "$pp" ] && [ "$pp" -gt 1 ] 2>/dev/null; do
      KEEP="$KEEP$pp:"; pp=$(awk '{print $4}' "/proc/$pp/stat" 2>/dev/null); done
    for q in /proc/[0-9]*; do
      pid=${q#/proc/}
      case "$KEEP" in *":$pid:"*) continue;; esac
      cl=$( { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null ) || continue
      case "$cl" in *run_rounds.sh*) kill "$pid" 2>/dev/null;; esac
    done
    echo "rounds stopped; all per-run progress is intact in results/runs/*/manifest.json"
    exit 0;;
esac

log(){ echo "$(date '+%F %T') [rounds] $*" | tee -a "$LOG"; }
fail(){ log "$*"; echo "$*" > "$HERE/results/PIPELINE_FAILED"; exit 1; }
rm -f "$HERE/results/ROUNDS_ABORT" "$HERE/results/ROUNDS_DONE" \
      "$HERE/results/PIPELINE_FAILED"

echo "$ROUNDS" > "$HERE/results/ROUNDS_PLAN"
if [ -n "$STALE_ROUNDS" ] && [ "$STALE_ROUNDS" != "$ROUNDS" ]; then
  log "NOTE: inherited ROUNDS='$STALE_ROUNDS' IGNORED; the budget knob is BUDGETS (now '$BUDGETS')"
fi
log "=== start: phases=[$SEED_PHASES] budgets=[$ROUNDS] grid=($ALGOS)x($REWARDS) hold=$HOLD K=$K ==="

# Split the pipe-separated phase list WITHOUT a subshell: `... | while read`
# would run the loop body in a subshell, where `exit 1` on a failed round would
# only leave the subshell and the driver would carry on to the next phase as
# though the previous one had succeeded.
OLDIFS="$IFS"; IFS='|'; set -- $SEED_PHASES; IFS="$OLDIFS"

prev_target=""
for PHASE_SEEDS in "$@"; do
  [ -z "$PHASE_SEEDS" ] && continue
  export SEEDS="$PHASE_SEEDS"
  NS=$(nseeds_of "$PHASE_SEEDS")
  echo "$PHASE_SEEDS" > "$HERE/results/CURRENT_PHASE"
  log "=== PHASE: $NS seeds ($PHASE_SEEDS) ==="

for T in $ROUNDS; do
  if [ -f "$HERE/results/ROUNDS_ABORT" ]; then log "abort requested"; exit 0; fi

  # RESUME, DO NOT REPLAY. The phase loop restarts from the first phase on every
  # launch, so after a reboot mid-phase-2 the driver re-entered phase 1 -- whose
  # training was long done -- and rebuilt its table from the 60 cells that now
  # existed. That can never pass ATTRIBUTION again, so every future relaunch
  # would have aborted in phase 1 forever, and anything waiting on ROUNDS_DONE
  # (the hold=10 ablation) would have waited forever with it. The marker is
  # written only after that phase-round's table PASSED the claims verifier, so
  # skipping on it skips verified work and nothing else.
  mkdir -p "$HERE/results/phase_done"
  pdone="$HERE/results/phase_done/s${NS}_round_${T}.done"
  if [ -f "$pdone" ]; then
    log "phase=${NS}seeds round=$T already verified ($(cat "$pdone")) -- skipping"
    prev_target="$T"
    continue
  fi
  echo "$T" > "$HERE/results/CURRENT_ROUND"
  log "--- phase=${NS}seeds round target=$T decisions/run ---"

  # ── train every cell of this grid to this budget ──────────────────────────
  attempt=0
  while :; do
    attempt=$((attempt+1))
    rm -f "$HERE/results/ONLINE_STAGE_DONE"
    # A NEW ROUND MUST RE-OPEN EVERY RUN. The supervisor skips any run with a
    # RUN_DONE marker, and nothing used to clear those between rounds -- so the
    # round-2 supervisor would have skipped all 36 runs, declared the grid
    # complete at the OLD budget within seconds, and the driver would have
    # evaluated and published "table_all_round_6656.json" containing models
    # trained to 3,328 decisions. A mislabelled table is worse than a crash,
    # because nothing looks wrong. Clearing is safe: train_online.py re-writes
    # RUN_DONE immediately (before touching the simulator) for any run already
    # past the new target, so re-confirming a finished cell costs seconds and
    # no decisions. RUN_BLOCKED is cleared too -- a new round, or a retry, is a
    # fresh attempt.
    rm -f "$HERE"/results/runs/*/RUN_DONE "$HERE"/results/runs/*/RUN_BLOCKED
    TARGET="$T" "$HERE/supervise_online.sh" >> "$LOG" 2>&1
    rc=$?
    [ -f "$HERE/results/ONLINE_STAGE_DONE" ] && break
    if [ -f "$HERE/results/ROUNDS_ABORT" ]; then log "abort requested"; exit 0; fi
    if [ "$attempt" -ge "$MAX_SUP_ATTEMPTS" ]; then
      fail "ABORT: phase=${NS}seeds round=$T incomplete after $attempt supervisor attempts (last rc=$rc); the last COMPLETE table stays the reportable one"
    fi
    log "supervisor returned rc=$rc without ONLINE_STAGE_DONE (attempt $attempt/$MAX_SUP_ATTEMPTS); retrying in 60s"
    sleep 60
  done

  # ── BELT AND BRACES: verify from the manifests, not from marker files ─────
  # The marker is a claim; the ledger is the evidence. Anything short here
  # means a table would misreport its own x-axis, so the driver stops instead.
  short=$("$HERE/venv/bin/python" - "$T" <<'PYCHK'
import json, os, sys
target = int(sys.argv[1])
# Enumerate the EXPECTED grid, not the directories that happen to exist. A run
# that was never launched has no manifest to be short, so a check that only
# walks existing manifests cannot see the queue-starvation failure -- which is
# how 7 of 36 cells went unlaunched for 3.5 days without any component
# objecting.
algos = os.environ.get("ALGOS", "ppo a2c dqn").split()
rewards = os.environ.get("REWARDS", "eq1 balanced energy throughput").split()
seeds = os.environ.get("SEEDS", "42 43 44").split()
bad = []
for a in algos:
    for r in rewards:
        for sd in seeds:
            name = f"{a}_{r}_s{sd}"
            m = os.path.join("results", "runs", name, "manifest.json")
            if not os.path.exists(m):
                bad.append(f"{name}=MISSING")
                continue
            d = json.load(open(m)).get("decisions_done", 0)
            if d < target:
                bad.append(f"{name}={d}")
print(" ".join(bad))
PYCHK
)
  if [ -n "$short" ]; then
    fail "ABORT: phase=${NS}seeds round=$T claims complete but these runs are short: $short -- no snapshot, no evaluation and no table for this round."
  fi
  log "phase=${NS}seeds round=$T trained (all $(nseeds_of "$PHASE_SEEDS")-seed manifests >= $T decisions)"

  # Snapshot the manifests so a later round cannot overwrite the evidence that
  # this budget was reached by every run.
  snap="$HERE/results/snapshots/s${NS}_round_$T"; mkdir -p "$snap"
  for m in "$HERE"/results/runs/*/manifest.json; do
    [ -f "$m" ] || continue
    d=$(basename "$(dirname "$m")"); cp "$m" "$snap/$d.json"
  done
  log "manifests snapshotted to $snap"

  # ── evaluate and aggregate ───────────────────────────────────────────────
  # EVALUATE AND AGGREGATE AFTER EVERY ROUND, so a complete comparison table
  # exists from the first completed round onward instead of only at the very
  # end. eval_online.py skips seeds whose json exist, so a repeat sweep for an
  # unchanged run is nearly free; only new or re-trained policies are scored.
  if [ "${EVAL_EACH_ROUND:-1}" = "1" ]; then
    # ARCHIVE ONLY WHEN THE BUDGET CHANGED. A round at a NEW target retrains
    # every policy, so the previous round's scores are stale and must be moved
    # aside. A new SEED PHASE at the SAME target retrains nothing -- it only
    # adds cells -- so its scores are still valid, and archiving them here
    # would discard 1,800 valid episodes and re-run ~21 hours of evaluation for
    # no gain. Keying the archive on the target, not on "some loop iteration
    # happened", is what tells those two cases apart.
    if [ -n "$prev_target" ] && [ "$prev_target" != "$T" ]; then
      for d in "$HERE"/results/runs/*/; do
        mkdir -p "$d/eval_round_$prev_target"
        for f in "$d"/eval_h1_s*.json; do
          [ -e "$f" ] && mv "$f" "$d/eval_round_$prev_target/" 2>/dev/null
        done
      done
      log "archived round $prev_target scores (budget changed $prev_target -> $T)"
    fi
    log "--- evaluating phase=${NS}seeds round=$T ---"
    # The floor must be THIS round's budget. Without it the stage would accept
    # any run with a checkpointed model.zip -- which exists after 256 agent
    # steps -- and a policy could enter the table under a budget it never
    # reached.
    EVAL_MIN_DEC="$T" "$HERE/run_eval_stage.sh" >> "$LOG" 2>&1

    # Every cell of this grid must have all 50 reserved seeds scored before a
    # table is built from it. The eval stage can return early on its own stall
    # timeout, and a table missing a cell's episodes is not the table it claims
    # to be.
    missing=$("$HERE/venv/bin/python" - "$T" <<'PYEV'
import glob, json, os, sys
target = int(sys.argv[1])
algos = os.environ.get("ALGOS", "ppo a2c dqn").split()
rewards = os.environ.get("REWARDS", "eq1 balanced energy throughput").split()
seeds = os.environ.get("SEEDS", "42 43 44").split()
bad = []
for a in algos:
    for r in rewards:
        for sd in seeds:
            name = f"{a}_{r}_s{sd}"
            d = os.path.join("results", "runs", name)
            n = len(glob.glob(os.path.join(d, "eval_h1_s*.json")))
            if n < 50:
                bad.append(f"{name}={n}/50")
print(" ".join(bad))
PYEV
)
    if [ -n "$missing" ]; then
      fail "ABORT: phase=${NS}seeds round=$T evaluation incomplete: $missing -- no table built from a partial sweep."
    fi

    log "--- aggregating phase=${NS}seeds round=$T ---"
    tbl="$HERE/results/tables/table_all_s${NS}_round_$T.json"
    # --seeds IS NOT OPTIONAL HERE. Without it the aggregator globs every
    # cell on disk, so a 3-seed phase re-run after the 5-seed phase was
    # trained builds 5-fit rows and stores them as ..._s3_.... That is a
    # mislabelled table, which this script already says is worse than a
    # crash. The ATTRIBUTION gate catches it; passing the seeds prevents it.
    "$HERE/venv/bin/python" "$HERE/code/aggregate_all.py" --out "$tbl" \
        --seeds "$SEEDS" >> "$LOG" 2>&1
    rc=$?
    if [ "$rc" != 0 ] || [ ! -f "$tbl" ]; then
      fail "ABORT: aggregation failed rc=$rc for phase=${NS}seeds round=$T"
    fi
    cp -f "$tbl" "$HERE/results/tables/table_all_latest.json" 2>/dev/null

    # ── the claims verifier ────────────────────────────────────────────────
    # Checks the table against the evidence on disk: budgets, evaluation-seed
    # reservation, hold identity, score freshness against each model.zip, row
    # attribution, and the published baseline/offline anchors. A table that
    # fails this is not reported, and the pipeline stops rather than building
    # the next phase on top of it.
    if [ -f "$HERE/code/check_claims_online.py" ]; then
      log "--- verifying claims for phase=${NS}seeds round=$T ---"
      "$HERE/venv/bin/python" "$HERE/code/check_claims_online.py" \
          --table "$tbl" --target "$T" >> "$LOG" 2>&1
      rc=$?
      if [ "$rc" != 0 ]; then
        fail "ABORT: claims verifier FAILED (rc=$rc) on $tbl -- see logs/rounds.log; the table is left on disk as evidence but is NOT reportable."
      fi
      log "claims verified for $tbl"
    fi
    echo "$(date '+%F %T') verified $tbl" > "$pdone"
    log "PHASE ${NS}-SEED ROUND $T COMPLETE: $tbl"
  fi
  prev_target="$T"
done
done
touch "$HERE/results/ROUNDS_DONE"
log "=== ALL PHASES COMPLETE ==="
log "    tables: $(ls -1 "$HERE"/results/tables/table_all_s*_round_*.json 2>/dev/null | tr '\n' ' ')"
