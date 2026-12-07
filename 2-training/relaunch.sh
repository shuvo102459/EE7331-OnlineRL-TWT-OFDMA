#!/bin/bash
# ---------------------------------------------------------------------------
# # relaunch.sh
#
# **What it is:** the single command that brings the pipeline back up after
# a reboot, safe to run even if it is already running.
#
# ## Why this file exists
#
# After a restart there is no cron job and no service to bring the run back
# -- so there is one script to type instead, and it has to be safe to type
# twice.
#
# It is made safe by checking the process table rather than holding a lock
# file. A lock inherited by an orphaned child keeps blocking every later
# launch, invisibly, which is a failure this project has already paid for
# once.
#
# ## What it reads, and what it writes
#
# - **Reads** each stage's done-markers and `progress.txt` files to work out
#   what is unfinished.
# - **Writes** relaunch log lines.
# - **Runs** whichever driver is missing -- the curve runs, the budget sweep,
#   the main rounds -- under `setsid nohup`.
#
# This is what makes the pipeline survive a reboot. It is safe to run twice: it
# checks for a live process rather than trusting a lock file, because a
# launcher that unlocks before `exec` lets a second launch overwrite a healthy
# run's state.
#
# ## How to run it
#
# ```bash
# ./relaunch.sh
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# =============================================================================
# relaunch.sh -- THE command to run after a reboot. Safe to run at any time.
# =============================================================================
#     cd <this directory> && ./relaunch.sh
#
# Run it after a reboot, run it when you are not sure whether the pipeline
# survived, run it twice by accident. It is a no-op whenever the pipeline is
# already being driven, and it resumes from disk when it is not. Nothing is
# ever trained twice and no evaluation episode is ever repeated.
#
# WHY THIS EXISTS RATHER THAN JUST THE OLD LAUNCH LINE. Two reasons, both found
# by testing the reboot path instead of assuming it:
#
#  1. THE OLD LINE WAS NOT IDEMPOTENT AFTER THE HANDOVER. run_ppo_first.sh
#     releases its lock (`flock -u 7`) before `exec`ing run_rounds.sh, so for
#     ~99% of the run's life a second launch sailed straight past the lock and
#     started a SECOND driver. That driver's supervisor call returns 0
#     instantly (the real supervisor holds its own lock), which the driver reads
#     as a failed round -- so after 3 retries it wrote results/PIPELINE_FAILED
#     over a perfectly healthy run, and each retry ran
#     `rm -f results/runs/*/RUN_DONE`, deleting the live supervisor's markers.
#     pipeline_alive.sh now makes that case a clean no-op.
#
#  2. THE PLAN MUST NOT DEPEND ON WHICH TERMINAL YOU TYPE IN. The chain reaches
#     run_rounds.sh through `exec`, so it inherits the environment of whatever
#     shell launched it. The live driver is STILL carrying `ROUNDS=3328 6656
#     13312` from a plan abandoned days ago -- inert only because the knob was
#     renamed to BUDGETS. An inherited variable is not an instruction; it is
#     sediment. So this script sets the plan explicitly and clears the stale
#     names, and a relaunch from any shell reproduces the same plan.
#
# It deliberately does NOT try to survive the reboot by itself. Boot
# persistence is refused on this machine (crontab and systemd user units both),
# so a human types this line once after a boot. Everything else is automatic.
# =============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE" || exit 1
LOG="$HERE/logs/relaunch.log"
mkdir -p "$HERE/logs" "$HERE/run" "$HERE/results/tables"
log(){ echo "$(date '+%F %T') [relaunch] $*" | tee -a "$LOG"; }

# ── 0. the curves pipeline (learning curves + exploration cost) ────────────
# SEPARATE from the main grid below, and it has to be handled FIRST, because
# the main grid is finished: step 2 exits on ROUNDS_DONE, so anything placed
# after it would never run. A 2026-11-30 reboot proved the point -- the grid
# was done, the curves run was 197/900 through its evaluation stage, and this
# script would have reported "nothing to do" over a dead pipeline.
#
# Idempotent the same way everything else here is: a live driver is a no-op,
# a finished run is a no-op, and a resumed run skips every json already on
# disk.
CURVES="$HERE/curves"
curves_driver_alive(){
  local p a1
  for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
    [ -r "/proc/$p/cmdline" ] || continue
    a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
    case "$a1" in */run_curves.sh|./run_curves.sh|run_curves.sh) ;; *) continue ;; esac
    [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$CURVES" ] && return 0
  done
  return 1
}
finisher_alive(){
  local p a1
  for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
    [ -r "/proc/$p/cmdline" ] || continue
    a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
    case "$a1" in */finish_curves.sh|./finish_curves.sh|finish_curves.sh) return 0 ;; esac
  done
  return 1
}
if [ -x "$CURVES/run_curves.sh" ]; then
  nj=$(ls "$CURVES"/results/runs/*/eval_ck*_s*.json 2>/dev/null | wc -l)
  if [ -f "$CURVES/results/CURVES_DONE" ]; then
    log "curves: already complete ($nj/900 evaluations) -- nothing to do"
  elif curves_driver_alive; then
    log "curves: already running ($nj/900 evaluations) -- no-op"
  else
    log "curves: resuming at $nj/900 evaluations"
    rm -f "$CURVES/results/CURVES_FAILED"
    ( cd "$CURVES" && setsid nohup ./run_curves.sh \
        >> "$CURVES/results/relaunch_stdout.log" 2>&1 & )
  fi
  # The finisher applies the staged guard fix, copies the finished figures
  # into report/ and rebuilds the PDF. It dies with a reboot like everything
  # else, so re-arm it whenever it is missing and the run is unfinished.
  if [ ! -f "$CURVES/results/CURVES_DONE" ] && [ -x "$CURVES/finish_curves.sh" ] \
     && ! finisher_alive; then
    log "curves: re-arming finish_curves.sh"
    ( cd "$CURVES" && setsid nohup ./finish_curves.sh \
        >> "$CURVES/results/finish_stdout.log" 2>&1 & )
  fi
fi

# ── 0b. the 4x-budget / entropy-coefficient arm ───────────────────────────
# Placed here, ABOVE every early exit, for the same reason the curves block is:
# step 2 returns on ROUNDS_DONE, which the finished grid wrote days ago, so a
# pipeline appended below it would never be relaunched. A new long-running
# pipeline gets its block above the exits, not at the end of the file.
BUDGET="$HERE/budget"
budget_alive(){
  local p a1 want="$1"
  for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
    [ -r "/proc/$p/cmdline" ] || continue
    a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
    case "$a1" in */"$want"|./"$want"|"$want") ;; *) continue ;; esac
    [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$BUDGET" ] && return 0
  done
  return 1
}
if [ -x "$BUDGET/run_budget.sh" ]; then
  if [ -f "$BUDGET/results/BUDGET_DONE" ]; then
    log "budget: already complete -- nothing to do"
  else
    # awk reads the files itself: progress.txt carries no trailing newline, so
    # `cat f1 f2 | awk` glues "268" and "266" into the single token 268266.
    nd=$(awk '{t+=$1} END{print t+0}' \
         "$BUDGET"/results/runs/*/progress.txt 2>/dev/null)
    if budget_alive run_budget.sh; then
      log "budget: already running ($nd decisions so far) -- no-op"
    else
      log "budget: resuming at $nd decisions"
      rm -f "$BUDGET/results/BUDGET_FAILED"
      ( cd "$BUDGET" && setsid nohup ./run_budget.sh \
          >> "$BUDGET/logs/driver_stdout.log" 2>&1 & )
    fi
    # The watcher cannot outlive a reboot either, so re-arm it whenever it is
    # missing and the run is unfinished.
    if [ -x "$BUDGET/watch_budget.sh" ] && ! budget_alive watch_budget.sh; then
      log "budget: re-arming watch_budget.sh"
      ( cd "$BUDGET" && setsid nohup ./watch_budget.sh \
          >> "$BUDGET/logs/watch_stdout.log" 2>&1 & )
    fi
  fi
fi

# ── 0c. the five-seed confirmation of A2C at ent_coef = 0.10 ───────────────
# Same placement rule as 0b: above every early exit, because step 2 returns on
# ROUNDS_DONE and anything below it would never be reached. Its own folder, its
# own gate file, its own watcher; it shares nothing writable with budget/.
SEEDS5="$HERE/seeds5"
seeds5_alive(){
  local p a1 want="$1"
  for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
    [ -r "/proc/$p/cmdline" ] || continue
    a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
    case "$a1" in */"$want"|./"$want"|"$want") ;; *) continue ;; esac
    [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$SEEDS5" ] && return 0
  done
  return 1
}
if [ -x "$SEEDS5/run_seeds5.sh" ]; then
  if [ -f "$SEEDS5/results/SEEDS5_DONE" ]; then
    log "seeds5: already complete -- nothing to do"
  else
    # awk opens the files itself; progress.txt has no trailing newline, so
    # `cat f1 f2 | awk` would glue "3328" and "3330" into one token.
    nd=$(awk '{t+=$1} END{print t+0}' \
         "$SEEDS5"/results/runs/*/progress.txt 2>/dev/null)
    if seeds5_alive run_seeds5.sh; then
      log "seeds5: already running ($nd decisions so far) -- no-op"
    else
      log "seeds5: resuming at $nd decisions"
      rm -f "$SEEDS5/results/SEEDS5_FAILED"
      ( cd "$SEEDS5" && setsid nohup ./run_seeds5.sh \
          >> "$SEEDS5/logs/driver_stdout.log" 2>&1 & )
    fi
    if [ -x "$SEEDS5/watch_seeds5.sh" ] && ! seeds5_alive watch_seeds5.sh; then
      log "seeds5: re-arming watch_seeds5.sh"
      ( cd "$SEEDS5" && setsid nohup ./watch_seeds5.sh \
          >> "$SEEDS5/logs/watch_stdout.log" 2>&1 & )
    fi
  fi
fi

# ── 1. never drive a pipeline that is already being driven ──────────────────
if "$HERE/pipeline_alive.sh" --quiet; then
  log "ALREADY RUNNING -- nothing to do (this is the expected no-op)."
  "$HERE/pipeline_alive.sh" | sed 's/^/                      /' | tee -a "$LOG"
  log "to see progress:  ./run_rounds.sh --status   |   tail -f logs/supervisor.log"
  exit 0
fi

# ── 2. terminal states: say so instead of restarting over them ─────────────
if [ -f "$HERE/results/ROUNDS_DONE" ]; then
  log "ROUNDS_DONE exists -- the whole plan already finished. Nothing to do."
  exit 0
fi
if [ -f "$HERE/results/PIPELINE_FAILED" ]; then
  log "PIPELINE_FAILED is present from an earlier attempt:"
  sed 's/^/                      /' "$HERE/results/PIPELINE_FAILED" | tee -a "$LOG"
  log "clearing it and retrying -- the tables already built stay valid."
  rm -f "$HERE/results/PIPELINE_FAILED"
fi

# ── 3. pre-flight. A relaunch that dies 20 minutes in for a reason visible
#       now is worse than one that refuses now and says why. ────────────────
fatal(){ log "REFUSING: $*"; exit 1; }
[ -x "$HERE/venv/bin/python" ] || fatal "no venv at $HERE/venv/bin/python"
"$HERE/venv/bin/python" -c 'import stable_baselines3' 2>/dev/null \
  || fatal "venv cannot import stable_baselines3"
for f in run_ppo_first.sh run_rounds.sh supervise_online.sh run_eval_stage.sh \
         code/train_online.py code/eval_online.py; do
  [ -r "$HERE/$f" ] || fatal "missing $f"
done
free_mb=$(df -Pm "$HERE" | awk 'NR==2{print $4}')
[ "${free_mb:-0}" -lt 2048 ] && fatal "only ${free_mb}MB free on this filesystem"
log "pre-flight ok (disk ${free_mb}MB free, venv ok)"

# ── 4. stale ns3-ai shared-memory segments. A reboot clears /dev/shm, so this
#       only matters after a hard kill; a leftover segment makes the next
#       episode on that prefix fail to attach. Nothing is driving the pipeline
#       at this point, so no live run owns any of these.
# The "nothing is driving the pipeline" claim above stopped being true when
# budget/ became a second, independently driven pipeline: its cells hold live
# segments while this script runs. They are named bg*, so today's on*/ev*
# globs miss them -- but that is luck, not design, and a prefix change would
# turn this line into a destroyer of a 26-hour run. Skip it outright while the
# budget driver is alive.
nshm=$(ls /dev/shm 2>/dev/null | grep -c '^\(on\|ev\)' || true)
if budget_alive run_budget.sh || seeds5_alive run_seeds5.sh; then
  log "a budget/seeds5 run is live -- leaving /dev/shm alone"
  nshm=0
fi
if [ "${nshm:-0}" -gt 0 ]; then
  log "clearing $nshm stale ns3-ai segment(s) in /dev/shm (no run owns them now)"
  for s in /dev/shm/on* /dev/shm/ev*; do [ -e "$s" ] && rm -f "$s"; done
fi

# ── 5. THE PLAN, stated explicitly. Not inherited. ─────────────────────────
unset ROUNDS SEEDS TARGET          # stale names from abandoned plans
export SEED_PHASES="42 43 44|42 43 44 45 46"
export BUDGETS="3328"
export ALGOS="ppo a2c dqn"
export REWARDS="eq1 balanced energy throughput"
export HOLD=1
export K=4 EVAL_K=4                # 4 saturates this 8-core/15GB box exactly
export STALL_MIN=90                # one episode can legitimately take ~6 min
export EVAL_EACH_ROUND=1
export EVAL_MAX_DRY_MIN=180        # bounded give-up, so a hang becomes a failure
log "plan: phases=[$SEED_PHASES] budgets=[$BUDGETS] K=$K hold=$HOLD"

# ── 6. hand over. setsid so it outlives this terminal; the launcher skips any
#       stage already complete, so this is a resume, not a restart.
log "handing over to run_ppo_first.sh"
exec setsid nohup "$HERE/run_ppo_first.sh" >> "$HERE/logs/ppo_first.log" 2>&1
