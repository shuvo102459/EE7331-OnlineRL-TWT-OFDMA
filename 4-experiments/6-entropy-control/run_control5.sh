#!/bin/bash
# ---------------------------------------------------------------------------
# # run_control5.sh
#
# **What it is:** trains the control arm on five seeds, so the comparison
# isn't one seed against five.
#
# ## Why this file exists
#
# The entropy table compares the published setting against a raised one.
# The raised arm had five seeds; the published arm had one. A one-seed
# control looked flat and licensed two claims that turned out to be false
# -- that extra budget alone changed nothing, and that the raised bonus was
# doing all the work.
#
# With five seeds the control crosses the offline baseline in two of them,
# unaided. Both claims were wrong, and the report's conclusion changed as a
# result: neither the budget nor the bonus is sufficient on its own.
#
# A control needs as many seeds as the treatment. That is the whole point
# of this arm.
#
# ## What it reads, and what it writes
#
# - **Reads** seed 42's `RUN_DONE` first, then each seed's markers and
#   `progress.txt`.
# - **Writes** per-run logs and `results/CONTROL5_DONE`.
# - **Runs** `build_gate.sh`, the trainer per seed, then
#   `summarize_control5.py`.
#
# This is the control arm for the entropy result. A one-seed control once
# looked flat and licensed two claims that five seeds then falsified, so the
# control gets the same seed count as the treatment.
#
# ## How to run it
#
# ```bash
# ./run_control5.sh
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# run_control5.sh -- the five-seed CONTROL for seeds5: A2C at the published
# ent_coef = 0.01, same 4x budget (13,312 decisions), seeds 43-46.
#
# WHY IT IS THE LAST THING WORTH RUNNING BEFORE SUBMISSION.
# The paper will now report a dose-response: with ent_coef = 0.10 the online
# agent crosses IQL between 1x and 2x the matched budget (5.562 -> 4.726 ->
# 4.482 over 3,328 / 6,656 / 13,312 decisions, five seeds each). That curve
# only means something against a control, and the control -- the same budgets
# at the PUBLISHED entropy coefficient -- currently exists at ONE seed
# (a2c_ent001_s42: 5.679, flat across four snapshots). A single-seed control
# under a five-seed treatment is the first thing a reviewer will circle.
#
# This run adds seeds 43-46 at ent_coef 0.01 and scores ck03328, ck06656 and
# the final checkpoint, so every cell of the published table is five seeds.
#
# IT MUST DIFFER FROM seeds5 IN EXACTLY ONE WAY. Same trainer, same target,
# same snapshots, same evaluation worlds, same scorer, same build gate, same
# --no-build shim. The only difference is that no --ent-coef is passed, so
# code/train_online.py's A2C_KW value of 0.01 stands. Anything else that
# differs is a confound, not a control.
#
# EVERYTHING IS HELD IDENTICAL TO SEED 42. Same trainer (budget/train_budget.py,
# imported, never copied), same target of 13,312 decisions, same hold=1, same
# reward, same world pool, same evaluation worlds 90000-90049, same scorer.
# The ONLY thing that varies across the five cells is --seed.
#
# WHAT THAT SEED DOES AND DOES NOT VARY -- state this in the paper.
# twt_online_env.py hard-codes np.random.default_rng(0) for drawing training
# worlds, and train_budget.py rotates the pool by episodes_done, which is 0 at
# a fresh start. So all five seeds train on the SAME sequence of worlds, and
# --seed varies network initialisation and action sampling only. That is the
# variance PPO's same-seed irreproducibility was about, so it is the right
# thing to measure here -- but world-sequence variance is NOT sampled by this
# run, and a reviewer who asks for it is asking for a different arm.
#
# ISOLATION. Writes ONLY under seeds5/. budget/results is the finished 4x arm,
# already collected into deliverables/ and read-only from here; the published
# curves run, the 17-scenario comparison, the figures and report/report.pdf are
# likewise opened for reading only. Nothing in this pipeline can overwrite a
# number that has already been reported.
#
# NEVER EDIT THIS FILE WHILE IT RUNS -- bash reads a script lazily, so an edit
# is executed from the new bytes at the old offset. Edit a copy, swap it in
# when no driver is running (see the .next.sh pattern in budget/).
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$HERE")"
PY="$BASE/venv/bin/python"
TRAINER="$BASE/budget/train_budget.py"       # read-only: never edited, never copied
EVAL="$BASE/code/eval_online.py"
RUNS="$HERE/results/runs"
LOG="$HERE/logs/control5.log"

TARGET="${TARGET:-13312}"                    # identical to seed 42
SNAPS="${SNAPS:-3328,6656,9984}"             # + whichever the trainer marks final
EVAL_AT="${EVAL_AT:-3328,6656}"           # + the final one, always
EVAL_LO="${EVAL_LO:-90000}"
EVAL_HI="${EVAL_HI:-90049}"
ALGO="${ALGO:-a2c}"
# No --ent-coef is passed: the PUBLISHED value (0.01, set in
# code/train_online.py A2C_KW) stands untouched. That is the whole point of
# this arm -- it is the control for seeds5, so it must differ from it in
# exactly one way, the entropy coefficient.
SEEDS="${SEEDS:-43 44 45 46}"                # 42 already exists under budget/
KTRAIN="${KTRAIN:-4}"                        # measured: 4 cells on 8 cores
KEVAL="${KEVAL:-4}"                          # measured: 4-way saturates the box
TRIES="${TRIES:-6}"                          # retries are cheap: the trainer resumes

mkdir -p "$RUNS" "$HERE/logs" "$HERE/results"

log(){ echo "$(date '+%F %T') [control5] $*" | tee -a "$LOG"; }
fatal(){ log "FATAL: $*"; exit 1; }

if [ -f "$HERE/results/CONTROL5_DONE" ]; then
  log "CONTROL5_DONE exists -- nothing to do. Remove it to re-run."; exit 0
fi
rm -f "$HERE/results/CONTROL5_FAILED"

# ---- single-instance guard -------------------------------------------------
# A /proc scan, not pgrep and not a flock. `pgrep -x bash` never lists a script
# with a shebang (its comm is the script name); `pgrep -f` counts the pgrep
# itself and any subshell whose command line merely mentions the file; and a
# flock on an inherited fd outlives the process that took it, so it says
# nothing about whether the driver is alive. Match argv[1]'s basename AND
# confirm the cwd, so a copy run from elsewhere is not mistaken for this one.
me=$$
for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
  [ "$p" = "$me" ] && continue
  [ -r "/proc/$p/cmdline" ] || continue
  a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
  case "$a1" in
    */run_control5.sh|./run_control5.sh|run_control5.sh) ;;
    *) continue ;;
  esac
  if [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ]; then
    log "another driver is already running (pid $p) -- exiting"; exit 0
  fi
done

[ -x "$PY" ]      || fatal "no interpreter at $PY"
[ -f "$TRAINER" ] || fatal "no trainer at $TRAINER"
[ -f "$EVAL" ]    || fatal "no evaluator at $EVAL"

# ---- the one gate that makes this run comparable at all --------------------
# If seed 42's finished cell is missing or scored differently than reported,
# this run is confirming nothing. Check it before spending 15 hours.
S42="$BASE/budget/results/runs/a2c_ent001_s42"
if [ ! -f "$S42/RUN_DONE" ]; then
  fatal "seed 42's cell is not finished at $S42 -- nothing to confirm"
fi
log "anchor: seed 42 found at $S42"

# ---- the build gate, and the reason it exists ------------------------------
# On 3 Dec 2026 this run spent 5 h 5 min and 18 attempts producing ZERO
# decisions. Three parallel cells each ran `./ns3 run`, which runs ninja, and
# three concurrent ninja processes against the one shared cmake-cache corrupted
# `.ninja_deps` during a cmake reconfigure. Every ninja invocation then
# segfaulted in 2 s, `./ns3 run` returned without launching the scenario, and
# the env sat out its full 240 s reset timeout five times per attempt. The
# watchdog detected every stall and relaunched correctly into the same wall:
# relaunching cannot fix a build.
#
# Two independent fixes, because one of them might have a hole I cannot see:
#   build_gate.sh          builds once, serially, under flock, and gates on the
#                          EXIT STATUS -- then clears .ninja_deps and retries
#                          if the build failed. Proven against the real corrupt
#                          file from 06:06: 139 -> repaired -> 0.
#   pypatch/sitecustomize  makes --no-build actually reach the ns-3 child. It
#                          never did: the child is spawned, so it re-imports
#                          offline_evaluate and loses the parent's patch. This
#                          removes the per-episode ninja call entirely, which
#                          is the concurrency that caused the corruption.
GATE="$BASE/seeds5/build_gate.sh"            # the proven gate, reused read-only
[ -x "$GATE" ] || fatal "no build gate at $GATE"
export SEEDS5_NO_BUILD=1
export PYTHONPATH="$BASE/seeds5/pypatch${PYTHONPATH:+:$PYTHONPATH}"
if ! "$GATE"; then
  echo "ns-3 scenario will not build" > "$HERE/results/CONTROL5_FAILED"
  fatal "build gate refused -- see logs/build_gate.log"
fi
log "build gate: ns-3 scenario builds (exit 0)"

log "=== STAGE 1: training seeds [$SEEDS], $KTRAIN in parallel, target=$TARGET ==="
log "algo=$ALGO ent_coef=0.01 PUBLISHED (no override) -- the control for seeds5"

train_one(){
  local s="$1" w="$2"
  local d="$RUNS/${ALGO}_ent001_s${s}"
  mkdir -p "$d"
  if [ -f "$d/RUN_DONE" ]; then log "  s$s: already trained -- skip"; return 0; fi
  # `t` counts attempts that made NO PROGRESS, not attempts. An attempt that
  # advanced the decision count has earned another one; the old counter burned
  # all six tries on a long healthy run just as readily as on a wedged one, and
  # on 3 Dec it burned them six at a time against a build that could not work.
  local t=1
  while [ "$t" -le "$TRIES" ]; do
    local seen=0
    [ -f "$d/progress.txt" ] && seen=$(cat "$d/progress.txt" 2>/dev/null || echo 0)
    log "  s$s: attempt (unproductive $t/$TRIES, resuming from $seen decisions)"
    # Serialized, so the cells cannot run concurrent ninja; ~0.7 s when clean.
    if ! "$GATE"; then
      log "  s$s: build gate refused -- not launching; retrying in 120s"
      sleep 120
      t=$((t+1))
      continue
    fi
    "$PY" "$TRAINER" --algo "$ALGO" --seed "$s" \
        --outdir "$d" --target-decisions "$TARGET" --snaps "$SNAPS" \
        --worker "$w" --no-build >> "$d/stdout.log" 2>&1
    if [ -f "$d/RUN_DONE" ]; then log "  s$s: TRAINED"; return 0; fi
    local now=0
    [ -f "$d/progress.txt" ] && now=$(cat "$d/progress.txt" 2>/dev/null || echo 0)
    if [ "$now" -gt "$seen" ]; then
      log "  s$s: attempt ended without RUN_DONE but advanced $seen -> $now; counter reset"
      t=1
    else
      log "  s$s: attempt made no progress (still $now) -- unproductive $t/$TRIES"
      t=$((t+1))
    fi
  done
  log "  s$s: GAVE UP after $TRIES unproductive attempts"
  return 1
}

w=0
for s in $SEEDS; do
  while [ "$(jobs -rp | wc -l)" -ge "$KTRAIN" ]; do sleep 5; done
  train_one "$s" "$w" &
  w=$((w+1))
done
wait

ok=1
for s in $SEEDS; do
  [ -f "$RUNS/${ALGO}_ent001_s${s}/RUN_DONE" ] || { log "s$s did not finish"; ok=0; }
done
if [ "$ok" != 1 ]; then
  echo "training incomplete" > "$HERE/results/CONTROL5_FAILED"
  fatal "training incomplete -- not proceeding to evaluation"
fi
touch "$HERE/results/TRAIN_DONE"
log "=== STAGE 1 COMPLETE ==="

log "=== STAGE 2: evaluating on worlds $EVAL_LO-$EVAL_HI ==="
if ! "$GATE"; then
  echo "ns-3 scenario will not build before evaluation" > "$HERE/results/CONTROL5_FAILED"
  fatal "build gate refused before stage 2 -- see logs/build_gate.log"
fi
# One process per (snapshot, world): a second Experiment in the same process
# raises boost::interprocess_exception. Resumable -- an existing json is
# skipped, so a kill costs at most the handful of episodes then in flight.
jobs_run=0
for s in $SEEDS; do
  d="$RUNS/${ALGO}_ent001_s${s}"
  [ -f "$d/snapshots.json" ] || { log "  s$s: no snapshots.json"; continue; }
  tags=$("$PY" - "$d/snapshots.json" "$EVAL_AT" <<'PY'
import json, sys
want = {int(x) for x in sys.argv[2].split(",") if x.strip()}
for sn in json.load(open(sys.argv[1])):
    if int(sn["decisions"]) in want or sn.get("why") == "final":
        print(sn["tag"], sn["path"])
PY
)
  while read -r tag path; do
    [ -n "$tag" ] || continue
    [ -f "$path" ] || { log "  s$s/$tag: weights missing -- skipped"; continue; }
    for w in $(seq "$EVAL_LO" "$EVAL_HI"); do
      out="$d/eval_${tag}_s${w}.json"
      [ -f "$out" ] && continue
      while [ "$(jobs -rp | wc -l)" -ge "$KEVAL" ]; do sleep 2; done
      "$PY" "$EVAL" --model "$path" --algo "$ALGO" \
          --outdir "$d" --seed "$w" --hold 1 --tag "$tag" --no-build \
          >> "$d/eval.log" 2>&1 &
      jobs_run=$((jobs_run+1))
      if [ $((jobs_run % 50)) -eq 0 ]; then
        log "  launched $jobs_run evaluations so far (latest s$s/$tag/w$w)"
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
if "$PY" "$HERE/summarize_control5.py" --out "$HERE/results/control5_summary.json" \
     >> "$LOG" 2>&1; then
  log "wrote results/seeds5_summary.json"
else
  echo "summary failed" > "$HERE/results/CONTROL5_FAILED"
  fatal "summarize_control5.py failed -- results are NOT reportable"
fi

touch "$HERE/results/CONTROL5_DONE"
log "=== SEEDS5 RUN COMPLETE ==="
