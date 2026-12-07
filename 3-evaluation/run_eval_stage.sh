#!/bin/bash
# ---------------------------------------------------------------------------
# # run_eval_stage.sh
#
# **What it is:** finds every trained model and scores it on all fifty
# evaluation worlds, unattended and resumably.
#
# ## Why this file exists
#
# Evaluation is thousands of simulator episodes, so like training it has to
# run on its own. This walks the results directory, and for each trained
# model loops over the fifty reserved worlds, invoking the scorer once per
# world.
#
# Because the scorer skips a world it has already written, the whole stage
# can be interrupted and restarted freely -- it picks up where it stopped
# rather than repeating work.
#
# ## What it reads, and what it writes
#
# - **Reads** each run's `manifest.json` and `model.zip` to decide which runs
#   are ready to score and which worlds are still missing.
# - **Writes** `eval.log` beside each run; the JSON files come from
#   `eval_online.py`.
# - **Run by** `run_rounds.sh`, and callable with `--status` to see progress.
#
# It is resumable by construction: an evaluation that already has its JSON is
# skipped, so interrupting and restarting costs only the world in flight.
#
# ## How to run it
#
# ```bash
# ./run_eval_stage.sh
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# =============================================================================
# run_eval_stage.sh -- evaluate every trained online policy, unattended.
# =============================================================================
# Walks results/runs/*/model.zip and scores each on the reserved evaluation
# seeds 90000-90049 through the PUBLISHED run_episode, so the json land
# drop-in comparable with the 12,550 offline/baseline files already on disk.
#
# RESUMABLE AT PER-SEED GRANULARITY. eval_online.py skips a seed whose json
# exists, so an interrupted stage continues instead of restarting. That is what
# makes this safe to call after every training round.
#
# SAME HAZARDS, SAME HANDLING as the training supervisor: no `pkill -f` (it
# matches the caller's own command line), /proc scans exclude self and
# ancestors by PID, /dev/shm/ev* is reaped, and K jobs run as independent OS
# processes because a daemonic pool worker may not spawn the simulator child.
#
#   ./run_eval_stage.sh              # run (blocks)
#   ./run_eval_stage.sh --status
# =============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HERE/venv/bin/python"
RUNS="$HERE/results/runs"
K="${EVAL_K:-4}"
HOLD_TAG="${HOLD_TAG:-h1}"
HOLD="${EVAL_HOLD:-1}"
NO_BUILD="${NO_BUILD:-1}"
LOG="$HERE/logs/eval_stage.log"
STALL_MIN="${EVAL_STALL_MIN:-45}"
# BOUNDED GIVE-UP. The loop below has no pass limit, so one episode that
# fails permanently -- an unloadable model, a world the simulator dies on --
# makes this stage run forever: the pass relaunches it, no json appears, and
# the stall killer changes nothing. run_rounds.sh BLOCKS on this call, so its
# completeness gate is never reached and the whole pipeline hangs with nothing
# reporting. A hang is worse than a failure. After this many minutes with no
# new json at all, the stage writes EVAL_BLOCKED and exits 1, which lets the
# driver name the short cells and fail loudly.
MAX_DRY_MIN="${EVAL_MAX_DRY_MIN:-180}"
# EVAL_GLOB limits the stage to a subset of runs, so one algorithm can be taken
# all the way to a table while the others are still training. Default: all.
GLOB="${EVAL_GLOB:-*}"
# EVAL_MIN_DEC is a SAFETY FLOOR, not a convenience. A run checkpoints model.zip
# every 256 agent steps, so a half-trained model.zip exists for every run that
# has merely started. Scoring one would put a policy into the table under a
# budget it never reached -- the table would misreport its own x-axis. Nothing
# is evaluated below this many credited decisions.
MIN_DEC="${EVAL_MIN_DEC:-0}"
mkdir -p "$HERE/logs"
export TF_CPP_MIN_LOG_LEVEL=3
NB=""; [ "$NO_BUILD" = "1" ] && NB="--no-build"

log(){ echo "$(date '+%F %T') [eval] $*" | tee -a "$LOG"; }

_keep(){ local k=":$$:" pp=$PPID
  while [ -n "$pp" ] && [ "$pp" -gt 1 ] 2>/dev/null; do
    k="$k$pp:"; pp=$(awk '{print $4}' "/proc/$pp/stat" 2>/dev/null); done; echo "$k"; }
nlive(){ local n=0 cl keep pid; keep=$(_keep)
  for q in /proc/[0-9]*; do pid=${q#/proc/}
    case "$keep" in *":$pid:"*) continue;; esac
    cl=$( { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null ) || continue
    case "$cl" in *eval_online.py*) n=$((n+1));; esac
  done; echo "$n"; }

dec_of(){
  grep -o '"decisions_done":[ ]*[0-9]*' "$1/manifest.json" 2>/dev/null |
    head -1 | grep -o '[0-9]*$'
}
# A run is evaluable once it has weights AND has credited >= MIN_DEC decisions.
eligible(){
  local d
  local n
  d="$1"
  [ -f "$d/model.zip" ] || return 1
  n=$(dec_of "$d")
  case "$n" in ''|*[!0-9]*) n=0;; esac
  [ "$n" -ge "$MIN_DEC" ] || return 1
  return 0
}
# Progress = total evaluation json written, over the SELECTED runs only, so the
# completion test and --status cannot disagree with the launch loop.
progress(){ ls "$RUNS"/$GLOB/eval_${HOLD_TAG}_s*.json 2>/dev/null | wc -l; }
n_models(){
  local n=0
  for d_ in "$RUNS"/$GLOB/; do
    [ -d "$d_" ] || continue
    eligible "$d_" && n=$((n+1))
  done
  echo "$n"
}

if [ "${1:-}" = "--status" ]; then
  echo "selection     glob=$GLOB  min_decisions=$MIN_DEC"
  echo "models        $(n_models)"
  echo "eval json     $(progress) / $(( $(n_models) * 50 ))"
  echo "evaluators    $(nlive) live"
  for d in "$RUNS"/$GLOB/; do
    [ -d "$d" ] || continue
    eligible "$d" || continue
    c=$(ls "$d"/eval_${HOLD_TAG}_s*.json 2>/dev/null | wc -l)
    printf "  %-24s %2d/50  (%s dec)\n" "$(basename "$d")" "$c" "$(dec_of "$d")"
  done
  exit 0
fi

log "=== start: K=$K hold=$HOLD tag=$HOLD_TAG glob=$GLOB min_dec=$MIN_DEC models=$(n_models) ==="
last=$(progress); last_move=$(date +%s); dry_since=$last_move

while :; do
  launched=0
  # One process per (model, seed). eval_online.py handles exactly one seed
  # because a second Experiment in the same process raises
  # boost::interprocess_exception::library_error -- the published evaluate.py
  # re-invokes itself per seed for the same reason.
  for d in "$RUNS"/$GLOB/; do
    [ -d "$d" ] || continue
    eligible "$d" || continue
    b=$(basename "$d"); algo="${b%%_*}"
    for S in $(seq 90000 90049); do
      [ -f "$d/eval_${HOLD_TAG}_s${S}.json" ] && continue
      # already in flight for this exact (dir, seed)?
      busy=0; keep=$(_keep)
      for q in /proc/[0-9]*; do pid=${q#/proc/}
        case "$keep" in *":$pid:"*) continue;; esac
        cl=$( { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null ) || continue
        case "$cl" in *"--outdir $d --hold"*"--seed $S "*) busy=1; break;;
                      *"--seed $S "*"--outdir $d"*) busy=1; break;; esac
      done
      [ "$busy" = 1 ] && continue
      while [ "$(nlive)" -ge "$K" ]; do sleep 20 9>&-; done
      setsid nohup "$PY" "$HERE/code/eval_online.py" \
          --model "$d/model.zip" --algo "$algo" --outdir "$d" \
          --hold "$HOLD" --seed "$S" --tag "$HOLD_TAG" $NB \
          >> "$d/eval.log" 2>&1 &
      launched=$((launched+1))
      sleep 4
    done
  done
  # wait for the last batch before judging completion
  while [ "$(nlive)" -gt 0 ]; do sleep 20 9>&-; done

  # done when every model has 50 json
  all=1
  for d in "$RUNS"/$GLOB/; do
    [ -d "$d" ] || continue
    eligible "$d" || continue
    c=$(ls "$d"/eval_${HOLD_TAG}_s*.json 2>/dev/null | wc -l)
    [ "$c" -ge 50 ] || { all=0; break; }
  done
  if [ "$all" = 1 ] && [ "$(n_models)" -gt 0 ]; then
    log "ALL MODELS EVALUATED: $(progress) json"
    exit 0
  fi

  sleep 300 9>&-
  now=$(progress); t=$(date +%s)
  if [ "$now" -gt "$last" ]; then
    log "ok  $now json"; last=$now; last_move=$t; dry_since=$t
  else
    if [ $(( (t - dry_since) / 60 )) -ge "$MAX_DRY_MIN" ]; then
      why="no new json for $(( (t - dry_since) / 60 ))m at $now/$(( $(n_models) * 50 )); giving up"
      log "GIVING UP: $why"
      echo "$why" > "$HERE/results/EVAL_BLOCKED"
      exit 1
    fi
    mins=$(( (t - last_move) / 60 ))
    [ "$launched" -gt 0 ] && last_move=$t
    log "no new json for ${mins}m at $now"
    if [ "$mins" -ge "$STALL_MIN" ]; then
      log "STALLED ${mins}m -- killing evaluators and their simulators"
      keep=$(_keep)
      for q in /proc/[0-9]*; do pid=${q#/proc/}
        case "$keep" in *":$pid:"*) continue;; esac
        cl=$( { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null ) || continue
        case "$cl" in *eval_online.py*) kill "$pid" 2>/dev/null;; esac
      done
      for q in /proc/[0-9]*; do
        ex=$(readlink "$q/exe" 2>/dev/null) || continue
        case "$ex" in *scenario4*) ;; *) continue;; esac
        { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null | grep -q "segName=ev" && kill "${q#/proc/}" 2>/dev/null
      done
      sleep 5 9>&-
      for f in /dev/shm/ev*; do [ -e "$f" ] && rm -f "$f"; done
      last_move=$(date +%s)
    fi
  fi
done
