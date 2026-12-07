#!/bin/bash
# ---------------------------------------------------------------------------
# # supervise_online.sh
#
# **What it is:** runs the whole training grid unattended, keeping a fixed
# number of jobs in flight and surviving reboots.
#
# ## Why this file exists
#
# The full grid is sixty training runs, each a few hours of simulator time,
# so it cannot be babysat. This script keeps a work queue of jobs, runs a
# few at a time, and recomputes what is left on every pass.
#
# All of its state lives on disk in each job's `manifest.json`. That is
# what lets it survive a reboot, a killed process or a hung simulator:
# nothing is remembered in the driver's own memory, so restarting it loses
# nothing.
#
# ## What happens when it runs, step by step
#
# 1. Lists every (algorithm, reward, seed) job the grid needs.
# 2. Reads each job's manifest to see whether it is finished, partly done or
#    not started.
# 3. Launches up to K unfinished jobs as independent processes and waits.
# 4. Repeats until every job reports its full budget spent.
#
# ## What it reads, and what it writes
#
# - **Reads** each run's `progress.txt`, falling back to `manifest.json`.
# - **Writes** `stdout.log` beside each run.
# - **Runs** `train_online.py`, restarting it when it stalls.
# - **Run by** `run_rounds.sh`.
#
# The stall check is based on **progress**, not on whether the process exists.
# A hung run still has a live process, and a watchdog that only checks for one
# will watch it hang forever -- that mistake cost three days here.
#
# ## How to run it
#
# ```bash
# ./supervise_online.sh                 # start or resume the grid
# WORKERS=4 ./supervise_online.sh       # choose how many run at once
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# =============================================================================
# supervise_online.sh -- run the online training grid unattended and resumably.
# =============================================================================
# One work queue of (algo, reward, seed) jobs, K in flight, each job its own OS
# process. Survives a reboot, a kill -9, a hung simulator and a full machine
# restart, because ALL state lives on disk in each job's manifest.json and the
# driver recomputes what is left every pass.
#
#   ./supervise_online.sh                 # run (blocks; use nohup/setsid)
#   ./supervise_online.sh --status        # progress
#   ./supervise_online.sh --stop          # stop, leave all progress intact
#
# DESIGN NOTES, each one paid for earlier in this project:
#
#  * PROGRESS-BASED WATCHDOG. A process-existence check cannot see a hang: the
#    simulator sits there alive holding its segment forever. Staleness is judged
#    only by whether total decisions across all manifests is rising.
#  * NEVER `pkill -f`. The pattern matches the command line of the shell running
#    --stop and of its ancestors, so pkill kills its own caller and the real
#    targets survive (observed: exit 144, three simulators left running). Self
#    and ancestors are excluded by PID and matching is done over /proc.
#  * flock ON A DESCRIPTOR IS INHERITED BY CHILDREN. An orphan can hold it after
#    the parent dies and then every relaunch exits silently as "already
#    running", so every sleep in a child closes fd 9 (`9>&-`).
#  * RESUME IS THE NORMAL PATH, not an error path. train_online.py reads its own
#    manifest and trains only the remaining decisions, so re-running a finished
#    job is a no-op and re-running a half-done job continues it. That is also
#    what makes 25k -> 50k -> 100k a resume rather than a re-run.
#  * NEVER invoke `./ns3` by hand while this is running: it contends for the
#    build lock and stalls a live episode for tens of minutes. Observed.
# =============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HERE/venv/bin/python"
RUNS="$HERE/results/runs"
LOCK="$HERE/run/online.lock"
STATE="$HERE/run/online.state"
OUT="$HERE/logs/supervisor.log"

ALGOS="${ALGOS:-ppo a2c dqn}"
REWARDS="${REWARDS:-eq1 balanced energy throughput}"
SEEDS="${SEEDS:-42 43 44}"
TARGET="${TARGET:-10000}"          # decisions per run
HOLD="${HOLD:-1}"
K="${K:-4}"                        # concurrent jobs
NO_BUILD="${NO_BUILD:-auto}"       # auto reads results/phase2_use_no_build.txt
CHECK_MIN="${CHECK_MIN:-10}"
STALL_MIN="${STALL_MIN:-60}"       # one episode can legitimately take ~6 min
MAX_PASSES="${MAX_PASSES:-500}"

mkdir -p "$HERE/run" "$HERE/logs" "$RUNS"
export TF_CPP_MIN_LOG_LEVEL=3

if [ "$NO_BUILD" = "auto" ]; then
  if [ -f "$HERE/results/phase2_use_no_build.txt" ] &&
     [ "$(cat "$HERE/results/phase2_use_no_build.txt")" = "1" ]; then
    NO_BUILD=1
  else
    NO_BUILD=0
  fi
fi
NB_FLAG=""; [ "$NO_BUILD" = "1" ] && NB_FLAG="--no-build"

log(){ echo "$(date '+%F %T') $*" >> "$OUT"; }
jobdir(){ echo "$RUNS/${1}_${2}_s${3}"; }

# Total decisions across all runs. Reads progress.txt, which train_online.py
# updates DURING learn(); the manifest is only written when a run finishes, so
# relying on it alone makes a healthy 76-minute run look stalled and gets it
# killed and restarted forever.
progress(){
  local t=0 d
  for d_ in "$RUNS"/*/; do
    [ -d "$d_" ] || continue
    if [ -f "$d_/progress.txt" ]; then
      d=$(cat "$d_/progress.txt" 2>/dev/null)
    elif [ -f "$d_/manifest.json" ]; then
      d=$(grep -o '"decisions_done":[ ]*[0-9]*' "$d_/manifest.json" | head -1 | grep -o '[0-9]*$')
    else
      d=0
    fi
    case "$d" in ''|*[!0-9]*) d=0;; esac
    t=$((t + d))
  done
  echo "$t"
}
# COUNTED OVER THE GRID, NOT OVER THE DIRECTORY LISTING. `ls */RUN_DONE` counts
# every run directory on disk, including cells that belong to a DIFFERENT seed
# phase: once the 5-seed phase has created results/runs/*_s45 and *_s46, a
# re-entered 3-seed phase would see up to 60 RUN_DONE markers against its
# TOT=36 and declare the grid complete while its own cells were still training.
# The completion condition has to be stated over the grid that was promised,
# which is the same lesson the budget verifier and the starved queue both
# taught: never let "what happens to be on disk" stand in for "what was asked
# for".
n_done(){
  local n=0 a r s
  for a in $ALGOS; do for r in $REWARDS; do for s in $SEEDS; do
    [ -f "$(jobdir "$a" "$r" "$s")/RUN_DONE" ] && n=$((n+1))
  done; done; done
  echo "$n"
}
n_blocked(){
  local n=0 a r s
  for a in $ALGOS; do for r in $REWARDS; do for s in $SEEDS; do
    [ -f "$(jobdir "$a" "$r" "$s")/RUN_BLOCKED" ] && n=$((n+1))
  done; done; done
  echo "$n"
}
# `pgrep -c` prints 0 and EXITS 1 when nothing matches, so a `|| echo 0`
# fallback emits "0\n0" and every numeric test on it dies with "integer
# expression expected". So count over /proc.
#
# AND exclude self + ancestors by PID. A scan for a pattern matches the command
# line of the shell RUNNING the scan and of any wrapper that invoked it --
# observed here reporting "trainers 1 live" with no trainer alive, because the
# invoking command line happened to contain the pattern. This is the same hazard
# that makes `pkill -f` kill its own caller, and it applies to READ-ONLY counting
# just as much as to killing.
_keep_pids(){
  local k=":$$:" pp=$PPID
  while [ -n "$pp" ] && [ "$pp" -gt 1 ] 2>/dev/null; do
    k="$k$pp:"; pp=$(awk '{print $4}' "/proc/$pp/stat" 2>/dev/null)
  done
  echo "$k"
}
n_total(){ local n=0; for a in $ALGOS; do for r in $REWARDS; do for s in $SEEDS; do n=$((n+1)); done; done; done; echo "$n"; }
nlive(){
  local n=0 cl keep pid
  keep=$(_keep_pids)
  for q in /proc/[0-9]*; do
    pid=${q#/proc/}
    case "$keep" in *":$pid:"*) continue;; esac
    cl=$( { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null ) || continue
    case "$cl" in *train_online.py*) n=$((n+1));; esac
  done
  echo "$n"
}

# ── --status ────────────────────────────────────────────────────────────────
if [ "${1:-}" = "--status" ]; then
  tot=$(n_total); don=$(n_done)
  echo "grid         $ALGOS x $REWARDS x $SEEDS  target=$TARGET hold=$HOLD K=$K no_build=$NO_BUILD"
  echo "runs done    $don / $tot"
  echo "decisions    $(progress) / $((tot*TARGET))"
  n=0; for q in /proc/[0-9]*; do ex=$(readlink "$q/exe" 2>/dev/null)||continue
    case "$ex" in *scenario4*) n=$((n+1));; esac; done
  echo "simulators   $n live"
  echo "trainers     $(nlive) live"
  echo "shm segs     $(ls /dev/shm 2>/dev/null | grep -c '^on')"
  [ -f "$STATE" ] && echo "passes       $(cat "$STATE")"
  echo "log          tail -f $OUT"
  exit 0
fi

# ── --stop ──────────────────────────────────────────────────────────────────
if [ "${1:-}" = "--stop" ]; then
  SELF=$$; KEEP=":$SELF:"; pp=$PPID
  while [ -n "$pp" ] && [ "$pp" -gt 1 ] 2>/dev/null; do
    KEEP="$KEEP$pp:"; pp=$(awk '{print $4}' "/proc/$pp/stat" 2>/dev/null)
  done
  kill_matching(){
    for q in /proc/[0-9]*; do
      pid=${q#/proc/}
      case "$KEEP" in *":$pid:"*) continue;; esac
      cl=$( { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null ) || continue
      case "$cl" in *"$1"*) kill "$pid" 2>/dev/null;; esac
    done
  }
  kill_matching "supervise_online.sh"
  kill_matching "train_online.py"
  # This arm's simulators only, matched by ITS segment prefix, so a concurrent
  # arm elsewhere on the box is never touched.
  for q in /proc/[0-9]*; do
    ex=$(readlink "$q/exe" 2>/dev/null) || continue
    case "$ex" in *scenario4*) ;; *) continue;; esac
    { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null | grep -q "segName=on" && kill "${q#/proc/}" 2>/dev/null
  done
  sleep 3
  command -v fuser >/dev/null && fuser -k "$LOCK" 2>/dev/null
  for f in /dev/shm/on*; do [ -e "$f" ] && rm -f "$f"; done
  echo "stopped; $(progress) decisions and $(n_done) finished runs are intact under $RUNS"
  exit 0
fi

# ── supervise ───────────────────────────────────────────────────────────────
exec 9>"$LOCK"
flock -n 9 || { echo "another supervisor holds $LOCK"; exit 0; }

TOT=$(n_total)
log "=== supervisor pid $$ start: $TOT runs, target=$TARGET hold=$HOLD K=$K no_build=$NO_BUILD ==="
pass=0; last=$(progress); last_move=$(date +%s)

while :; do
  pass=$((pass+1)); echo "$pass" > "$STATE"
  if [ "$pass" -gt "$MAX_PASSES" ]; then log "giving up after $pass passes"; exit 1; fi

  # Launch up to K jobs that are not finished, not blocked, and not running.
  #
  # LEAST-PROGRESS-FIRST, NOT FIXED GRID ORDER. A fixed (algo,reward,seed) walk
  # that `break`s at capacity STARVES THE TAIL OF THE QUEUE: every pass refills
  # K from the front, so the pass always ends at the same cell and the ones
  # behind it are never reached. Measured here: 7 of 36 cells (dqn x
  # energy/throughput, and dqn/balanced/s44) were never launched ONCE in 3.5
  # days, while the front of the queue was relaunched ~290 times each. Sorting
  # candidates by decisions-so-far makes an untouched run the highest-priority
  # candidate, so starvation is structurally impossible rather than unlikely.
  #
  # The list goes through a FILE, not a pipe: `... | while read` runs the body
  # in a subshell, where `break` would not leave the pass and the launch
  # bookkeeping would be discarded on exit.
  CAND="$HERE/run/candidates.txt"
  for a in $ALGOS; do for r in $REWARDS; do for s in $SEEDS; do
      d=$(jobdir "$a" "$r" "$s")
      [ -f "$d/RUN_DONE" ] && continue
      [ -f "$d/RUN_BLOCKED" ] && continue
      p=0
      [ -f "$d/progress.txt" ] && p=$(cat "$d/progress.txt" 2>/dev/null)
      case "$p" in ''|*[!0-9]*) p=0;; esac
      echo "$p $a $r $s"
  done; done; done | sort -n -k1,1 > "$CAND"

  while read -r p a r s; do
    [ -z "${a:-}" ] && continue
    d=$(jobdir "$a" "$r" "$s")
    # same self-match hazard: match over /proc, excluding self and ancestors
    busy=0; keep=$(_keep_pids)
    for q in /proc/[0-9]*; do
      pid=${q#/proc/}
      case "$keep" in *":$pid:"*) continue;; esac
      cl=$( { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null ) || continue
      case "$cl" in *"train_online.py --algo $a --reward $r --seed $s "*) busy=1; break;; esac
    done
    [ "$busy" = 1 ] && continue
    live=$(nlive)
    [ "$live" -ge "$K" ] && break
    mkdir -p "$d"
    log "launch $a/$r/s$s  (live=$live, at $p dec)"
    setsid nohup "$PY" "$HERE/code/train_online.py" \
        --algo "$a" --reward "$r" --seed "$s" \
        --target-decisions "$TARGET" --hold "$HOLD" \
        --outdir "$d" --worker "$((RANDOM % 100))" $NB_FLAG \
        >> "$d/stdout.log" 2>&1 &
    sleep 15   # stagger: K simultaneous ns-3 launches contend for the build dir
  done < "$CAND"

  nblocked=$(n_blocked)
  if [ "$(n_done)" -ge "$TOT" ]; then
    log "ALL $TOT RUNS COMPLETE at $(progress) decisions"
    echo "1" > "$HERE/results/ONLINE_STAGE_DONE"
    log "=== supervisor exiting ==="
    exit 0
  elif [ "$(( $(n_done) + nblocked ))" -ge "$TOT" ]; then
    # Every run has either finished or given up. Do NOT write
    # ONLINE_STAGE_DONE: an incomplete grid must never flow into evaluation and
    # aggregation as though it were a complete one. Fail loudly instead.
    log "STOPPING: $(n_done)/$TOT done but $nblocked BLOCKED -- the grid is"
    log "  incomplete, so ONLINE_STAGE_DONE is withheld and no table is built."
    for b in "$RUNS"/*/RUN_BLOCKED; do
      [ -f "$b" ] && log "  blocked: $(basename "$(dirname "$b")") -- $(cat "$b")"
    done
    exit 1
  fi

  sleep $((CHECK_MIN * 60)) 9>&-
  now=$(progress); t=$(date +%s)
  if [ "$now" -gt "$last" ]; then
    log "ok  decisions=$now/$((TOT*TARGET))  runs_done=$(n_done)/$TOT"
    last=$now; last_move=$t
  else
    mins=$(( (t - last_move) / 60 ))
    log "no progress for ${mins}m at $now decisions"
    if [ "$mins" -ge "$STALL_MIN" ]; then
      log "STALLED ${mins}m -- killing trainers and their simulators; manifests keep all progress"
      for q in /proc/[0-9]*; do
        pid=${q#/proc/}; [ "$pid" = "$$" ] && continue
        cl=$( { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null ) || continue
        case "$cl" in *train_online.py*) kill "$pid" 2>/dev/null;; esac
      done
      for q in /proc/[0-9]*; do
        ex=$(readlink "$q/exe" 2>/dev/null) || continue
        case "$ex" in *scenario4*) ;; *) continue;; esac
        { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null | grep -q "segName=on" && kill "${q#/proc/}" 2>/dev/null
      done
      sleep 5 9>&-
      for f in /dev/shm/on*; do [ -e "$f" ] && rm -f "$f"; done
      last_move=$(date +%s)
    fi
  fi
done
