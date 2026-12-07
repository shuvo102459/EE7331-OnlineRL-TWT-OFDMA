#!/bin/bash
# ---------------------------------------------------------------------------
# # watch_budget.sh
#
# **What it is:** keeps this arm running, and notices the difference
# between working slowly and not working at all.
#
# ## Why this file exists
#
# Health here is defined as a number going up: decisions during training,
# finished files during evaluation. If neither moves for ninety minutes the
# driver is killed and relaunched.
#
# Asking only whether the driver exists cannot detect a hang, because a
# simulator that has stopped producing output keeps its parent alive
# indefinitely.
#
# ## What it reads, and what it writes
#
# - **Reads** `progress.txt` and the evaluation JSON count.
# - **Writes** `logs/driver_stdout.log`.
# - **Relaunches** `run_budget.sh` when no driver is running and
#   `BUDGET_DONE` is absent.
#
# ## How to run it
#
# ```bash
# nohup ./watch_budget.sh > logs/watch.log 2>&1 &
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# watch_budget.sh -- keeps run_budget.sh alive, and notices when it is alive
# but not working.
#
# WHY PROGRESS AND NOT PROCESS EXISTENCE. A watchdog that only asks "is the
# driver running" cannot see a hang: an ns-3 child that stops producing output
# keeps its parent alive forever, and this project has already lost three days
# to exactly that. So the only thing that counts as health here is a NUMBER
# going up -- decisions in a cell's progress.txt during training, evaluation
# json on disk during stage 2. Everything else is treated as a stall.
#
# WHY IT LIVES IN THE PROJECT. The previous watcher lived under /tmp, which is
# cleared at boot, so it died with the run it was watching. This one sits
# beside what it watches.
#
# IT CANNOT SURVIVE A REBOOT BY ITSELF -- nothing here may install a boot hook.
# After a reboot, run ../relaunch.sh once; it starts both the driver and this.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNS="$HERE/results/runs"
LOG="$HERE/logs/watch.log"
STATE="$HERE/logs/.watch_state"

EVERY="${EVERY:-300}"            # poll every 5 min
STALL="${STALL:-1800}"           # 30 min with no number moving = stalled
RELAUNCH_GAP="${RELAUNCH_GAP:-600}"

mkdir -p "$HERE/logs"
log(){ echo "$(date '+%F %T') [watch] $*" >> "$LOG"; }

# ---- single instance, by /proc and cwd (see run_budget.sh for why) ---------
me=$$
for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
  [ "$p" = "$me" ] && continue
  [ -r "/proc/$p/cmdline" ] || continue
  a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
  case "$a1" in
    */watch_budget.sh|./watch_budget.sh|watch_budget.sh) ;;
    *) continue ;;
  esac
  if [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ]; then
    log "another watcher is running (pid $p) -- exiting"; exit 0
  fi
done

# The DRIVER, not one of its children. `train_one ... &` forks a subshell whose
# /proc/<pid>/cmdline and cwd are identical to the driver's, so a naive match
# returns 5 processes during training and the first of them is usually a
# subshell. That matters: if the driver were killed and an orphan subshell
# survived, a naive check would report "driver alive" forever and this watcher
# would never relaunch -- the evaluation and summary stages would simply never
# run. The real driver is the matching process whose parent is NOT also a
# matching process.
driver_pid(){
  local p a1 ppid list=""
  for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
    [ -r "/proc/$p/cmdline" ] || continue
    a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
    case "$a1" in
      */run_budget.sh|./run_budget.sh|run_budget.sh) ;;
      *) continue ;;
    esac
    [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ] || continue
    list="$list $p"
  done
  [ -n "$list" ] || return 1
  for p in $list; do
    ppid=$(awk '/^PPid:/{print $2}' "/proc/$p/status" 2>/dev/null)
    case " $list " in *" $ppid "*) continue ;; esac
    echo "$p"; return 0
  done
  # Every match has a matching parent: a cycle cannot happen, but if the scan
  # raced a fork, report the lowest pid rather than claiming nothing is alive.
  echo "$list" | tr ' ' '\n' | grep -E '^[0-9]+$' | sort -n | head -1
  return 0
}

# Everything this experiment started, found by its OWN results path appearing
# in the command line. Never `pkill -f`: that matches the caller's own command
# line too, and a --stop built on it kills the shell that ran it (exit 144).
workers(){
  local p c
  for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
    [ -r "/proc/$p/cmdline" ] || continue
    c=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null)
    case "$c" in
      *"$RUNS"*) echo "$p" ;;
    esac
  done
}

# The health number: total decisions across cells, plus evaluation json. Either
# one rising means the run is working.
progress_now(){
  local total=0 v f
  for f in "$RUNS"/*/progress.txt; do
    [ -f "$f" ] || continue
    v=$(cat "$f" 2>/dev/null || echo 0)
    case "$v" in ''|*[!0-9]*) v=0 ;; esac
    total=$((total + v))
  done
  local nev
  nev=$(ls "$RUNS"/*/eval_ck*_s*.json 2>/dev/null | wc -l)
  echo $((total + nev))
}

log "watcher started (poll ${EVERY}s, stall ${STALL}s)"
last_val=-1
last_move=$(date +%s)
last_relaunch=0

while :; do
  if [ -f "$HERE/results/BUDGET_DONE" ]; then
    log "BUDGET_DONE -- watcher exiting"; exit 0
  fi

  now=$(date +%s)
  val=$(progress_now)
  if [ "$val" != "$last_val" ]; then
    last_val=$val
    last_move=$now
  fi
  stalled_for=$((now - last_move))

  if pid=$(driver_pid); then
    if [ "$stalled_for" -ge "$STALL" ]; then
      log "driver $pid alive but progress stuck at $val for ${stalled_for}s"
      for w in $(workers); do
        log "  killing stuck worker $w"
        kill -TERM "$w" 2>/dev/null
      done
      sleep 20
      for w in $(workers); do kill -KILL "$w" 2>/dev/null; done
      # The driver's own retry loop restarts the cell, and the trainer resumes
      # from its last checkpoint, so this costs at most CKPT_EVERY decisions.
      last_move=$(date +%s)
    fi
  else
    if [ $((now - last_relaunch)) -ge "$RELAUNCH_GAP" ]; then
      log "no driver running and no BUDGET_DONE -- relaunching"
      ( cd "$HERE" && nohup ./run_budget.sh >> "$HERE/logs/driver_stdout.log" 2>&1 & )
      last_relaunch=$now
      last_move=$(date +%s)
    fi
  fi

  echo "$(date '+%F %T') val=$val stalled_for=${stalled_for}s" > "$STATE"
  sleep "$EVERY"
done
