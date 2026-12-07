#!/bin/bash
# ---------------------------------------------------------------------------
# # watch_seeds5.sh
#
# **What it is:** keeps this arm alive unattended, restarting it if
# progress stops.
#
# ## Why this file exists
#
# The stall test counts decisions across all cells plus finished evaluation
# files, and relaunches the driver if that total stops rising. An earlier
# watcher asked only whether the driver existed, which cannot see a hang.
#
# ## What it reads, and what it writes
#
# - **Reads** `progress.txt` totals and the evaluation count.
# - **Writes** `logs/nohup.log`.
# - **Relaunches** `run_seeds5.sh` through `relaunch.sh`, and exits on
#   `SEEDS5_DONE`.
#
# ## How to run it
#
# ```bash
# nohup ./watch_seeds5.sh > logs/watch.log 2>&1 &
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# watch_seeds5.sh -- keep run_seeds5.sh alive, unattended, indefinitely.
#
# THE LESSON THIS FILE ENCODES. A previous watcher checked "does the driver
# process exist?" and therefore could not see a HANG -- a driver blocked on a
# dead ns-3 child is alive by that test, and that cost three days. So the stall
# test here is PROGRESS-BASED: the total decision count across cells, plus the
# evaluation json count, must increase, or the driver is killed and relaunched.
#
# TWO OTHER TRAPS, BOTH PAID FOR ALREADY:
#  * `train_one "$s" "$w" &` forks subshells whose /proc/<pid>/cmdline and cwd
#    are IDENTICAL to the driver's. Counting matches finds 5 "drivers" when
#    there is one. driver_pid() returns the match whose PPid is NOT also a
#    match, which is the real driver.
#  * never `pkill -f` anything: a --stop built on it kills its own caller
#    (exit 144 is the signature). Kill by the pid we resolved.
#
# Progress files have no trailing newline, so `cat f1 f2 | awk` glues 278 and
# 275 into 278275. awk opens the files itself below.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNS="$HERE/results/runs"
LOG="$HERE/logs/watch.log"
PERIOD="${PERIOD:-300}"          # seconds between checks
STALL="${STALL:-5400}"           # 90 min with no progress at all = stalled
mkdir -p "$HERE/logs" "$HERE/results"

log(){ echo "$(date '+%F %T') [watch] $*" >> "$LOG"; }

# The real driver: argv[1] basename matches, cwd matches, and its parent is not
# itself a match (that one is a backgrounded function's subshell).
driver_pid(){
  local list="" p a1 ppid
  for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
    [ -r "/proc/$p/cmdline" ] || continue
    a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
    case "$a1" in
      */run_seeds5.sh|./run_seeds5.sh|run_seeds5.sh) ;;
      *) continue ;;
    esac
    [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ] || continue
    list="$list $p"
  done
  for p in $list; do
    ppid=$(awk '/^PPid:/{print $2}' "/proc/$p/status" 2>/dev/null)
    case " $list " in *" $ppid "*) continue ;; esac
    echo "$p"; return 0
  done
  return 1
}

# Kill the driver AND everything under it.
#
# WHY A PLAIN `kill $pid` IS NOT ENOUGH -- measured 3 Dec 2026. The driver runs
# train_one as backgrounded shell functions, which fork subshells carrying the
# driver's EXACT argv and cwd. Killing the driver alone reparents them to init,
# and then driver_pid() -- which deliberately picks the match whose parent is
# not also a match -- returns one of those orphans and reports a healthy
# driver. The watcher sat in that state for 45 minutes, twice, while orphaned
# trainers held /dev/shm segments and burned CPU on a build that could not
# work. 90 minutes of the day went to this, on top of the 5 h the build itself
# cost.
#
# Preferred path: the driver is launched with setsid, so its PGID is its own
# PID and `kill -- -PGID` takes the whole tree in one call without touching
# this watcher. Fallback, for a driver started some other way: kill it, then
# sweep the orphaned subshells by the same argv+cwd test, then the trainers by
# their --outdir.
kill_tree(){
  local pid="$1" pgid sig p a1
  pgid=$(awk '{print $5}' "/proc/$pid/stat" 2>/dev/null)
  if [ -n "${pgid:-}" ] && [ "$pgid" = "$pid" ]; then
    log "  killing process group $pgid (driver is its own group leader)"
    for sig in TERM KILL; do
      kill -"$sig" -- "-$pgid" 2>/dev/null
      [ "$sig" = TERM ] && sleep 20
    done
    return 0
  fi
  log "  driver $pid shares pgid ${pgid:-?}; killing it and sweeping orphans"
  kill -TERM "$pid" 2>/dev/null; sleep 20; kill -KILL "$pid" 2>/dev/null
  for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
    [ -r "/proc/$p/cmdline" ] || continue
    a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
    case "$a1" in
      */run_seeds5.sh|./run_seeds5.sh|run_seeds5.sh)
        [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ] || continue
        log "  sweeping orphaned subshell $p"; kill -KILL "$p" 2>/dev/null ;;
      *) ;;
    esac
    if tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q -- "--outdir $RUNS/"; then
      log "  sweeping orphaned trainer/evaluator $p"; kill -KILL "$p" 2>/dev/null
    fi
  done
}

# setsid, so kill_tree can take the group. relaunch.sh already launches the
# driver this way; the watcher used a bare `nohup ... &`, which put the driver
# in the WATCHER's process group and made a group kill suicide.
relaunch(){
  log "relaunching the driver"
  ( cd "$HERE" && setsid nohup ./run_seeds5.sh >> "$HERE/logs/nohup.log" 2>&1 & )
  sleep 15
  if pid=$(driver_pid); then log "relaunched as $pid"; else log "RELAUNCH FAILED"; fi
  last_change=$(date +%s)
}

# Total progress: decisions trained + evaluations scored. One number; if it has
# not moved in STALL seconds, nothing is happening.
progress(){
  local dec ev
  dec=$(awk '{t+=$1} END{print t+0}' "$RUNS"/*/progress.txt 2>/dev/null || echo 0)
  ev=$(ls "$RUNS"/*/eval_ck*_s*.json 2>/dev/null | wc -l)
  echo $((dec + ev))
}

log "watcher started (period=${PERIOD}s stall=${STALL}s)"
last=-1
last_change=$(date +%s)

while :; do
  if [ -f "$HERE/results/SEEDS5_DONE" ]; then
    log "SEEDS5_DONE -- watcher exiting"; exit 0
  fi
  if [ -f "$HERE/results/SEEDS5_FAILED" ]; then
    log "SEEDS5_FAILED -- watcher exiting, needs a human"; exit 1
  fi

  now=$(date +%s)
  cur=$(progress)
  if [ "$cur" != "$last" ]; then
    last=$cur; last_change=$now
  fi
  idle=$((now - last_change))

  if pid=$(driver_pid); then
    if [ "$idle" -ge "$STALL" ]; then
      log "driver $pid alive but NO PROGRESS for ${idle}s (at $cur) -- killing"
      kill_tree "$pid"
      # Wait for the tree to actually clear before relaunching, and relaunch in
      # THIS iteration. The old code killed, reset the stall clock and went back
      # to sleep, so an orphan masquerading as the driver bought itself another
      # full STALL window -- 45 min of nothing, twice, on 3 Dec.
      for _ in $(seq 1 36); do
        driver_pid >/dev/null 2>&1 || break
        sleep 5
      done
      if pid=$(driver_pid); then
        log "tree did NOT clear (pid $pid still matches) -- will retry next period"
        last_change=$(date +%s)
      else
        relaunch
      fi
    fi
  else
    log "no driver (progress $cur, idle ${idle}s)"
    relaunch
  fi

  sleep "$PERIOD"
done
