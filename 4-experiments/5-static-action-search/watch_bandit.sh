#!/bin/bash
# ---------------------------------------------------------------------------
# # watch_bandit.sh
#
# **What it is:** a progress-based watchdog for the search.
#
# ## Why this file exists
#
# It reads the episode count out of a progress file and relaunches the
# driver if that count stops moving. Process existence is not health: the
# driver and all its simulator children can be alive while nothing
# advances, which is the failure that cost this project three days.
#
# ## What it reads, and what it writes
#
# - **Reads** the evaluation count and `results/BANDIT_DONE`.
# - **Writes** its watch log.
# - **Relaunches** `run_bandit.sh` when the driver disappears.
#
# ## How to run it
#
# ```bash
# nohup ./watch_bandit.sh > logs/watch.log 2>&1 &
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# watch_bandit.sh -- progress-based watchdog for the bandit run.
#
# PROGRESS-BASED, NOT PROCESS-BASED. A process-existence check cannot see a
# hang: the driver and its episode children can all be alive while nothing
# advances, which is exactly the failure that cost this project three days. The
# only trustworthy signal is whether results/progress.txt's episode count has
# moved, so that is what this reads.
#
# After a reboot, from this directory:
#     setsid nohup ./watch_bandit.sh >> logs/watch.nohup 2>&1 &
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="$HERE/logs/watch.log"
PROG="$HERE/results/progress.txt"
PERIOD="${PERIOD:-300}"
STALL="${STALL:-5400}"

mkdir -p "$HERE/logs"
log(){ echo "$(date '+%F %T') [watch] $*" | tee -a "$LOG"; }

me=$$
for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
  [ "$p" = "$me" ] && continue
  [ -r "/proc/$p/cmdline" ] || continue
  a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
  case "$(basename "$a1" 2>/dev/null)" in watch_bandit.sh) ;; *) continue ;; esac
  if [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ]; then
    log "another watcher is already running (pid $p) -- exiting"; exit 0
  fi
done

driver_pid(){
  for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
    [ -r "/proc/$p/cmdline" ] || continue
    a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
    case "$(basename "$a1" 2>/dev/null)" in run_bandit.sh) ;; *) continue ;; esac
    # A backgrounded function clones the driver's exact argv and cwd, so pick
    # the one whose PARENT is not also a match -- that is the real driver.
    ppid=$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null)
    pa1=$(tr '\0' '\n' < "/proc/$ppid/cmdline" 2>/dev/null | sed -n '2p')
    case "$(basename "$pa1" 2>/dev/null)" in run_bandit.sh) continue ;; esac
    if [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ]; then
      echo "$p"; return 0
    fi
  done
  return 1
}

log "watching (period ${PERIOD}s, stall ${STALL}s)"
last=""; last_t=$(date +%s)
while true; do
  [ -f "$HERE/results/BANDIT_DONE" ] && { log "BANDIT_DONE -- watcher exiting"; exit 0; }
  [ -f "$HERE/results/BANDIT_FAILED" ] && { log "BANDIT_FAILED -- watcher exiting"; exit 1; }
  cur=$(grep -o 'episodes=[0-9]*' "$PROG" 2>/dev/null | tail -1)
  now=$(date +%s)
  if [ "$cur" != "$last" ] && [ -n "$cur" ]; then
    last="$cur"; last_t=$now
  elif [ $((now - last_t)) -ge "$STALL" ]; then
    pid=$(driver_pid || true)
    if [ -n "${pid:-}" ]; then
      log "STALLED at '$cur' for $((now-last_t))s -- killing driver group $pid"
      kill -- -"$(ps -o pgid= -p "$pid" | tr -d ' ')" 2>/dev/null
      sleep 20
    else
      log "STALLED at '$cur' and no driver running -- relaunching"
    fi
    cd "$HERE" && setsid nohup ./run_bandit.sh >> logs/nohup.log 2>&1 &
    log "relaunched"
    last_t=$(date +%s)
  fi
  sleep "$PERIOD"
done
