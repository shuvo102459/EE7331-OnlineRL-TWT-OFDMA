#!/bin/bash
# ---------------------------------------------------------------------------
# # relaunch.sh
#
# **What it is:** brings the search back up after it is killed, using
# transient systemd units so an editor shutdown cannot take it down again.
#
# ## Why this file exists
#
# This arm died once with the search three-quarters finished, taking the
# driver, the watchdog and every simulator with it -- even though all three
# had been started with `setsid nohup`.
#
# The reason is that `setsid` detaches the session but not the control
# group. The shell these were launched from lives inside the editor's own
# scope, and when that scope is torn down everything in the group is killed
# regardless of session.
#
# The fix is to launch each component as its own transient user unit, which
# creates a sibling scope that survives the editor. That is what this
# script does.
#
# ## What it reads, and what it writes
#
# - **Reads** `results/BANDIT_DONE`.
# - **Writes** nothing of its own.
# - **Restarts** `run_bandit.sh`, `watch_bandit.sh` and `progress_poker.sh`
#   if they are missing and the arm is unfinished.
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

# relaunch.sh -- bring the bandit pipeline back up after it is killed.
#
# WHY NOT setsid. The run died at ~18:55 on 4 Dec with R4 at 117/300, taking the
# driver, the watchdog, the poker and every simulator with it, although all
# three had been launched with `setsid nohup`. setsid detaches the SESSION; it
# does not leave the CGROUP. This shell lives in
#   /user.slice/.../app.slice/app-com.microsoft.VSCode-NNNN.scope
# and when the editor's scope is torn down systemd kills the whole cgroup,
# setsid or not. That is the failure mode, and no amount of nohup fixes it.
#
# So each process goes into its OWN transient systemd unit, a sibling scope
# under app.slice rather than a child of the editor's. Tearing down the editor
# now cannot reach them. (A REBOOT still can: boot persistence is not available
# on this machine, so after a restart run this script by hand.)
#
# ARGV MATTERS. The units run `/bin/bash ./run_bandit.sh`, not the script as
# argv[0], because every single-instance guard here -- and the watchdog's
# driver_pid() -- identifies a process by the basename of argv[1] plus its cwd.
# Launched as `--working-directory=... ./run_bandit.sh` the argv would be
# [./run_bandit.sh] with NOTHING in argv[1], the guards would match nothing,
# the watchdog would never find the driver, and a second launch would start a
# duplicate. The `/bin/bash <script>` form reproduces exactly what the old
# `setsid nohup ./run_bandit.sh` produced.
#
# Safe to run at any time: the guards make every component a no-op if its twin
# is already up, the trainer resumes from the episode jsons on disk, and each
# exits immediately when the work is done.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$HERE/logs"
log(){ echo "$(date '+%F %T') [relaunch] $*" | tee -a "$HERE/logs/relaunch.log"; }

if [ -f "$HERE/results/BANDIT_DONE" ]; then
  log "BANDIT_DONE is present -- nothing to relaunch"; exit 0
fi

# Is a component already up? Match argv[1]'s basename and confirm the cwd --
# note `basename --`: a `bash -c '...'` process has argv[1] = "-c", and plain
# `basename -c` is an unrecognised OPTION, not a path. It errors, prints
# nothing, and the test that depends on it then quietly reads as "no match".
# `pgrep -x bash` never lists a shebang script, and `pgrep -f` counts any
# subshell whose command line merely mentions the file.
alive(){
  local want="$1" p a1 pp pa1
  for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
    [ -r "/proc/$p/cmdline" ] || continue
    a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
    [ "$(basename -- "${a1:-x}" 2>/dev/null)" = "$want" ] || continue
    # A backgrounded function clones the driver's exact argv and cwd, so a bare
    # name match over-counts. Skip any process whose PARENT is also a match:
    # that one is a worker subshell, not the component itself.
    pp=$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null)
    pa1=$(tr '\0' '\n' < "/proc/${pp:-0}/cmdline" 2>/dev/null | sed -n '2p')
    [ "$(basename -- "${pa1:-x}" 2>/dev/null)" = "$want" ] && continue
    [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ] && { echo "$p"; return 0; }
  done
  return 1
}

start(){
  local unit="$1" script="$2" logfile="$3" pid
  if pid=$(alive "$script"); then
    log "$script already running (pid $pid) -- leaving it alone"; return 0
  fi
  # --collect so a unit that has exited does not linger and block the next
  # launch under the same name.
  if systemd-run --user --collect --unit="$unit" \
       --working-directory="$HERE" \
       --property="StandardOutput=append:$HERE/logs/$logfile" \
       --property="StandardError=append:$HERE/logs/$logfile" \
       /bin/bash "./$script" >/dev/null 2>&1; then
    log "started $script as $unit"
  else
    # Fall back to the old behaviour rather than leave the arm down. It will not
    # survive a teardown, but a running pipeline beats a stopped one.
    log "systemd-run FAILED for $script -- falling back to setsid"
    ( cd "$HERE" && setsid nohup /bin/bash "./$script" >> "$HERE/logs/$logfile" 2>&1 & )
  fi
}

start twt-bandit-driver run_bandit.sh      nohup.log
start twt-bandit-poker  progress_poker.sh  poker.nohup
start twt-bandit-watch  watch_bandit.sh    watch.nohup
log "all three components accounted for"
