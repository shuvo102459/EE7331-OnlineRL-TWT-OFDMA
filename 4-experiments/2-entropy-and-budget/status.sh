#!/bin/bash
# ---------------------------------------------------------------------------
# # status.sh
#
# **What it is:** prints where this arm has got to. Read-only and safe to
# run at any time.
#
# ## Why this file exists
#
# A quick way to see progress without touching anything. It reports the
# real driver process rather than one of the subshells that share its
# command line, which is a distinction that matters when a backgrounded
# shell function inherits the parent's exact arguments.
#
# ## What it reads, and what it writes
#
# - **Reads** `progress.txt`, `RUN_DONE` and the stage markers.
# - **Writes** nothing; it prints a table of where every cell stands and the
#   exact command to get the numbers.
# - **Safe to run** at any time, including mid-training.
#
# ## How to run it
#
# ```bash
# ./status.sh
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# status.sh -- where the 4x-budget run has got to. Read-only, safe any time.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$HERE")"
RUNS="$HERE/results/runs"
TARGET="${TARGET:-13312}"

# Reports the real process, not one of its children. `train_one ... &` forks
# subshells with the driver's own command line and cwd, so during training
# five processes match "run_budget.sh"; the one whose parent is outside the
# matching set is the driver.
alive(){
  local p a1 ppid want="$1" list=""
  for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
    [ -r "/proc/$p/cmdline" ] || continue
    a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
    case "$a1" in */"$want"|./"$want"|"$want") ;; *) continue ;; esac
    [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ] && list="$list $p"
  done
  [ -n "$list" ] || return 1
  for p in $list; do
    ppid=$(awk '/^PPid:/{print $2}' "/proc/$p/status" 2>/dev/null)
    case " $list " in *" $ppid "*) continue ;; esac
    echo "$p"; return 0
  done
  echo "$list" | tr ' ' '\n' | grep -E '^[0-9]+$' | sort -n | head -1
  return 0
}

echo "=== processes ==="
if p=$(alive run_budget.sh);   then echo "  driver  : running (pid $p)"; else echo "  driver  : NOT running"; fi
if p=$(alive watch_budget.sh); then echo "  watchdog: running (pid $p)"; else echo "  watchdog: NOT running"; fi

echo
echo "=== training ==="
tot=0
for d in "$RUNS"/*/; do
  [ -d "$d" ] || continue
  n=$(basename "$d")
  v=0; [ -f "$d/progress.txt" ] && v=$(cat "$d/progress.txt" 2>/dev/null || echo 0)
  case "$v" in ''|*[!0-9]*) v=0 ;; esac
  tot=$((tot + v))
  mark="  "; [ -f "$d/RUN_DONE" ] && mark="OK"
  printf "  %-20s %6d / %d decisions  %3d%%  %s\n" \
         "$n" "$v" "$TARGET" "$((100 * v / TARGET))" "$mark"
done
echo "  ---------------------------------------------"
printf "  %-20s %6d decisions total\n" "all cells" "$tot"

echo
echo "=== evaluation ==="
nev=$(ls "$RUNS"/*/eval_ck*_s*.json 2>/dev/null | wc -l)
echo "  $nev evaluation json on disk"

echo
echo "=== markers ==="
for m in TRAIN_DONE EVAL_DONE BUDGET_DONE BUDGET_FAILED; do
  [ -e "$HERE/results/$m" ] && echo "  $m"
done
[ -f "$HERE/logs/.watch_state" ] && { echo; echo "=== watchdog ==="; sed 's/^/  /' "$HERE/logs/.watch_state"; }

echo
echo "=== last 6 driver lines ==="
tail -6 "$HERE/logs/budget.log" 2>/dev/null | sed 's/^/  /'
echo
echo "for the numbers:  $BASE/venv/bin/python $HERE/summarize_budget.py --out /tmp/s.json --scores"
