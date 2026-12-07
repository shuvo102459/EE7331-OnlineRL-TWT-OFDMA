#!/bin/bash
# ---------------------------------------------------------------------------
# # status.sh
#
# **What it is:** prints what this arm is doing. Read-only; changes
# nothing.
#
# ## Why this file exists
#
# A safe progress check: how many decisions each seed has spent, and how
# many evaluation files have landed.
#
# ## What it reads, and what it writes
#
# - **Reads** the stage markers and every run's `progress.txt`.
# - **Writes** nothing; prints the stage, the per-seed state and which file
#   changed most recently -- the quickest way to tell a slow run from a stuck
#   one.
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

# status.sh -- read-only. Prints what the five-seed run is doing. Changes nothing.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$HERE")"
RUNS="$HERE/results/runs"
TARGET="${TARGET:-13312}"

alive(){
  local p a1 list="" ppid
  for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
    [ -r "/proc/$p/cmdline" ] || continue
    a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
    case "$a1" in */"$1"|./"$1"|"$1") ;; *) continue ;; esac
    [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ] || continue
    list="$list $p"
  done
  # the real one is the match whose parent is not also a match
  for p in $list; do
    ppid=$(awk '/^PPid:/{print $2}' "/proc/$p/status" 2>/dev/null)
    case " $list " in *" $ppid "*) continue ;; esac
    echo "$p"; return 0
  done
  return 1
}

echo "five-seed confirmation -- A2C, ent_coef = 0.10, target $TARGET decisions"
echo "============================================================"
if   [ -f "$HERE/results/SEEDS5_DONE" ];   then echo "state:   COMPLETE"
elif [ -f "$HERE/results/SEEDS5_FAILED" ]; then echo "state:   FAILED -- needs a human"
                                                cat "$HERE/results/SEEDS5_FAILED"
elif [ -f "$HERE/results/EVAL_DONE" ];     then echo "state:   evaluation done, summarising"
elif [ -f "$HERE/results/TRAIN_DONE" ];    then echo "state:   STAGE 2, evaluating"
else                                            echo "state:   STAGE 1, training"
fi

if p=$(alive run_seeds5.sh); then echo "driver:  running (pid $p)"
else echo "driver:  NOT running"; fi

# Freshness, not just liveness. On 3 Dec this script said "STAGE 1, training"
# with a live driver and a live watcher for five hours while every episode was
# timing out against a corrupt ninja deps log and the decision count had not
# moved since 06:06. A process being alive is not evidence that it is working.
newest=$(ls -t "$RUNS"/*/progress.txt "$RUNS"/*/eval_ck*_s*.json 2>/dev/null | head -1)
if [ -n "${newest:-}" ]; then
  age=$(( $(date +%s) - $(stat -c '%Y' "$newest" 2>/dev/null || date +%s) ))
  if   [ "$age" -lt 900 ];  then echo "progress: fresh (last change ${age}s ago)"
  elif [ "$age" -lt 2700 ]; then echo "progress: SLOW -- last change $((age/60)) min ago"
  else echo "progress: STALLED -- last change $((age/60)) min ago  <-- check logs/build_gate.log and the newest train.log"
  fi
else
  echo "progress: nothing written yet"
fi
if p=$(alive watch_seeds5.sh); then echo "watcher: armed (pid $p)"
else echo "watcher: NOT armed  <-- ./watch_seeds5.sh &"; fi

echo
printf "%-10s %9s %7s   %s\n" "seed" "decisions" "eval" "state"
for s in 43 44 45 46; do
  d="$RUNS/a2c_ent010_s$s"
  nd=0; [ -f "$d/progress.txt" ] && nd=$(cat "$d/progress.txt" 2>/dev/null || echo 0)
  ne=$(ls "$d"/eval_ck*_s*.json 2>/dev/null | wc -l)
  st="training"
  [ -f "$d/RUN_DONE" ] && st="trained"
  [ -d "$d" ] || st="not started"
  printf "%-10s %9s %7s   %s\n" "s$s" "$nd" "$ne" "$st"
done
echo
nd=$(awk '{t+=$1} END{print t+0}' "$RUNS"/*/progress.txt 2>/dev/null || echo 0)
echo "total: ${nd:-0} of $((TARGET*4)) decisions trained"
echo "       $(ls "$RUNS"/*/eval_ck*_s*.json 2>/dev/null | wc -l) of 400 evaluation episodes scored"
echo
echo "anchor (seed 42, already finished, read-only):"
echo "       budget/results/runs/a2c_ent010_s42 -- 4.420 J/Mb/s"
echo
echo "log:   tail -f $HERE/logs/seeds5.log"
