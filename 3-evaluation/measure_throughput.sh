#!/bin/bash
# ---------------------------------------------------------------------------
# # measure_throughput.sh
#
# **What it is:** measures how many decisions per second the simulator can
# actually deliver, and how that scales with parallel workers.
#
# ## Why this file exists
#
# The training budget in this study is 3,328 decisions rather than the
# millions typical of reinforcement-learning papers, and that is a measured
# constraint rather than a choice. This script is the measurement.
#
# It times batches of episodes at different worker counts and records the
# result. The headline numbers it produced -- about a quarter of a decision
# per second per worker, with no useful gain past four workers -- are what
# set the budget and explain the `Challenges` section of the report.
#
# ## What it reads, and what it writes
#
# - **Reads** nothing; it runs real episodes.
# - **Writes** its timing results under `results/`.
# - **Feeds** the `Challenges` section of the report and the budget choice in
#   `2-training/`.
#
# Nothing else depends on it, which is why it is safe to skip. It is here
# because the 3,328-decision budget is a *measured* constraint, and a reader
# who doubts the measurement should be able to repeat it.
#
# ## How to run it
#
# ```bash
# ./measure_throughput.sh
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# phase 2: --no-build saving, parallel scaling, RSS. K independent OS processes,
# the same architecture the training stage uses.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; O="$HERE/.."
PY="$O/venv/bin/python"; export TF_CPP_MIN_LOG_LEVEL=3
RES="$O/results/phase2_throughput.txt"; : > "$RES"
say(){ echo "$*" | tee -a "$RES"; }

batch(){ # $1=label $2=workers $3=no_build(0/1) $4=first_seed
  local label=$1 w=$2 nb=$3 s0=$4 extra=""; [ "$nb" = 1 ] && extra="--no-build"
  local n=$((w*2)) t0 t1 pids=() okc=0 steps=0 tmp
  tmp=$(mktemp -d); t0=$(date +%s.%N)
  for i in $(seq 0 $((n-1))); do
    ( "$PY" "$HERE/one_episode.py" --seed $((s0+i)) --prefix "p2${label//[^a-zA-Z0-9]/}${i}_" $extra \
        > "$tmp/$i.out" 2>&1 ) &
    pids+=($!)
    # keep exactly w in flight
    while [ "$(jobs -rp | wc -l)" -ge "$w" ]; do sleep 1; done
  done
  wait
  t1=$(date +%s.%N)
  local rss_sim=0 n_sim=0
  for q in /proc/[0-9]*; do ex=$(readlink "$q/exe" 2>/dev/null) || continue
    case "$ex" in *scenario4*) n_sim=$((n_sim+1));; esac; done
  for f in "$tmp"/*.out; do
    if grep -q '"ok": true' "$f"; then okc=$((okc+1))
      steps=$((steps + $(grep -o '"steps": [0-9]*' "$f" | head -1 | grep -o '[0-9]*')))
    else say "    FAILURE in $f: $(grep -o '"error":[^,}]*' "$f" | head -1)"; fi
  done
  local wall; wall=$(echo "$t1 - $t0" | bc)
  local dps; dps=$(echo "scale=3; $steps / $wall" | bc)
  say "$(printf '  %-22s wall=%8.1fs  dec/s=%7s  ok=%d/%d  live_sims_after=%d' \
        "$label" "$wall" "$dps" "$okc" "$n" "$n_sim")"
  rm -rf "$tmp"
  echo "$dps"
}

say "=== phase 2  $(date '+%F %T')  cores=$(nproc) ==="
say ""
say "Q1: --no-build"
B=$(batch "build-check" 1 0 880001 | tail -1)
N=$(batch "no-build"    1 1 880011 | tail -1)
say ""
say "  baseline $B dec/s   no-build $N dec/s"
USE=0
if [ -n "$N" ] && [ "$(echo "$N > $B" | bc)" = 1 ]; then USE=1; fi
say "  --no-build usable: $USE   speedup $(echo "scale=2; $N / $B" | bc)x"
echo "$USE" > "$O/results/phase2_use_no_build.txt"
say ""
say "Q2/Q3: parallel scaling (no_build=$USE)"
s=880100
for w in 1 2 4 6; do
  batch "${w}-way" "$w" "$USE" "$s" > /dev/null
  s=$((s + w*2))
done
say ""
say "=== done $(date '+%F %T') ==="
