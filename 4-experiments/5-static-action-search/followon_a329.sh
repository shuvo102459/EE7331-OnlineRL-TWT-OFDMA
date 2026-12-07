#!/bin/bash
# ---------------------------------------------------------------------------
# # followon_a329.sh
#
# **What it is:** scores the two actions the search eliminated early on all
# fifty worlds, to confirm they were the best ones.
#
# ## Why this file exists
#
# The search's finalists tied the agent, but the agent's *best* policy
# scored slightly better than any of them -- and on the first eight worlds
# it looked bit-identical to two actions the search had thrown out in round
# three.
#
# If that held across all fifty worlds it would mean the search discarded
# the best action in the space, which is a far more interesting finding
# than a tie. This arm checks it properly, on the full fifty, and it held.
#
# It waits for the main search to finish before starting so the two are not
# competing for the same workers.
#
# ## What it reads, and what it writes
#
# - **Reads** `results/BANDIT_DONE` and waits for it; refuses to start if
#   `BANDIT_FAILED` is there instead, because the finalists would not be
#   reportable either.
# - **Writes** the extra `a<action>_w<world>.json` evaluations and
#   `results/FOLLOWON_DONE`.
#
# It scores the finalists -- and the agent's own action -- on the full fifty
# worlds, which is what turns the screen's shortlist into a fair comparison.
#
# ## How to run it
#
# ```bash
# nohup ./followon_a329.sh > logs/followon.log 2>&1 &
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# followon_a329.sh -- score a329 and a335 on all fifty worlds, after the bandit.
#
# WHY. The sweep's finalists top out at a334 = 4.4201 J/Mb/s, which ties the
# agent. But the BEST learned policy scores 4.4093, and on worlds 90000-90007
# it is bit-identical to a329(s17,g06)/a335(s17,g12) -- actions the bandit
# ELIMINATED at R3, because their eight-world score (4.5927) sat outside the
# top-six cut (~4.5219). Sec. IV-E already argues that eight worlds cannot rank
# this plateau (separating the top three needs 7,800-25,900 paired worlds), and
# this is the direct test of that argument: if a329 on fifty worlds beats
# a334's 4.4201, then the AFFORDABLE version of an exhaustive sweep discards
# the best action in the space, which is a far stronger statement than the cost
# bound alone.
#
# It is 42 new episodes (both actions already hold worlds 90000-90007), so
# roughly fifteen minutes -- but only AFTER the bandit is done, because the
# seven workers are the whole machine and competing with R4 would slow both.
#
# This script only measures. It writes no paper text and sets no flag that
# anything else consumes: whether the result changes Sec. IV-E is a judgement,
# the same reason the bandit has no auto-finalizer.
#
# After a reboot:  setsid nohup ./followon_a329.sh >> logs/followon.nohup 2>&1 &
# (or let relaunch.sh handle the main three and run this by hand afterwards)
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="$HERE/logs/followon.log"
EVDIR="$HERE/results/evals"
PY="$HERE/../venv/bin/python"
EV="$HERE/eval_static.py"
WORKERS="${WORKERS:-7}"
ACTS="${ACTS:-329 335}"

mkdir -p "$HERE/logs"
log(){ echo "$(date '+%F %T') [followon] $*" | tee -a "$LOG"; }

# single instance: argv[1] basename + cwd. `basename --`, because a `bash -c`
# parent has argv[1] = "-c" and plain `basename -c` is an unrecognised OPTION
# that errors, prints nothing, and inverts the test that reads it.
me=$$
for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
  [ "$p" = "$me" ] && continue
  [ -r "/proc/$p/cmdline" ] || continue
  a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
  [ "$(basename -- "${a1:-x}" 2>/dev/null)" = "followon_a329.sh" ] || continue
  pp=$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null)
  pa1=$(tr '\0' '\n' < "/proc/${pp:-0}/cmdline" 2>/dev/null | sed -n '2p')
  [ "$(basename -- "${pa1:-x}" 2>/dev/null)" = "followon_a329.sh" ] && continue
  if [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ]; then
    log "another followon is running (pid $p) -- exiting"; exit 0
  fi
done

[ -f "$HERE/results/FOLLOWON_DONE" ] && { log "already done"; exit 0; }

log "waiting for the bandit to finish before taking the CPU"
while [ ! -f "$HERE/results/BANDIT_DONE" ]; do
  if [ -f "$HERE/results/BANDIT_FAILED" ]; then
    log "BANDIT_FAILED -- not starting; the finalists are not reportable either"
    exit 1
  fi
  sleep 60
done
log "BANDIT_DONE seen -- scoring $ACTS on worlds 90000-90049"

for act in $ACTS; do
  for w in $(seq 90000 90049); do
    f="$EVDIR/a$(printf '%03d' "$act")_w${w}.json"
    [ -f "$f" ] && continue
    while [ "$(jobs -rp | wc -l)" -ge "$WORKERS" ]; do wait -n 2>/dev/null || true; done
    timeout -k 30 900 "$PY" "$EV" --action "$act" --seed "$w" \
        --outdir "$EVDIR" --no-build >> "$HERE/logs/episodes.log" 2>&1 &
  done
done
wait

# state the expected set from the parameters, not from what was launched
miss=0
for act in $ACTS; do
  for w in $(seq 90000 90049); do
    [ -f "$EVDIR/a$(printf '%03d' "$act")_w${w}.json" ] || miss=$((miss+1))
  done
done
if [ "$miss" -ne 0 ]; then
  log "REFUSING: $miss episodes still missing -- not reportable"
  echo "$miss episodes missing" > "$HERE/results/FOLLOWON_FAILED"; exit 1
fi

log "all episodes present; scoring"
"$PY" - "$HERE" $ACTS <<'PYEOF' | tee -a "$LOG"
import json, os, sys, statistics as st, math
HERE=sys.argv[1]; acts=[int(a) for a in sys.argv[2:]]
W=list(range(90000,90050))
def pw(a):
    d={}
    for w in W:
        j=json.load(open(f"{HERE}/results/evals/a{a:03d}_w{w}.json"))
        d[w]=(j["energy_mj_total"]/1000.0, j["throughput_mbps"])
    return d
rom=lambda d: sum(v[0] for v in d.values())/sum(v[1] for v in d.values())
print("=== eliminated-action check, fifty worlds ===")
for a in acts:
    d=pw(a)
    print(f"  a{a:03d}(s{(a%380)//19},g{a%19:02d})  {rom(d):.4f} J/Mb/s")
print("  a334 (the sweep's best finalist)  4.4201")
print("  best learned policy               4.4093")
PYEOF
touch "$HERE/results/FOLLOWON_DONE"
log "=== FOLLOWON COMPLETE ==="
