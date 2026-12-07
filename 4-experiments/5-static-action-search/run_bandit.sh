#!/bin/bash
# ---------------------------------------------------------------------------
# # run_bandit.sh
#
# **What it is:** searches the 380 static actions exhaustively with a
# successive-halving bandit, to answer 'why not just try them all?'
#
# ## Why this file exists
#
# The report's awkward finding is that the winning agent converges on a
# single static action. The obvious objection follows immediately: if the
# answer is one fixed setting, why learn at all -- just measure every
# setting and pick the best.
#
# This arm answers that by actually doing it, rather than arguing from a
# bound. A successive-halving bandit is what anyone would reach for in
# practice: try all 380 actions on one world, keep the best 95 and try them
# on three, keep 24 and try eight, then score the last six on all fifty.
#
# It cost 942 episodes and 129.9 kJ -- nearly three times the agent's
# entire training -- and tied the agent rather than beating it. It also
# eliminated the single best action in the space at the eight-world stage,
# because eight worlds cannot separate scores that close. That is the
# report's own power analysis happening to a method.
#
# ## What happens when it runs, step by step
#
# 1. Round 1: all 380 actions on one world each.
# 2. Round 2: the best 95 on three worlds each.
# 3. Round 3: the best 24 on eight worlds each.
# 4. Round 4: the surviving 6 on all fifty worlds, then summarise and price
#    the search.
#
# ## What it reads, and what it writes
#
# - **Reads** which `a<action>_w<world>.json` files already exist.
# - **Writes** the missing ones through `eval_static.py`, then
#   `results/finalists.txt` and `results/BANDIT_DONE`.
#
# It is a successive-halving screen: all 380 OFDMA-off actions on a few
# worlds, then the survivors on more. That design is also its weakness, and
# the report says so -- the screen eliminated the agent's own best action at
# the eight-world round.
#
# ## How to run it
#
# ```bash
# ./run_bandit.sh
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# run_bandit.sh -- successive halving over the 380 OFDMA-off static actions.
#
# WHAT THIS MEASURES. Section IV-E claims online RL is the cheapest known way to
# locate a good static schedule, and prices the alternatives from a measured
# J/decision. This measures the strongest cheap alternative instead of bounding
# it: a successive-halving bandit, which is what anyone would actually reach for
# rather than an exhaustive 760x50 sweep.
#
# WHY OFDMA-OFF ONLY (380 of 760). Every policy that beats IQL anywhere in this
# paper has OFDMA off, and the two controlled baselines price the bit directly
# (Static TWT 8.242 vs Static TWT + OFDMA 14.237 J/Mb/s). Searching the half we
# have already shown to be worse would double the cost of the arm to confirm a
# published result. Stated as a scoping decision in the README, not hidden.
#
# THE SCHEDULE, and why the rounds are shaped this way. The between-action
# spread is enormous (a266 scores 19.1 J/Mb/s where the learned policies in the
# same schedule bucket score ~5.5), so one world is ample to eliminate the
# obviously bad three-quarters. The plateau is at the TOP -- the best three
# policies in the paper sit within 0.011 J/Mb/s and need thousands of paired
# worlds to separate -- so the surviving few get the full fifty.
#
#   R1  380 actions x  1 world  (90000)        -> keep 95
#   R2   95 actions x  3 worlds (90000-90002)  -> keep 24
#   R3   24 actions x  8 worlds (90000-90007)  -> keep  6
#   R4    6 actions x 50 worlds (90000-90049)  -> final
#
# Evaluation is deterministic given the action, so every world scored in an
# early round is reused verbatim later: 942 NEW episodes, not 1,157.
#
# RESUMABLE at per-(action,world) granularity, so a reboot costs one episode.
# After a reboot, from this directory:
#     setsid nohup ./run_bandit.sh >> logs/nohup.log 2>&1 &
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$HERE")"
PY="$BASE/venv/bin/python"
EV="$HERE/eval_static.py"
RANK="$HERE/bandit_rank.py"
EVDIR="$HERE/results/evals"
GATE="$BASE/seeds5/build_gate.sh"
LOG="$HERE/logs/bandit.log"
PROG="$HERE/results/progress.txt"
WORKERS="${WORKERS:-7}"
EP_TIMEOUT="${EP_TIMEOUT:-900}"

mkdir -p "$HERE/logs" "$EVDIR"
log(){ echo "$(date '+%F %T') [bandit] $*" | tee -a "$LOG"; }
fail(){ log "FAILED: $*"; echo "$*" > "$HERE/results/BANDIT_FAILED"; exit 1; }

# ---- single instance: match argv[1]'s basename and confirm the cwd, because
# `pgrep -x bash` never lists a shebang script and `pgrep -f` counts any
# subshell whose command line merely mentions the file.
me=$$
for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
  [ "$p" = "$me" ] && continue
  [ -r "/proc/$p/cmdline" ] || continue
  a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
  case "$(basename "$a1" 2>/dev/null)" in run_bandit.sh) ;; *) continue ;; esac
  if [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ]; then
    log "another run_bandit is already running (pid $p) -- exiting"; exit 0
  fi
done

[ -f "$HERE/results/BANDIT_DONE" ] && { log "BANDIT_DONE present -- nothing to do"; exit 0; }
rm -f "$HERE/results/BANDIT_FAILED"

export SEEDS5_NO_BUILD=1
export PYTHONPATH="$BASE/seeds5/pypatch${PYTHONPATH:+:$PYTHONPATH}"

log "=== build gate (once, serialized) ==="
"$GATE" || fail "the ns-3 scenario does not build; refusing to start"
log "build gate OK"

count_done(){ ls "$EVDIR" 2>/dev/null | grep -c '^a[0-9]*_w[0-9]*\.json$'; }
progress(){ echo "$(date '+%F %T') episodes=$(count_done)" > "$PROG"; }
progress

# ---- one (action, world), with a timeout so a single hang cannot wedge a slot
one(){
  local act="$1" w="$2"
  [ -f "$EVDIR/a$(printf '%03d' "$act")_w${w}.json" ] && return 0
  timeout -k 30 "$EP_TIMEOUT" "$PY" "$EV" --action "$act" --seed "$w" \
      --outdir "$EVDIR" --no-build >> "$HERE/logs/episodes.log" 2>&1
}

# ---- run a round's (action, world) grid WORKERS-at-a-time, with retry passes
round(){
  local name="$1" acts="$2" wlo="$3" whi="$4"
  local pass n_missing
  for pass in 1 2 3; do
    n_missing=0
    for act in $acts; do
      for w in $(seq "$wlo" "$whi"); do
        [ -f "$EVDIR/a$(printf '%03d' "$act")_w${w}.json" ] && continue
        n_missing=$((n_missing+1))
        while [ "$(jobs -rp | wc -l)" -ge "$WORKERS" ]; do wait -n 2>/dev/null || true; done
        one "$act" "$w" &
      done
    done
    wait
    progress
    # recount what is actually on disk, not what we launched: "launched N,
    # found N" compares two numbers derived from the same list and so cannot
    # fail. This states the expected set from the round's own parameters.
    local still=0
    for act in $acts; do
      for w in $(seq "$wlo" "$whi"); do
        [ -f "$EVDIR/a$(printf '%03d' "$act")_w${w}.json" ] || still=$((still+1))
      done
    done
    log "$name pass $pass: launched $n_missing, still missing $still"
    [ "$still" -eq 0 ] && return 0
  done
  fail "$name: $still episodes still missing after 3 passes -- NOT reportable"
}

t_start=$(date +%s)
R1_ACTS=$(seq 0 379)
log "=== R1: 380 actions x 1 world ==="
round R1 "$R1_ACTS" 90000 90000
R2_ACTS=$("$PY" "$RANK" --actions 0-379 --worlds 90000-90000 --top 95 | awk '{print $1}')
[ "$(echo "$R2_ACTS" | wc -w)" -eq 95 ] || fail "R1 ranking returned $(echo "$R2_ACTS" | wc -w) actions, want 95"
log "R1 -> top 95: best $(echo "$R2_ACTS" | head -1)"

log "=== R2: 95 actions x 3 worlds ==="
round R2 "$R2_ACTS" 90000 90002
R3_ACTS=$("$PY" "$RANK" --actions "$(echo $R2_ACTS | tr ' ' ',')" --worlds 90000-90002 --top 24 | awk '{print $1}')
[ "$(echo "$R3_ACTS" | wc -w)" -eq 24 ] || fail "R2 ranking returned $(echo "$R3_ACTS" | wc -w) actions, want 24"
log "R2 -> top 24: best $(echo "$R3_ACTS" | head -1)"

log "=== R3: 24 actions x 8 worlds ==="
round R3 "$R3_ACTS" 90000 90007
R4_ACTS=$("$PY" "$RANK" --actions "$(echo $R3_ACTS | tr ' ' ',')" --worlds 90000-90007 --top 6 | awk '{print $1}')
[ "$(echo "$R4_ACTS" | wc -w)" -eq 6 ] || fail "R3 ranking returned $(echo "$R4_ACTS" | wc -w) actions, want 6"
log "R3 -> top 6: $(echo $R4_ACTS | tr '\n' ' ')"

log "=== R4: 6 actions x 50 worlds ==="
round R4 "$R4_ACTS" 90000 90049

echo "$R4_ACTS" | tr ' ' '\n' | grep -v '^$' > "$HERE/results/finalists.txt"
log "=== FINAL RANKING (50 worlds) ==="
"$PY" "$RANK" --actions "$(echo $R4_ACTS | tr ' ' ',')" --worlds 90000-90049 | tee -a "$LOG"

eps=$(count_done)
log "total episodes on disk: $eps  wall: $(( ($(date +%s)-t_start)/60 )) min"
"$PY" "$HERE/summarize_bandit.py" --out "$HERE/results/bandit_summary.json" >> "$LOG" 2>&1 \
  || fail "summarize_bandit.py refused -- see $LOG"
touch "$HERE/results/BANDIT_DONE"
log "=== BANDIT RUN COMPLETE ==="
