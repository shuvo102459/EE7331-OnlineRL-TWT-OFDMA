#!/bin/bash
# ---------------------------------------------------------------------------
# # eval_extra.sh
#
# **What it is:** scores two checkpoint sets the main run left unscored,
# using weights already on disk -- no retraining.
#
# ## Why this file exists
#
# Two gaps in the table could be filled from checkpoints that already
# existed: a mid-training budget point, and a set the main script skipped
# because of how it chose what to score.
#
# Filling them cost evaluation time only. It writes new result files beside
# the checkpoints they came from and touches nothing else.
#
# ## What it reads, and what it writes
#
# - **Reads** which `eval_<tag>_s<world>.json` files already exist, and skips
#   those.
# - **Writes** the missing ones, plus `eval_extra.log` and
#   `results/EXTRA_DONE`.
#
# ## How to run it
#
# ```bash
# ./eval_extra.sh
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# eval_extra.sh -- score two checkpoint sets that the main run left unscored.
#
# WHY THIS EXISTS. Two separate gaps, both fillable from weights that are
# ALREADY ON DISK. No retraining. Writes only new eval_*.json next to the
# checkpoints they came from, plus its own log and its own flag.
#
#   GAP 1 -- the mid-training point, 150 episodes.
#     run_seeds5.sh stage 2 reads `snapshots.json` to decide what to score.
#     s43/44/45 were each restarted several times, and the trainer REWRITES
#     snapshots.json on resume instead of appending, so by the end it listed
#     only the final entry. ck06656.zip is present in all three run dirs --
#     the weights survived, the accounting did not. Stage 2 therefore scored
#     the final checkpoint only, reported "launched 250 evaluation processes",
#     compared 250 to the 250 json on disk, and passed its own check. It was
#     comparing what it launched against what it wrote, never against what was
#     expected. Same shape as the grid driver that published a previous round's
#     models: a completeness check that cannot fail is not a check.
#
#   GAP 2 -- the matched-budget cell of the 2x2, 200 episodes.
#     The claim the report now turns on is that NEITHER more budget NOR more
#     exploration helps alone; only both together do. At seed 42:
#
#                       3,328 dec (matched)    13,312 dec (4x)
#       ent 0.01             5.679                  5.679
#       ent 0.10             5.654                  4.420     IQL = 4.911
#
#     The 4x/ent010 cell is now five seeds (4.409-4.655, all below IQL). The
#     matched/ent010 cell -- the one that says raised entropy alone does
#     nothing -- is ONE seed. ck03328.zip exists for s43/44/45/46, so four
#     more seeds cost 200 evaluation episodes and no training at all.
#
# ISOLATION. Reads budget/ and code/ only. Writes under seeds5/results/runs/*/
# (new json files), seeds5/logs/eval_extra.log and seeds5/results/EXTRA_*.
# It cannot touch results/seeds5_summary.json, the published curves, the
# 17-scenario comparison or report.pdf.
#
# NEVER EDIT THIS FILE WHILE IT RUNS -- bash reads a script lazily.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$HERE")"
PY="$BASE/venv/bin/python"
EVAL="$BASE/code/eval_online.py"
RUNS="$HERE/results/runs"
LOG="$HERE/logs/eval_extra.log"
GATE="$HERE/build_gate.sh"

ALGO="${ALGO:-a2c}"
EVAL_LO="${EVAL_LO:-90000}"
EVAL_HI="${EVAL_HI:-90049}"
KEVAL="${KEVAL:-4}"
# A single evaluation episode is 42 decisions; measured 109 s wall per episode
# at 4-way. 900 s is 8x that, so a genuinely wedged process is cut while a slow
# one is left alone. Without this, one hang holds a slot for ever and the job
# silently runs at 3-way, then 2-way, and never finishes.
EP_TIMEOUT="${EP_TIMEOUT:-900}"
PASSES="${PASSES:-3}"            # a timed-out or crashed episode is retried

# (tag, seed) pairs to score. Seed 42 is excluded everywhere: it lives under
# budget/results and is already scored at both tags.
PAIRS="
ck06656 43
ck06656 44
ck06656 45
ck03328 43
ck03328 44
ck03328 45
ck03328 46
"

mkdir -p "$HERE/logs" "$HERE/results"
log(){ echo "$(date '+%F %T') [extra] $*" | tee -a "$LOG"; }
fatal(){ log "FATAL: $*"; echo "$*" > "$HERE/results/EXTRA_FAILED"; exit 1; }

if [ -f "$HERE/results/EXTRA_DONE" ]; then
  log "EXTRA_DONE exists -- nothing to do. Remove it to re-run."; exit 0
fi
rm -f "$HERE/results/EXTRA_FAILED"

# ---- single-instance guard: a non-blocking flock on a dedicated fd ---------
# Held for the whole run and released when this shell exits. Nothing here
# execs, and no child is started while the lock fd is the only holder, so the
# orphaned-sleep problem that blocked earlier relaunches cannot arise.
exec 8>"$HERE/.eval_extra.lock" || fatal "cannot open the lock file"
if ! flock -n 8; then
  log "another eval_extra.sh holds the lock -- exiting"; exit 0
fi

log "=== eval_extra: filling the mid-checkpoint gap and the matched-budget cell ==="

# ---- the build gate, same one the main run uses ----------------------------
export SEEDS5_NO_BUILD=1
export PYTHONPATH="$HERE/pypatch${PYTHONPATH:+:$PYTHONPATH}"
[ -x "$GATE" ] || fatal "no build gate at $GATE"
"$GATE" || fatal "build gate refused -- see logs/build_gate.log"
log "build gate: ns-3 scenario builds (exit 0)"

# ---- resolve every pair to a weights file BEFORE launching anything -------
# A missing zip is a hard stop, not a skipped line in a log nobody reads.
WORK=""
npairs=0
while read -r tag s; do
  [ -n "${tag:-}" ] || continue
  d="$RUNS/${ALGO}_ent010_s${s}"
  zip="$d/${tag}.zip"
  [ -d "$d" ]   || fatal "no run dir $d"
  [ -f "$zip" ] || fatal "no weights at $zip -- cannot score s$s/$tag"
  WORK="$WORK$tag $s $zip $d"$'\n'
  npairs=$((npairs+1))
done <<< "$PAIRS"

nworlds=$((EVAL_HI - EVAL_LO + 1))
expected=$((npairs * nworlds))
log "$npairs (checkpoint, seed) pairs x $nworlds worlds = $expected episodes expected"

# ---- score, several passes so a timeout is retried ------------------------
for pass in $(seq 1 "$PASSES"); do
  launched=0; timedout=0
  while read -r tag s zip d; do
    [ -n "${tag:-}" ] || continue
    for w in $(seq "$EVAL_LO" "$EVAL_HI"); do
      out="$d/eval_${tag}_s${w}.json"
      [ -f "$out" ] && continue
      while [ "$(jobs -rp | wc -l)" -ge "$KEVAL" ]; do sleep 2; done
      (
        if ! timeout -k 30 "$EP_TIMEOUT" \
             "$PY" "$EVAL" --model "$zip" --algo "$ALGO" \
                 --outdir "$d" --seed "$w" --hold 1 --tag "$tag" --no-build \
                 >> "$d/eval_extra.log" 2>&1; then
          echo "$(date '+%F %T') [extra] s$s/$tag/w$w FAILED or timed out" >> "$LOG"
        fi
      ) &
      launched=$((launched+1))
      if [ $((launched % 25)) -eq 0 ]; then
        log "  pass $pass: launched $launched (latest s$s/$tag/w$w)"
      fi
    done
  done <<< "$WORK"
  wait

  # count only the files this script is responsible for
  have=0
  while read -r tag s zip d; do
    [ -n "${tag:-}" ] || continue
    n=$(ls "$d"/eval_${tag}_s*.json 2>/dev/null | wc -l)
    have=$((have + n))
  done <<< "$WORK"
  log "pass $pass: launched $launched, now $have of $expected episodes on disk"
  [ "$have" -ge "$expected" ] && break
done

# ---- the completeness check, stated against the EXPECTED set --------------
# Not "did I write as many files as I launched" -- that always passes. Every
# (pair, world) is named, and any one missing blocks EXTRA_DONE.
missing=0
while read -r tag s zip d; do
  [ -n "${tag:-}" ] || continue
  for w in $(seq "$EVAL_LO" "$EVAL_HI"); do
    if [ ! -f "$d/eval_${tag}_s${w}.json" ]; then
      log "MISSING: s$s/$tag/w$w"
      missing=$((missing+1))
    fi
  done
done <<< "$WORK"

if [ "$missing" -gt 0 ]; then
  fatal "$missing of $expected episodes are missing after $PASSES passes -- NOT reportable"
fi

log "complete: all $expected episodes present"
touch "$HERE/results/EXTRA_DONE"
log "=== eval_extra COMPLETE ==="
