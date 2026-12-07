#!/bin/bash
# -------------------------------------------------------------------------
# # finalize_followon.sh
#
# **What it is:** the unattended last step of the static-action search. It
# waits for the final duplicate-check cell, re-runs the gates, and either
# widens one sentence of the disclosures or refuses to touch anything.
#
# ## Why this file exists
#
# It is kept as a record of how this project finished work while nobody
# was watching, and the rule it follows is the interesting part.
#
# The cell it waits for, a335, is a duplicate check. No claim in the
# report depends on it. If a335 comes out bit-identical to a329 across
# all fifty worlds, that is a third confirmed degenerate pair, and one
# sentence of the disclosures is widened to say so. That is a
# substitution, and a script may do it.
#
# If a335 is not identical, that is a finding. The degeneracy would not be
# the simple assignment-pairing the disclosure describes. In that case
# this script writes nothing at all and says so loudly, because rewording
# a claim whose truth value the new data just changed is a judgement, not
# a substitution. An earlier finalizer refusing on exactly that ground is
# why this one is built the same way.
#
# ## What it reads, and what it writes
#
# - **Reads** the a335 evaluation files and compares them world by world
#   against a329.
# - **Writes** `logs/finalize_followon.log`, and, only in the identical
#   case, one widened sentence in `results/DISCLOSURES.md`. It copies the
#   file to `DISCLOSURES.md.pre_fo` first and restores that copy if the
#   edit does not verify.
# - **Then re-runs** the report-claims gate, the identity gate and the
#   learning-curve gate, and re-collects the deliverable bundle so its
#   "still running" note goes away.
#
# ## How to run it
#
# It ran once, unattended, against the live working tree, and its paths
# point at that tree rather than at this folder. Read it as a record of
# the run. Nothing in the report depends on running it again.
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# -------------------------------------------------------------------------

# finalize_followon.sh -- the last unattended step of the 5 Dec submission.
#
# WHAT IS ALREADY DONE. The report is finished and verified: 11 pages, 137/137
# claims, all three gates green, bundle re-collected at 1,100 files with the
# search arm's 998 episode files inside. Every claim Sec. IV-E makes about the
# static-action search is already measured and gate-checked.
#
# WHAT IS LEFT. a335 (schedule 17, assignment 12) was still being scored when
# the bundle was collected, so the bundle carries a note saying so. a335 is a
# DUPLICATE CHECK: a329 is assignment 06 and no claim in the report depends on
# a335 at all. This script waits for it, re-runs the three gates, re-collects
# so the note goes away, and records what a335 showed.
#
# WHY IT MAY EDIT ONE SENTENCE AND NOTHING ELSE. If a335 is bit-identical to
# a329 on all fifty worlds, that is a third confirmed degenerate pair and one
# sentence of disclosure 26 is widened to say so. That is a substitution.
# If it is NOT identical, that is a finding -- the degeneracy is not the simple
# assignment-pairing the disclosure describes -- and this script writes NOTHING
# and says so loudly. Rewording a claim whose truth value the new data just
# changed is a judgement, not a substitution, and control5's finalizer refusing
# on 4 Dec is why this one is built the same way.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$HERE")"
PY="$BASE/venv/bin/python"
LOG="$HERE/logs/finalize_followon.log"
DISC="$BASE/results/DISCLOSURES.md"

mkdir -p "$HERE/logs"
log(){ echo "$(date '+%F %T') [fin-fo] $*" | tee -a "$LOG"; }

# single instance: argv[1] basename + cwd, with `basename --` so a `bash -c`
# parent (argv[1] = "-c") cannot error into a false negative.
me=$$
for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
  [ "$p" = "$me" ] && continue
  [ -r "/proc/$p/cmdline" ] || continue
  a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n '2p')
  [ "$(basename -- "${a1:-x}" 2>/dev/null)" = "finalize_followon.sh" ] || continue
  pp=$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null)
  pa1=$(tr '\0' '\n' < "/proc/${pp:-0}/cmdline" 2>/dev/null | sed -n '2p')
  [ "$(basename -- "${pa1:-x}" 2>/dev/null)" = "finalize_followon.sh" ] && continue
  if [ "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" = "$HERE" ]; then
    log "another finalizer is waiting (pid $p) -- exiting"; exit 0
  fi
done

[ -f "$HERE/results/FO_FINALIZED" ] && { log "already finalized"; exit 0; }

log "waiting for FOLLOWON_DONE"
while [ ! -f "$HERE/results/FOLLOWON_DONE" ]; do
  if [ -f "$HERE/results/FOLLOWON_FAILED" ]; then
    log "FOLLOWON_FAILED -- the duplicate check did not complete."
    log "  The report is UNAFFECTED: no claim in it depends on a335, and the"
    log "  bundle already says the check was still running. Nothing to do."
    exit 1
  fi
  sleep 60
done
log "FOLLOWON_DONE seen"

# ---- what did a335 show? --------------------------------------------------
eq=$("$PY" - "$HERE" <<'PYEOF'
import json, os, sys
H = sys.argv[1]
W = range(90000, 90050)
def pw(a):
    d = {}
    for w in W:
        f = f"{H}/results/evals/a{a:03d}_w{w}.json"
        if not os.path.exists(f):
            return None
        j = json.load(open(f))
        d[w] = (j["energy_mj_total"] / 1000.0, j["throughput_mbps"])
    return d
x, y = pw(329), pw(335)
if not x or not y:
    print("INCOMPLETE"); raise SystemExit(0)
n = sum(1 for w in W
        if abs(x[w][0] - y[w][0]) < 1e-9 and abs(x[w][1] - y[w][1]) < 1e-9)
print(n)
PYEOF
)
log "a335 vs a329: $eq of 50 worlds bit-identical"

# ---- gates, then collect --------------------------------------------------
cd "$BASE" || { log "no base dir"; exit 1; }
"$PY" comparison/check_report_claims.py >> "$LOG" 2>&1 \
  && log "claims gate: PASS" || { log "claims gate FAILED -- stopping, nothing edited"; exit 1; }
"$PY" comparison/verify_identity.py     >> "$LOG" 2>&1 \
  && log "identity gate: PASS" || { log "identity gate FAILED -- stopping"; exit 1; }
"$PY" curves/check_claims_curves.py     >> "$LOG" 2>&1 \
  && log "curves gate: PASS" || { log "curves gate FAILED -- stopping"; exit 1; }

if [ "$eq" = "50" ]; then
  # a substitution: the disclosure already describes assignment pairing, this
  # widens it from one named pair to the pattern it is.
  if grep -q 'assignment 06 pairs with 12 on 50 of 50 worlds' "$DISC"; then
    log "disclosure already widened"
  else
    cp "$DISC" "$DISC.pre_fo"
    if "$PY" - "$DISC" <<'PYEOF'
import sys
p = sys.argv[1]; s = open(p).read()
old = ("Group assignments 11 and 18 are bit-identical on 50 of 50 worlds at\n"
       "each of schedules 17, 18 and 19,")
new = ("Group assignments 11 and 18 are bit-identical on 50 of 50 worlds at\n"
       "each of schedules 17, 18 and 19, and assignment 06 pairs with 12 on 50 of 50 worlds\n"
       "at schedule 17,")
assert s.count(old) == 1, s.count(old)
open(p, "w").write(s.replace(old, new))
print("  disclosure 26 widened to the second confirmed pair")
PYEOF
    then
      log "disclosure 26 widened (a335 == a329 on 50/50)"
    else
      # Without this the log says "widened" whether or not the substitution
      # ran: `set -u` is not `set -e`, so a failed assert inside the heredoc
      # does not stop the script. A log that reports an edit it did not make
      # is worse than no log.
      log "the disclosure substitution FAILED (target text not found) --"
      log "  DISCLOSURES.md is unchanged; restored from $DISC.pre_fo"
      cp "$DISC.pre_fo" "$DISC"
    fi
  fi
else
  log "REFUSING TO EDIT. a335 matches a329 on only $eq of 50 worlds, so the"
  log "  assignment-pairing pattern disclosure 26 describes is NOT general."
  log "  That is a finding about the action space, not a substitution, so no"
  log "  file was changed. The report stands as verified -- it makes no claim"
  log "  about a335 -- but disclosure 26's wording deserves a human read."
  echo "a335 matched a329 on only $eq of 50 worlds" > "$HERE/results/FO_SURPRISE"
fi

./collect_deliverables.sh >> "$LOG" 2>&1 \
  && log "deliverables re-collected" || { log "collect FAILED"; exit 1; }
touch "$HERE/results/FO_FINALIZED"
log "=== COMPLETE: report $(pdfinfo "$BASE/deliverables/1-report/report.pdf" | awk '/Pages/{print $2}') pages, $(grep -o '[0-9]*/[0-9]* numeric claims' "$BASE/deliverables/4-verification/verification.txt" | head -1) ==="
