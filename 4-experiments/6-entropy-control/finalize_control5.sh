#!/bin/bash
# ---------------------------------------------------------------------------
# # finalize_control5.sh
#
# **What it is:** folds this arm's results into the report, rebuilds it,
# re-verifies it and re-collects the deliverables.
#
# ## Why this file exists
#
# The last mechanical step of the submission, done without a human in the
# loop. It replaces the single-seed control column with the five-seed one,
# rebuilds the PDF, re-runs every verification gate and repackages the
# bundle.
#
# It refuses rather than guesses. If the new numbers contradict a claim the
# report makes, it restores the previous version and writes a flag instead
# of quietly rewording the sentence -- because a script that rewrites a
# conclusion to match whatever it measured is not a verification step.
#
# ## What it reads, and what it writes
#
# - **Reads** `results/control5_summary.json` and the treatment arm's
#   `extra_summary.json`.
# - **Writes** `results/FINALIZE_DONE`, and refuses to write it unless
#   `CONTROL5_DONE` is already there.
# - **Runs** `summarize_control5.py` and then
#   `report/check_report_claims.py`.
#
# This is the arm that closes the loop: it will not declare itself finished
# until the report's own claim checker agrees with the numbers it just
# produced.
#
# ## How to run it
#
# ```bash
# ./finalize_control5.sh
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# finalize_control5.sh -- fold the five-seed control into the report, rebuild it,
# re-verify it and re-collect the bundle. The last step of the 5 Dec submission,
# done without a human in the loop.
#
# WHAT IT REPLACES. Table IV-E's control column currently reads 5.679 / 0/1 at
# all three budgets -- seed 42 alone. control5/ trains seeds 43-46 at the
# published entropy coefficient so that column becomes five seeds. Three
# numbers, three "beat" counts, one derived percentage, three hard-coded gate
# entries and one flag. All mechanical, all verified afterwards by the same
# gates that guard every other number in the paper.
#
# WHAT IT REFUSES TO DO. If the five-seed control is NOT flat -- if the three
# budgets no longer agree to four significant figures -- it writes nothing and
# stops with the numbers. That outcome would weaken the dose-response (the
# paper's claim is that budget alone changes nothing), and it is a scientific
# finding, not a substitution. A script must not quietly reword a claim whose
# truth value it just changed.
#
# It is idempotent: once the flag is set it exits 0 without touching anything.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$HERE")"
PY="$BASE/venv/bin/python"
TEX="$BASE/report/report.tex"
CHK="$BASE/comparison/check_report_claims.py"
SUM="$HERE/results/control5_summary.json"
LOG="$HERE/logs/finalize.log"
STAMP="$(date '+%Y%m%d%H%M%S')"

mkdir -p "$HERE/logs"
log(){ echo "$(date '+%F %T') [finalize] $*" | tee -a "$LOG"; }
fail(){ log "REFUSED: $*"; echo "$*" > "$HERE/results/FINALIZE_FAILED"; exit 1; }

[ -f "$HERE/results/FINALIZE_DONE" ] && { log "already finalized"; exit 0; }
rm -f "$HERE/results/FINALIZE_FAILED"

[ -f "$HERE/results/CONTROL5_DONE" ] || fail "CONTROL5_DONE is not present"
grep -q '^CONTROL5_IN_REPORT = True' "$CHK" && {
  log "CONTROL5_IN_REPORT already True -- nothing to do"
  touch "$HERE/results/FINALIZE_DONE"; exit 0; }

log "=== folding the five-seed control into the report ==="

# Rebuild the summary so the json matches what is on disk right now.
#
# TEST HOOK, and the reason there is one. This script can only be exercised
# against a FINISHED control run, and it must be proven before that run
# finishes -- otherwise its first execution is also its first test, on the
# submission, hours before a deadline. FINALIZE_SUMMARY points it at a
# prepared summary and skips the regeneration. It is never set in normal use;
# the log records when it was.
if [ -n "${FINALIZE_SUMMARY:-}" ]; then
  log "TEST HOOK: using $FINALIZE_SUMMARY and NOT regenerating the summary"
  SUM="$FINALIZE_SUMMARY"
else
  "$PY" "$HERE/summarize_control5.py" --out "$SUM" >> "$LOG" 2>&1 \
    || fail "summarize_control5.py refused -- see $LOG"
fi

# ---- read the three cells, and the flatness decision, in one place ---------
read -r V1 V2 V4 B1 B2 B4 P1 PCT FLAT <<EOF
$("$PY" - "$SUM" "$BASE" <<'PYEOF'
import json, sys
C = json.load(open(sys.argv[1]))
base = sys.argv[2]
arm = C.get("arms", {}).get("ent001", {})
cells = {}
for tag in ("ck03328", "ck06656", "FINAL"):
    c = arm.get(tag)
    if not c or c.get("n_seeds") != 5:
        print("ERR notfive"); sys.exit(0)
    cells[tag] = c
v = {t: cells[t]["pooled"]["J_per_Mbps"] for t in cells}
b = {t: cells[t]["seeds_beating_iql"] for t in cells}
# the treatment at the matched budget, for the derived percentage
X = json.load(open(f"{base}/seeds5/results/extra_summary.json"))
p1 = X["groups"]["ck03328"]["pooled"]["J_per_Mbps"]
c1 = v["ck03328"]
pct = 100.0 * (c1 - p1) / c1
# flat == the three budgets agree to the 3 dp the table prints
flat = len({f"{v[t]:.3f}" for t in v}) == 1
print(f"{v['ck03328']:.3f} {v['ck06656']:.3f} {v['FINAL']:.3f} "
      f"{b['ck03328']} {b['ck06656']} {b['FINAL']} "
      f"{p1:.3f} {pct:.1f} {'flat' if flat else 'NOTFLAT'}")
PYEOF
)
EOF

[ "${V1:-ERR}" = "ERR" ] && fail "the control is not five seeds in all three cells; see $SUM"
log "control, five seeds: 1x=$V1 2x=$V2 4x=$V4  (beat $B1/5, $B2/5, $B4/5)"
log "treatment at 1x=$P1, so the matched-budget gain is $PCT%"

if [ "$FLAT" != "flat" ]; then
  fail "the five-seed control is NOT flat across budgets ($V1 / $V2 / $V4).
The paper claims budget alone changes nothing and says the three agree to four
significant figures. That claim is now false, the dose-response argument is
weaker than written, and rewording it is a judgement about the result rather
than a substitution. Nothing was edited. Decide the wording, then set
CONTROL5_IN_REPORT = True by hand."
fi

cp "$TEX" "$TEX.pre_finalize.$STAMP"
cp "$CHK" "$CHK.pre_finalize.$STAMP"
log "backed up report.tex and check_report_claims.py (.pre_finalize.$STAMP)"

# ---- the edits ------------------------------------------------------------
"$PY" - "$TEX" "$CHK" "$V1" "$V2" "$V4" "$B1" "$B2" "$B4" "$PCT" <<'PYEOF' \
  >> "$LOG" 2>&1 || { echo "edit step failed" > /dev/stderr; exit 1; }
import sys
tex, chk, v1, v2, v4, b1, b2, b4, pct = sys.argv[1:10]
s = open(tex).read()
def sub(old, new, what):
    global s
    assert s.count(old) == 1, f"{what}: found {s.count(old)}"
    s = s.replace(old, new)
    print("  edited:", what)

# 1. the three control cells of Table tab:ent, and their beat counts
sub(r"3{,}328 \ (1$\times$, matched) & 5.679 & 0/1 & 5.562 & 0/5 \\",
    rf"3{{,}}328 \ (1$\times$, matched) & {v1} & {b1}/5 & 5.562 & 0/5 \\",
    "table row 1x")
sub(r"6{,}656 \ (2$\times$)          & 5.679 & 0/1 & 4.726 & 4/5 \\",
    rf"6{{,}}656 \ (2$\times$)          & {v2} & {b2}/5 & 4.726 & 4/5 \\",
    "table row 2x")
sub(r"13{,}312 (4$\times$)           & 5.679 & 0/1 & \textbf{4.482} & \textbf{5/5} \\",
    rf"13{{,}}312 (4$\times$)           & {v4} & {b4}/5 & \textbf{{4.482}} & \textbf{{5/5}} \\",
    "table row 4x")

# 2. the flatness sentence -- three values, same wording (flatness was checked)
sub("score is 5.679~J/Mb/s at 3{,}328 decisions, 5.679 at 6{,}656 and 5.679 at\n13{,}312",
    f"score is {v1}~J/Mb/s at 3{{,}}328 decisions, {v2} at 6{{,}}656 and {v4} at\n13{{,}}312",
    "flatness sentence")

# 3. the derived matched-budget percentage
sub("against the control's\n5.679 at that same budget --- \\textbf{2.1\\%}",
    f"against the control's\n{v1} at that same budget --- \\textbf{{{pct}\\%}}",
    "matched-budget percentage")

# 4. Limitations no longer needs to apologise for a single-seed control
sub("""but the control column rests on fewer
training seeds than the treatment column, and a control is exactly where that
asymmetry is least comfortable.""",
    """and both columns rest on five
training seeds, so the coefficient is the only thing that differs anywhere in
that table.""",
    "limitations: control is now five seeds")
open(tex, "w").write(s)

c = open(chk).read()
old = '        ("ent001 @1x",              5.679, ctl["ck03328"]["J_per_Mbps"], 3),'
assert c.count(old) == 1
new = f'''        # The control is now control5's FIVE-SEED cells. Seed 42's own
        # numbers stay reachable through ctl[...] but are no longer what the
        # paper prints, so they are no longer what is checked.
        # Seed 42's own 5.679 is STILL PRINTED, in the Limitations
        # reproducibility claim ("A2C reproduced to four significant figures,
        # 5.679 both times"). Dropping every ent001 check would leave that
        # sentence unverified, so one check stays and is renamed for what it
        # now supports.
        ("A2C seed42 reproducibility", 5.679, ctl["ck03328"]["J_per_Mbps"], 3),
        ("ent001 5-seed @1x",       {v1}, C5["ck03328"]["pooled"]["J_per_Mbps"], 3),
        ("ent001 5-seed @2x",       {v2}, C5["ck06656"]["pooled"]["J_per_Mbps"], 3),
        ("ent001 5-seed @4x",       {v4}, C5["FINAL"]["pooled"]["J_per_Mbps"], 3),'''
c = c.replace(old, new)
for drop in ('        ("ent001 @2x",              5.679, ctl["ck06656"]["J_per_Mbps"], 3),\n',
             '        ("ent001 @4x",              5.679, ctl["ck13315"]["J_per_Mbps"], 3),\n'):
    assert c.count(drop) == 1
    c = c.replace(drop, "")
# c1 and the derived percentage now come from the five-seed control
c = c.replace('    c1 = ctl["ck03328"]["J_per_Mbps"]',
              '    c1 = C5["ck03328"]["pooled"]["J_per_Mbps"]')
c = c.replace('        ("raised bonus at matched budget %", 2.1,',
              f'        ("raised bonus at matched budget %", {pct},')
# load the control summary beside the others
c = c.replace('    agg = S["aggregate"]',
              '''    agg = S["aggregate"]
    C5 = json.load(open(os.path.join(
        HERE, "..", "control5", "results", "control5_summary.json")
    ))["arms"]["ent001"]''')
c = c.replace("CONTROL5_IN_REPORT = False", "CONTROL5_IN_REPORT = True")
open(chk, "w").write(c)
print("  edited: check_report_claims.py (three five-seed cells, c1, flag)")
PYEOF
[ $? -eq 0 ] || fail "the edit step failed -- report.tex restored from the backup is at $TEX.pre_finalize.$STAMP"

# ---- rebuild, verify, collect ---------------------------------------------
cd "$BASE/report" || fail "no report dir"
for i in 1 2; do pdflatex -interaction=nonstopmode report.tex >> "$LOG" 2>&1; done
pages=$(pdfinfo report.pdf 2>/dev/null | awk '/Pages/{print $2}')
log "rebuilt: $pages pages"

cd "$BASE" || fail "no base dir"
if ! "$PY" comparison/check_report_claims.py >> "$LOG" 2>&1; then
  cp "$TEX.pre_finalize.$STAMP" "$TEX"
  cp "$CHK.pre_finalize.$STAMP" "$CHK"
  fail "the claims gate refused after the edit; report.tex and the checker were
RESTORED from their backups, so the submission is exactly as it was. See $LOG."
fi
log "claims gate: PASS"
"$PY" comparison/verify_identity.py    >> "$LOG" 2>&1 && log "identity gate: PASS" \
  || fail "identity gate failed"
"$PY" curves/check_claims_curves.py    >> "$LOG" 2>&1 && log "curves gate: PASS" \
  || fail "curves gate failed"

./collect_deliverables.sh >> "$LOG" 2>&1 && log "deliverables re-collected" \
  || fail "collect_deliverables.sh failed"

touch "$HERE/results/FINALIZE_DONE"
log "=== FINALIZE COMPLETE -- the report is submission-ready ==="
log "    report: $BASE/deliverables/1-report/report.pdf ($pages pages)"
