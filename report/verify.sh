#!/usr/bin/env bash
# # verify.sh
#
# **What it is:** the fact-checker for the report. It re-reads every number
# printed in `report.tex` straight out of the run data and complains if any of
# them disagrees.
#
# ## Why this file exists
#
# A report with 140 numbers in it is a report with 140 chances to mistype
# something. Worse, numbers go stale: you rerun an experiment, the mean shifts
# in the third decimal, and the sentence in the paper quietly becomes false.
# Proof-reading cannot catch that, because the sentence still *looks* right.
#
# So the numbers are not trusted to a human eye. This script pulls each one out
# of the JSON the experiments wrote and compares it against the string in the
# LaTeX source. If a number was edited by hand, or an experiment was rerun and
# the text was not updated, you find out here instead of in the viva.
#
# ## What happens when it runs, step by step
#
# 1. It works out where it lives, so you can call it from any directory.
# 2. It points the checker at `run-data/`, the frozen copy of the experiment
#    output that ships inside this repository. That is what makes the check
#    work for somebody who just cloned the repo and has run nothing yet.
# 3. It points the checker at this `report/` folder, so the LaTeX it reads is
#    the one sitting next to it.
# 4. It runs the checker, which prints one line per claim it verified and a
#    tally at the end.
#
# A line marked NOTE is not a failure. It means a claim the checker knows how
# to test is no longer in the eight-page report, because that passage was cut to
# meet the page limit. Those claims are still checked in the longer version
# under `extended-version/`, which passes with no NOTEs at all.
#
# ## What it reads, and what it writes
#
# - **Reads** `report.tex` and `results/comparison_17.json`, plus the per-run
#   evaluation files for the claims that need them. It hunts for both rather
#   than assuming a layout, so it works in the live project and in a clone.
# - **Writes** nothing. It prints the tally and its exit status is the answer:
#   zero if every claim matches, non-zero if any does not.
# - **Runs** `check_report_claims.py`, taking whichever copy it finds first.
# - **Comes last**, after `sync_to_report.sh` has put the generated tables and
#   figures in place -- checking the report before the sync would check the
#   previous round's numbers.
#
# ## How to run it
#
# ```bash
# bash report/verify.sh
# ```
#
# Expect the last line to read `140/140 numeric claims match the data`.
# Anything else means the report and the data have drifted apart, and the
# report is the thing that is wrong.
#
# To check the longer version instead of the eight-page one:
#
# ```bash
# REPORT=report/extended-version bash report/verify.sh
# ```
#
# That one passes with 140/140 and *no* NOTEs, which is the point of keeping
# it: every NOTE in the short version is a passage that was cut for the page
# limit, not a claim that broke.
#
# To check against a live project tree instead of the frozen copy, override the
# data directory:
#
# ```bash
# DATA=/path/to/wifi6-twt-online/comparison bash report/verify.sh
# ```

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"

# Where the frozen run data is. The first candidate is this repository's own
# copy; the others let the same script work from the submission folder, where
# report/ sits beside the data instead of inside the same tree.
pick_data() {
  local c
  for c in "$REPO/run-data/comparison" \
           "$REPO/EE 7331 Final Project report - github/run-data/comparison" \
           "$HERE/../5-run-data/comparison"; do
    if [[ -f "$c/results/comparison_17.json" ]]; then
      printf '%s' "$c"
      return 0
    fi
  done
  return 1
}
DATA="${DATA:-$(pick_data || true)}"
REPORT="${REPORT:-$HERE}"
# Allow REPORT to be given relative to the repository root, which is how you
# would naturally type it from there.
[[ -d "$REPORT" ]] || REPORT="$REPO/$REPORT"

if [[ -z "$DATA" || ! -f "$DATA/results/comparison_17.json" ]]; then
  echo "verify.sh: cannot find comparison_17.json under $DATA" >&2
  echo "           pass DATA=<dir containing results/comparison_17.json>" >&2
  exit 2
fi

if [[ ! -d "$REPORT" ]]; then
  echo "verify.sh: no such report directory: $REPORT" >&2
  exit 2
fi

# The checker itself lives in 6-verification/, with the other gates. There is
# deliberately only one copy of it: an earlier version of this repository had
# the same file in two places and they had already drifted apart, which is the
# precise failure the checker exists to prevent.
# Likewise for the checker: next to this script in the submission folder, or
# in 6-verification/ in the repository, where it lives with the other gates.
# There is deliberately only ONE copy of it per tree: an earlier version of
# this repository had the same file in two places and they had already drifted
# apart, which is the precise failure the checker exists to prevent.
GATE=""
for c in "$HERE/check_report_claims.py" \
         "$REPO/6-verification/check_report_claims.py"; do
  [[ -f "$c" ]] && { GATE="$c"; break; }
done
if [[ -z "$GATE" ]]; then
  echo "verify.sh: cannot find check_report_claims.py" >&2
  exit 2
fi

CLAIMS_DATA_DIR="$DATA" CLAIMS_REPORT_DIR="$REPORT" python3 "$GATE"
