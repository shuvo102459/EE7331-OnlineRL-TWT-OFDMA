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

# By default, check against the frozen run data committed to this repository,
# and against the eight-page report sitting beside this script.
DATA="${DATA:-$REPO/run-data/comparison}"
REPORT="${REPORT:-$HERE}"
# Allow REPORT to be given relative to the repository root, which is how you
# would naturally type it from there.
[[ -d "$REPORT" ]] || REPORT="$REPO/$REPORT"

if [[ ! -f "$DATA/results/comparison_17.json" ]]; then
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
GATE="$REPO/6-verification/check_report_claims.py"

CLAIMS_DATA_DIR="$DATA" CLAIMS_REPORT_DIR="$REPORT" python3 "$GATE"
