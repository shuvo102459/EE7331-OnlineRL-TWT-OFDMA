#!/usr/bin/env bash
# Check predefined report values against archived results and validate the four
# headline comparison figures in the abstract. Requires Python with NumPy.
#
# Run: bash report/verify.sh
# REPORT can point to a different directory containing the LaTeX source.
# DATA can point to another directory containing results/comparison_17.json.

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
REPORT="${REPORT:-$HERE/extended-version}"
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

# Prefer the checker next to the report. Its copy under 6-verification is
# available in the submission repository alongside the other checks.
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
