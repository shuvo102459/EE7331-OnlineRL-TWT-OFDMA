#!/usr/bin/env bash
# # run_comparison.sh
#
# ## Purpose
# Regenerate the available comparison artifacts and check the report.
#
# ## Connections
# Calls loaders, table and plot scripts, `sync_to_report.sh`, and
# report/`verify.sh`. Raw reduction and plotting depend on extra inputs.
#
# ## Expected result
# Rebuilt tables and a verification result, with diagnostics for stages
# that were skipped.
#
# ## Invocation notes
# ```bash
# bash 5-analysis/run_comparison.sh
# ```
#
# It uses `venv/bin/python` if you made one, and `python3` otherwise.
#

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"

# Use the project venv when it exists; fall back to the system interpreter so
# the frozen-data stages work without any setup at all.
if [[ -x "$REPO/venv/bin/python" ]]; then
  PY="$REPO/venv/bin/python"
else
  PY="$(command -v python3)"
fi
echo "python: $PY"

# Stages 1 and 2 need the raw evaluations. arms.py reads them through this map.
if [[ -f "$REPO/data/baseline_map.json" ]]; then
  HAVE_RAW=1
else
  HAVE_RAW=0
fi

if [[ "$HAVE_RAW" == "1" ]]; then
  echo; echo "== 1/5  identity gate (same network, same worlds, same scorer)"
  "$PY" "$HERE/verify_identity.py"

  echo; echo "== 2/5  reduce ~3,700 episodes to 17 scenarios"
  "$PY" "$HERE/build_comparison.py"
else
  echo
  echo "== 1/5  identity gate   -- SKIPPED, raw evaluations not present"
  echo "== 2/5  reduce episodes -- SKIPPED, raw evaluations not present"
  echo
  echo "   This is the expected result in a clone of this repository. These"
  echo "   two stages rebuild results/comparison_17.json from the per-episode"
  echo "   evaluation files of both studies, which are not shipped here. The"
  echo "   frozen comparison_17.json they produced is committed, and the"
  echo "   stages below rebuild everything in the report from it."
fi

echo; echo "== 3/5  tables (tex, csv, md)"
"$PY" "$HERE/emit_table.py"
"$PY" "$HERE/emit_ofdma_pairs.py"

echo; echo "== 4/5  figures"
"$PY" "$HERE/make_comparison_figures.py" || {
  echo "   figures not redrawn; the committed PDFs under figures/ are unchanged"
}
"$PY" "$HERE/make_fig_compare_1col.py" || {
  echo "   Fig. 2 not redrawn; the committed PDF under figures/ is unchanged"
}

echo; echo "== 5/5  sync into report/ and check every claim"
bash "$HERE/sync_to_report.sh"
bash "$REPO/report/verify.sh"

echo; echo "comparison rebuilt."
