#!/bin/bash
# ---------------------------------------------------------------------------
# # run_comparison.sh
#
# **What it is:** rebuilds the entire comparison -- gate, data, table,
# figures -- in dependency order, in seconds.
#
# ## Why this file exists
#
# Pure analysis: it reads the 3,700 evaluation files already on disk and
# runs no simulation at all, so it is cheap and safe to re-run at any time.
#
# The identity gate runs first, deliberately. If the seventeen rows are not
# comparable then the table and figures built from them are worse than
# useless, so the chain stops there rather than producing something that
# looks finished.
#
# ## How to run it
#
# ```bash
# ./run_comparison.sh
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# run_comparison.sh -- rebuild the whole 17-scenario comparison, in order.
#
# Pure analysis: it reads the 3,700 evaluation json already on disk and runs
# no simulation, so it takes seconds and can be re-run any time. Nothing here
# writes outside comparison/ and report/.
#
# The order is a dependency chain, and the gate is FIRST on purpose: if the
# arms are not the same experiment, every number downstream is meaningless,
# so there is no point computing them.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$(dirname "$HERE")/venv/bin/python"

echo "== 1/5  identity gate (same network, same worlds, same scorer)"
"$PY" "$HERE/verify_identity.py"

echo; echo "== 2/5  reduce 3,700 episodes to 17 scenarios"
"$PY" "$HERE/build_comparison.py"

echo; echo "== 3/5  tables (tex, csv, md)"
"$PY" "$HERE/emit_table.py"

echo; echo "== 4/5  figures"
"$PY" "$HERE/make_comparison_figures.py"

echo; echo "== 5/5  sync into report/ and check every claim"
"$HERE/sync_to_report.sh"
"$PY" "$HERE/check_report_claims.py"

echo; echo "comparison rebuilt."
