#!/usr/bin/env bash
# # run_comparison.sh
#
# **What it is:** rebuilds the comparison -- gate, data, tables, figures, claim
# check -- in dependency order. No simulation, so it takes seconds.
#
# ## Why this file exists
#
# The seventeen rows of the main table are only a comparison if every arm was
# scored on the same worlds, by the same scorer, in the same network. That is
# not something you can tell by looking at the table. So the identity gate runs
# **first**, and the chain stops if it fails: a table built from arms that are
# not the same experiment is worse than no table, because it looks finished.
#
# ## Two kinds of stage, and why some may be skipped
#
# Stages 1 and 2 rebuild the comparison *from the raw per-episode
# evaluations* -- about 3,700 files, including the offline project's. Those
# raw files are not in this repository: they belong to the earlier offline
# study, and shipping them would add gigabytes. If they are not beside this
# checkout, these two stages are skipped with a notice.
#
# Stages 3, 4 and 5 work entirely from the frozen `comparison_17.json` that
# *is* committed here, so they run on a fresh clone. That is the normal case,
# and it is enough to regenerate every table and figure in the report and
# re-check all 140 of its numbers.
#
# In other words: a skipped stage 1 does not mean something is broken. It means
# you have the frozen results rather than the raw evaluations they were reduced
# from, which is what a clone of this repository gives you.
#
# ## What happens when it runs, step by step
#
# 1. **Identity gate** -- proves the arms are the same experiment. Needs raw.
# 2. **Reduce** -- turns ~3,700 evaluations into the 17 scenario rows. Needs raw.
# 3. **Tables** -- writes the LaTeX, CSV and Markdown tables from the json.
# 4. **Figures** -- redraws the plots. Needs the figure helper; see the notice
#    it prints if that is absent. The built figures are committed either way.
# 5. **Sync and check** -- copies the generated artefacts into `report/`, then
#    re-derives all 140 numbers the report prints and fails if any disagrees.
#
# ## What it reads, and what it writes
#
# - **Reads** the raw evaluations when they are present, and otherwise the
#   committed `results/comparison_17.json`.
# - **Writes** the tables into `results/`, the figures into `results/figures/`,
#   then copies both into `report/` and rebuilds nothing else.
# - **Runs, in order:** `verify_identity.py`, `build_comparison.py`,
#   `emit_table.py`, `emit_ofdma_pairs.py`, `make_comparison_figures.py`,
#   `make_fig_compare_1col.py`, `sync_to_report.sh` and `report/verify.sh`.
#
# Stages 1 and 2 need the raw per-episode evaluations, which are not in this
# repository. They are skipped with a notice in a fresh clone, and that is the
# normal case -- the remaining stages work from the frozen JSON and are enough
# to regenerate every display item in the report and re-check all 140 of its
# numbers.
#
# ## How to run it
#
# ```bash
# bash 5-analysis/run_comparison.sh
# ```
#
# It uses `venv/bin/python` if you made one, and `python3` otherwise.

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
