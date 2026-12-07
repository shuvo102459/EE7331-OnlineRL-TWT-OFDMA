#!/usr/bin/env bash
# # sync_to_report.sh
#
# ## Purpose
# Copy available generated figures and tables into the report input
# directory.
#
# ## Connections
# Called by `run_comparison.sh` after the analysis stages produce their
# outputs.
#
# ## Expected result
# A list of synchronized report inputs. The extended report's formatted
# source table is maintained separately.
#
# ## Invocation notes
# ```bash
# bash 5-analysis/sync_to_report.sh
# ```
#
# You do not normally call it yourself: `run_comparison.sh` runs it as its last
# stage, and `run_all.sh --analysis` runs that.
#

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
R="$REPO/report"
mkdir -p "$R/figures" "$R/tables"

n=0

# Figures. Each line lists the places a figure might have been generated, in
# priority order; the first one found wins.
for base in Fig1_learning_curves Fig2_exploration_cost \
            Fig2_scenario_comparison_1col \
            Fig3_scenario_comparison Fig4_energy_throughput_plane; do
  for src in "$REPO/figures/$base.pdf" \
             "$HERE/results/figures/$base.pdf" \
             "$REPO/run-data/curves/results/figures/$base.pdf"; do
    if [[ -f "$src" ]]; then
      cp -f "$src" "$R/figures/"
      echo "  fig   $base.pdf"
      n=$((n + 1))
      break
    fi
  done
done

# Tables.
for base in table_17_scenarios table_online table_ofdma_pairs; do
  for src in "$REPO/results/$base.tex" \
             "$HERE/results/$base.tex" \
             "$REPO/run-data/curves/results/$base.tex"; do
    if [[ -f "$src" ]]; then
      cp -f "$src" "$R/tables/"
      echo "  table $base.tex"
      n=$((n + 1))
      break
    fi
  done
done

echo "synced $n artefact(s) into report/"
