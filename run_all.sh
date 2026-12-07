#!/usr/bin/env bash
# # run_all.sh
#
# ## Purpose
# Coordinate the project's build, verification, experiment, and analysis
# stages.
#
# ## Connections
# Calls the shell drivers and report checker. The analysis mode works from
# the packaged results.
#
# ## Expected result
# Stage results and a checked report when the available prerequisites
# allow it.
#
# ## Invocation notes
# Run from the repository root:
#
# ```bash
# bash run_all.sh --analysis
# ```
#
# Use `--gates` for verification only. The full run requires the ns-3 setup.
#

set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
PY="${PY:-python3}"

say(){ printf '\n=== %s ===\n' "$*"; }
die(){ printf '\nSTOPPED: %s\n' "$*" >&2; exit 1; }

# The gates come first and they are allowed to stop the run. That ordering is
# the whole point: each one proves a property that every later stage assumes.
# A gate has three outcomes, not two, and conflating them is how a clone of
# this repository looks broken when it is merely incomplete:
#
#   0  the property holds
#   3  the inputs this gate needs are not on this machine  -> skip, say why
#   *  the property does NOT hold                          -> stop the run
#
# Exit 3 is defined in 6-verification/gate_paths.py. Gates 1 and 1b need the
# offline study's datasets, which are hundreds of megabytes and are not
# shipped here; without them there is nothing to compare against, which is a
# different thing from a failed comparison.
# ## Gate exit statuses
# Distinguish a missing input from a failed check.
run_gate(){
  local script="$1" name="$2" why="$3"
  $PY "$script"
  local rc=$?
  case "$rc" in
    0) return 0 ;;
    3) printf '  %s SKIPPED -- its inputs are not on this machine\n' "$name"
       SKIPPED=$((SKIPPED + 1)); return 0 ;;
    *) die "$name failed: $why" ;;
  esac
}

gates(){
  say "verification gates"
  SKIPPED=0
  # Gate 0 first, because it is the cheapest and because the repository was
  # once published with its own entry point unable to import. It reads every
  # file rather than running it.
  run_gate 6-verification/gate0_imports.py "Gate 0" \
    "a file cannot import a module this repository already contains."
  run_gate 6-verification/gate1_reward_identity.py  "Gate 1" \
    "the online reward does not reproduce the offline one. Nothing downstream is comparable."
  run_gate 6-verification/gate1b_preset_identity.py "Gate 1b" \
    "a preset reward does not reproduce its stored array."
  run_gate 6-verification/gate2_env_identity.py     "Gate 2" \
    "the environment is not the MDP the published results came from."
  run_gate 6-verification/gate3_nonaligned_target.py "Gate 3" \
    "a budget that is not a whole number of episodes does not terminate."
  if [ "$SKIPPED" -gt 0 ]; then
    echo "gates: $SKIPPED skipped for missing inputs, none failed"
    echo "       the report can still be checked: bash report/verify.sh"
  else
    echo "all gates passed"
  fi
}

# ## Archived-data analysis
# Build the comparison and check the report.
analysis(){
  say "rebuilding comparison, figures and report"
  ./5-analysis/run_comparison.sh || die "the comparison failed to rebuild"
  if command -v latexmk >/dev/null; then
    ( cd report/extended-version && latexmk -pdf -interaction=nonstopmode -halt-on-error report-extended.tex ) \
      || die "report PDF failed to build"
  else
    echo "note: latexmk unavailable, keeping the built PDF"
  fi
  say "checking the report against archived results"
  # Via verify.sh, which knows where the frozen run data is. Setting the two
  # environment variables here by hand got it wrong once: the checker wants the
  # directory that *contains* results/comparison_17.json, not the results
  # directory itself, and the mistake only shows up as a file-not-found at the
  # very end of a long run.
  bash report/verify.sh || die "a number in the report no longer matches the data"
}

# ## Entry modes
# Select verification, analysis, or the full experiment.
case "${1:-all}" in
  --gates)    gates; exit 0 ;;
  --analysis) analysis; exit 0 ;;
  all|"")     ;;
  *)          die "unknown option: $1 (try --gates or --analysis)" ;;
esac

say "step 1/6  proving the simulator builds"
./4-experiments/3-five-seed-confirmation/build_gate.sh || die "the ns-3 scenario does not build; see README.md section 2"

gates

say "step 3/6  training the main grid (days -- resumable, safe to interrupt)"
./2-training/supervise_online.sh || die "training stopped with an error"

say "step 4/6  scoring every policy on the fifty reserved worlds"
./3-evaluation/run_eval_stage.sh || die "evaluation stopped with an error"

say "step 5/6  the six follow-up experiments"
for driver in \
    1-learning-curves/run_curves.sh \
    2-entropy-and-budget/run_budget.sh \
    3-five-seed-confirmation/run_seeds5.sh \
    4-control-interval-ablation/run_hold10.sh \
    5-static-action-search/run_bandit.sh \
    6-entropy-control/run_control5.sh; do
  path="4-experiments/$driver"
  echo "  --- ${driver%/*} ---"
  ( cd "${path%/*}" && bash "${path##*/}" ) || die "${driver%/*} failed"
done

analysis
say "done -- report/extended-version/report-extended.pdf is checked"
