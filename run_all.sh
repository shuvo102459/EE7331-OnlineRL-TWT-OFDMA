#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# # run_all.sh
#
# **What it is:** the one-stop pipeline. It runs the whole study, in order,
# from a freshly cloned repository to a rebuilt report.
#
# ## Read this before you start it
#
# This is days of work, not minutes. The simulator delivers about a quarter of
# a decision per second per worker and does not speed up past four workers, so
# a single training run of 3,328 decisions takes roughly 3.6 hours and the full
# grid of sixty runs took days. Stage times are listed in README.md section 8.
#
# Nothing here needs babysitting -- every stage writes its state to disk and
# recomputes what is left when it restarts -- but you do need to leave the
# machine on.
#
# ## If you only want the numbers and the figures
#
# Skip this entirely. Everything the report prints is already in `results/`,
# and `./5-analysis/run_comparison.sh` rebuilds every table and figure from
# those files in a few seconds without touching the simulator. That is the
# right way to check the results; this script is how they were produced.
#
# ## What it does, step by step
#
# 1. Checks the simulator builds, and repairs the build cache if it is corrupt.
# 2. Runs the three verification gates. If any fails, it stops -- a reward or
#    environment mismatch found after sixty training runs would waste them all.
# 3. Trains the main grid: three algorithms x four rewards x five seeds.
# 4. Scores every trained policy on the fifty reserved evaluation worlds.
# 5. Runs the six follow-up experiments described in README.md section 5.
# 6. Rebuilds the comparison, the figures and the report, then verifies that
#    every number in the report still matches the data.
#
# ## What it reads, and what it writes
#
# - **Reads** the simulator source, the frozen dataset under `data/`, and
#   whatever state earlier stages already wrote -- which is how it knows what
#   is left to do when you restart it.
# - **Writes** training runs and their evaluations under each stage's own
#   `results/`, then the tables and figures, then the rebuilt `report.pdf`.
# - **Runs, in order:** the gates in `6-verification/`, the training drivers in
#   `2-training/` and `4-experiments/`, the evaluation in `3-evaluation/`, then
#   `5-analysis/run_comparison.sh` and `report/verify.sh`.
#
# `--gates`, `--analysis` and the other flags let you run one band of that
# chain on its own; `--analysis` is the one worth knowing, because it rebuilds
# everything the report prints in seconds and needs no simulator.
#
# ## How to run it
#
# ```bash
# ./run_all.sh            # everything
# ./run_all.sh --gates    # just the verification gates. Gates 1 and 1b are
#                         # seconds; 2 and 3 drive the simulator, so allow
#                         # tens of minutes. Both skip without it.
# ./run_all.sh --analysis # just rebuild tables, figures and report (seconds)
# ```
# ---------------------------------------------------------------------------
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
