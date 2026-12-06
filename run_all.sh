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
# ## How to run it
#
# ```bash
# ./run_all.sh            # everything
# ./run_all.sh --gates    # just the verification gates (minutes, no training)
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
gates(){
  say "verification gates"
  $PY 6-verification/gate1_reward_identity.py  || die "Gate 1 failed: the online reward does not reproduce the offline one. Nothing downstream is comparable."
  $PY 6-verification/gate1b_preset_identity.py || die "Gate 1b failed: a preset reward does not reproduce its stored array."
  $PY 6-verification/gate2_env_identity.py     || die "Gate 2 failed: the environment is not the MDP the published results came from."
  $PY 6-verification/gate3_nonaligned_target.py|| die "Gate 3 failed: a budget that is not a whole number of episodes does not terminate."
  echo "all gates passed"
}

analysis(){
  say "rebuilding comparison, figures and report"
  ./5-analysis/run_comparison.sh || die "the comparison failed to rebuild"
  ( cd report && latexmk -pdf -interaction=nonstopmode report.tex >/dev/null 2>&1 ) \
    || echo "note: LaTeX not available, skipping the PDF rebuild"
  say "checking every number in the report against the data"
  CLAIMS_REPORT_DIR="$HERE/report" CLAIMS_DATA_DIR="$HERE/results" \
    $PY 6-verification/check_report_claims.py || die "a number in the report no longer matches the data"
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
for arm in 1-learning-curves 2-entropy-and-budget 3-five-seed-confirmation \
           4-control-interval-ablation 5-static-action-search 6-entropy-control; do
  d="4-experiments/$arm"
  drv="$(ls "$d"/run_*.sh 2>/dev/null | head -1)"
  [ -n "$drv" ] || { echo "  no driver in $d, skipping"; continue; }
  echo "  --- $arm ---"
  ( cd "$d" && "./$(basename "$drv")" ) || echo "  $arm stopped with an error; continuing with the rest"
done

analysis
say "done -- report/report.pdf is rebuilt and verified"
