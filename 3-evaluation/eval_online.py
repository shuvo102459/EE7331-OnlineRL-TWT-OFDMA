#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # eval_online.py
#
# **What it is:** scores one trained policy on the fifty reserved
# evaluation worlds, using the published evaluation path.
#
# ## Why this file exists
#
# This is where an online policy becomes a row in the results table. It
# hands the trained model to the same evaluation routine the offline
# methods went through, on the same fifty worlds, with the same settings --
# so the numbers it writes are directly comparable with the twelve thousand
# evaluation files already on disk.
#
# One world per process invocation, and that is forced rather than chosen:
# starting a second simulator in the same process fails in Boost shared
# memory. The loop over worlds therefore lives in the shell script, which
# is the same pattern the published evaluator used.
#
# It is resumable per world, so an interrupted evaluation carries on
# instead of starting over. The evaluation worlds are never trained on.
#
# ## What it reads, and what it writes
#
# - **Reads** a run's `model.zip`, via `sb3_policy_adapter.py`.
# - **Writes** one `eval_<tag>_s<seed>.json` per world into the run directory,
#   written to a temporary name and renamed into place so a kill mid-write
#   cannot leave a half-file that later parses as real data.
# - **Run by** `run_eval_stage.sh`, which owns the loop over the fifty worlds.
# - **Comes before** `5-analysis/build_comparison.py`, which reduces these
#   files into the seventeen rows.
#
# ## How to run it
#
# ```bash
# python3 eval_online.py --run-dir ../results/runs/a2c_eq1_s42 --seed 90000
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
eval_online.py -- score a trained online policy by the PUBLISHED protocol.

Calls the vendored `run_episode` directly with an `SB3Policy`, on the reserved
evaluation seeds 90000-90049, with `--sp-aligned` and the sleep guard disabled.
That is byte-for-byte the path the five offline arms were scored on, so the
resulting json are drop-in comparable with the 12,550 already on disk -- same
keys, same metric assembly, same episode accounting.

ONE SEED PER PROCESS INVOCATION, and that is not a style choice. A second
`Experiment` constructed in the same process raises
`boost::interprocess_exception::library_error` -- measured: seed 90000 scored
fine, seed 90001 failed in the same process. The published `evaluate.py` does
exactly one `run_episode` per invocation (`s = seeds[0]`) and drives its 50-seed
sweep by RE-INVOKING the process; that is the pattern proven across all 12,550
offline evaluations, and it is why the env wraps each episode in a child process
too. `run_eval_stage.sh` owns the seed loop.

Writes one json per (policy, seed) under the policy's own directory, and is
RESUMABLE at per-seed granularity: an existing json is skipped, so an
interrupted evaluation continues instead of restarting. Each file carries
energy, throughput and **fairness**, which is what the comparison table needs.

The evaluation seeds are NEVER trained on: training draws from 100-2505, the
same worlds the offline dataset was logged from.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# --- find the project's other code folders -------------------------------
# This repository groups modules by role, so a sibling folder's module is not
# importable by default. project_paths.py at the repository root is the single
# place that knows the layout; this walks up to find it and lets it do the
# work. See that file for why this is not done per-script.
_d = os.path.dirname(os.path.abspath(__file__))
while _d != os.path.dirname(_d) and not os.path.exists(
        os.path.join(_d, "project_paths.py")):
    _d = os.path.dirname(_d)
if _d not in sys.path:
    sys.path.insert(0, _d)
import project_paths as _pp  # noqa: E402
_pp.add_code_paths()
# -------------------------------------------------------------------------

EVAL_LO, EVAL_HI = 90000, 90050


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to model.zip")
    ap.add_argument("--algo", default=None)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--hold", type=int, default=1,
                    help="1 = the published protocol and the headline")
    ap.add_argument("--seed", type=int, required=True,
                    help="exactly one evaluation seed; see the module docstring")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    if not (EVAL_LO <= a.seed < EVAL_HI):
        raise SystemExit(
            f"refusing seed {a.seed}: evaluation is reserved to "
            f"{EVAL_LO}-{EVAL_HI - 1}; training uses 100-2505")

    os.makedirs(a.outdir, exist_ok=True)
    if a.no_build:
        import offline_evaluate as OE
        if "--no-build" not in OE.NS3_TARGET:
            OE.NS3_TARGET = OE.NS3_TARGET + " --no-build"
    import offline_evaluate as OE
    from sb3_policy_adapter import SB3Policy

    pol = SB3Policy(a.model, algo=a.algo)
    tag = a.tag or f"h{a.hold}"
    out = os.path.join(a.outdir, f"eval_{tag}_s{a.seed}.json")
    if os.path.exists(out):
        print(f"skip seed {a.seed}: {out} exists", flush=True)
        return 0

    print(f"policy {pol}  seed {a.seed}", flush=True)
    t0 = time.time()
    # Segment name must be unique across concurrent evaluators AND across
    # episodes; run_episode appends the seed itself.
    seg = f"ev{os.getpid() % 100000}{tag}"
    try:
        res = OE.run_episode(pol, a.seed, seg,
                             nonstationary=True, sp_aligned=True,
                             sleep_guard_us=0, hold_steps=a.hold)
    except BaseException as e:
        print(f"seed {a.seed} FAILED {e!r}", flush=True)
        return 1
    if res is None:
        print(f"seed {a.seed} returned no data", flush=True)
        return 1

    res["policy"] = pol.name
    res["algo"] = pol.algo
    res["hold_steps"] = a.hold
    res["model"] = os.path.abspath(a.model)
    # reward_trace is 42 dicts per file; across 1,800 files it would dominate
    # the on-disk size and the aggregate needs none of it.
    res.pop("reward_trace", None)
    res.pop("trace", None)
    tmp = out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(res, fh)
    os.replace(tmp, out)
    print(f"seed {a.seed}: E={res['energy_mj_total']/1000:.1f} J "
          f"tput={res['throughput_mbps']:.2f} fair={res['fairness']:.3f} "
          f"ofdma={100*res['ofdma_on_share']:.0f}% wall={time.time()-t0:.0f}s",
          flush=True)
    return 0





if __name__ == "__main__":
    sys.exit(main())
