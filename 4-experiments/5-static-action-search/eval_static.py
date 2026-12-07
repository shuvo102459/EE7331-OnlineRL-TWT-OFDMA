#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # eval_static.py
#
# **What it is:** scores one fixed action on one world, through the same
# evaluator every other arm uses.
#
# ## Why this file exists
#
# The bandit's unit of work. Because the action is fixed and the evaluation
# is deterministic, the pair of numbers this returns for a given world
# identifies that action exactly -- which is how the search was later able
# to prove its winner was the same action the agent had found.
#
# A caution learned the hard way: that fingerprint is only an identity
# across all fifty worlds. On one world, or eight, different actions
# collide.
#
# ## What it reads, and what it writes
#
# - **Reads** nothing but its arguments: one action index, one world seed.
# - **Writes** `results/evals/a<action>_w<world>.json`, via a temp file and a
#   rename.
# - **Uses** `3-evaluation/offline_evaluate.py`, the same scorer as every
#   other arm.
#
# A "static action" means holding one of the 760 joint actions for the whole
# episode -- no learning at all. This arm asks whether simply screening those
# actions would have found what the agent found.
#
# ## How to run it
#
# ```bash
# python3 eval_static.py --action 334 --seed 90000
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
eval_static.py -- score ONE static action on ONE evaluation world.

WHY THIS FILE EXISTS. Section IV-E argues that online RL is the cheapest way to
locate a good static schedule, and bounds the cost of the alternatives
analytically. This measures the alternative instead: a successive-halving
bandit over the 380 OFDMA-off actions. For that comparison to mean anything the
static actions must be scored by the SAME evaluator as every other row in the
paper, so this calls the vendored `run_episode` with the project's OWN static
policy class, `offline_evaluate.Fixed` -- the class the "Static TWT" baseline
used. Nothing is reimplemented, so the comparison is apple-to-apple by
construction rather than by intention.

ONE (action, world) PER PROCESS INVOCATION, for the same reason
`code/eval_online.py` scores one seed per invocation: a second `Experiment` in
one process raises `boost::interprocess_exception::library_error`. The driver
owns both loops.

RESUMABLE AND CACHED. One json per (action, world); an existing file is skipped.
Evaluation is deterministic given the action, so a world scored in an early
bandit round is REUSED verbatim by every later round -- which is what makes the
whole sweep affordable (942 new episodes instead of 1,157).

Nothing in code/ or RL-room/ is modified or imported-and-patched; this reads
them.
"""
import argparse
import json
import os
import sys
import time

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

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASE, "code"))

EVAL_LO, EVAL_HI = 90000, 90050
N_TWT = 380                      # asserted against the module below
N_ASG = 19


def decode(a):
    """action index -> (schedule, assignment, ofdma), the project's own layout.

    `offline_evaluate` encodes a = ofdma*380 + sched*19 + asg (line 93) and
    decodes ofdma = a // 380 (line 266). This is the exact inverse.
    """
    return (a % N_TWT) // N_ASG, a % N_ASG, a // N_TWT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--no-build", action="store_true")
    a = ap.parse_args()

    if not (EVAL_LO <= a.seed < EVAL_HI):
        raise SystemExit(f"refusing seed {a.seed}: evaluation is reserved to "
                         f"{EVAL_LO}-{EVAL_HI - 1}")
    if not (0 <= a.action < 760):
        raise SystemExit(f"action {a.action} out of range 0..759")

    # ABSOLUTE, resolved before run_episode. `run_episode` chdirs to the ns-3
    # root to launch the simulator, so a relative --outdir would be written
    # somewhere else entirely -- the episode runs, then the write fails.
    outdir = os.path.abspath(a.outdir)
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"a{a.action:03d}_w{a.seed}.json")
    if os.path.exists(out):
        print(f"skip a{a.action} w{a.seed}: exists", flush=True)
        return 0

    if a.no_build:
        import offline_evaluate as OE
        if "--no-build" not in OE.NS3_TARGET:
            OE.NS3_TARGET = OE.NS3_TARGET + " --no-build"
    import offline_evaluate as OE

    assert OE.NUM_TWT_ACTIONS == N_TWT, (OE.NUM_TWT_ACTIONS, N_TWT)
    sched, asg, ofdma = decode(a.action)
    pol = OE.Fixed(sched, asg, ofdma)

    t0 = time.time()
    seg = f"bd{os.getpid() % 100000}"
    try:
        # identical call to code/eval_online.py's, including hold_steps=1,
        # which is the published protocol and the headline.
        res = OE.run_episode(pol, a.seed, seg, nonstationary=True,
                             sp_aligned=True, sleep_guard_us=0, hold_steps=1)
    except BaseException as e:
        print(f"a{a.action} w{a.seed} FAILED {e!r}", flush=True)
        return 1
    if res is None:
        print(f"a{a.action} w{a.seed} returned no data", flush=True)
        return 1

    res["policy"] = pol.name
    res["algo"] = "static"
    res["static_action"] = a.action
    res["static_decode"] = dict(schedule=sched, assignment=asg, ofdma=ofdma)
    res["hold_steps"] = 1
    res.pop("reward_trace", None)
    res.pop("trace", None)
    tmp = out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(res, fh)
    os.replace(tmp, out)
    jpm = (res["energy_mj_total"] / 1000.0) / res["throughput_mbps"]
    print(f"a{a.action:03d}(s{sched},g{asg},o{ofdma}) w{a.seed}: "
          f"{jpm:.3f} J/Mb/s  wall={time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
