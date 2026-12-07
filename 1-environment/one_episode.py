#!/usr/bin/env python3
# # one_episode.py
#
# ## Purpose
# Smoke test the Python to ns-3 connection with one episode.
#
# ## Connections
# Uses `twt_online_env.py` and the selected reward to drive the simulator.
#
# ## Expected result
# A terminal JSON result with the step count, elapsed time, and energy
# when the episode completes.
#
# ## Invocation notes
# From the repository root, after building ns-3 and the Python module:
#
# ```bash
# python3 1-environment/one_episode.py --seed 100
# ```

"""
one_episode.py -- run exactly one episode and print a json line.

Deliberately a standalone PROCESS, not a pool worker. `TwtOnlineEnv` spawns the
simulator as a child process, and a daemonic multiprocessing.Pool worker may
not have children ("daemonic processes are not allowed to have children"), so
parallelism in this project is always K independent OS processes -- which is
also the work-queue architecture the training stage uses. The measurement must
share that architecture or it measures something we will never run.
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import os
import sys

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

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--prefix", default="p2")
ap.add_argument("--no-build", action="store_true")
ap.add_argument("--action", type=int, default=5)
ap.add_argument("--hold", type=int, default=1)
a = ap.parse_args()

import offline_evaluate as OE
if a.no_build:
    OE.NS3_TARGET = OE.NS3_TARGET + " --no-build"
from twt_online_env import TwtOnlineEnv

t0 = time.time()
env = TwtOnlineEnv(seg_prefix=a.prefix, hold_steps=a.hold, worker=0)
out = {"seed": a.seed, "no_build": a.no_build, "pid": os.getpid()}
try:
    env.reset(seed=a.seed)
    out["reset_s"] = round(time.time() - t0, 2)
    n = 0
    while True:
        _s, _r, term, _t, info = env.step(a.action)
        n += 1
        if term:
            break
    out.update(ok=True, steps=n, seconds=round(time.time() - t0, 2),
               energy_mj_total=info.get("energy_mj_total"))
except Exception as e:
    out.update(ok=False, error=repr(e)[:400], seconds=round(time.time() - t0, 2))
finally:
    try:
        env.close()
    except Exception:
        pass
print("RESULT " + json.dumps(out), flush=True)
