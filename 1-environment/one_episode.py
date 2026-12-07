#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # one_episode.py
#
# **What it is:** runs a single episode and prints one line of JSON -- the
# quickest way to check the whole stack works.
#
# ## Why this file exists
#
# Before committing hours to a training grid it is worth knowing that
# Python can start the simulator, exchange 42 decisions with it and get
# sensible numbers back. That is all this does.
#
# It is a standalone process rather than a worker in a pool, and for a real
# reason: the environment starts the simulator as a child process, and a
# pool worker is not allowed to have children. Every parallel part of this
# project is therefore built from independent processes, and this check
# uses the same shape so that it measures something we actually run.
#
# ## What it reads, and what it writes
#
# - **Reads** nothing but its command-line arguments.
# - **Writes** nothing; it prints one `RESULT {...}` JSON line.
# - **Uses** `twt_online_env.py` and `offline_evaluate.py`.
#
# A single episode, start to finish, in one command. It is the smallest thing
# that proves the simulator, the bridge, the environment and the reward are all
# talking to each other -- so it is the right first thing to run on a new
# machine, and the right thing to reach for when a long run starts failing.
#
# ## How to run it
#
# ```bash
# python3 one_episode.py --seed 100 --reward eq1
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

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
