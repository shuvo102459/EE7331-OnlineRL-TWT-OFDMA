#!/usr/bin/env python3
# # bandit_rank.py
#
# ## Purpose
# Rank the fixed actions that remain after a static search round.
#
# ## Connections
# Reads evaluation JSON from `eval_static.py` and is called by
# `run_bandit.sh` between rounds.
#
# ## Expected result
# A ranking used to select the actions evaluated in the next round.
#
# ## Invocation notes
# From this directory, after the evaluations for the specified actions
# and worlds are available:
#
# ```bash
# python3 bandit_rank.py --actions 0-379 --worlds 90000-90000 --top 95
# ```

"""bandit_rank.py -- rank static actions by the PUBLISHED metric, nothing else.

Efficiency is mean(E)/mean(T) over the worlds an action has been scored on --
a RATIO OF MEANS, exactly as comparison/ and seeds5/ compute it. A mean of
per-world ratios is a different (Jensen-biased) quantity and would make the
bandit's ranking incomparable with the table it is being compared against.

Prints "<action> <J/Mb/s> <n_worlds>" per line, best first. Actions missing any
requested world are DROPPED and listed on stderr, so a round can never
silently rank an action on fewer episodes than its rivals.
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def score(evdir, action, worlds):
    E = T = 0.0
    n = 0
    for w in worlds:
        f = os.path.join(evdir, f"a{action:03d}_w{w}.json")
        if not os.path.exists(f):
            return None
        j = json.load(open(f))
        E += j["energy_mj_total"] / 1000.0
        T += j["throughput_mbps"]
        n += 1
    return (E / T, n) if n and T > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evdir", default=os.path.join(HERE, "results", "evals"))
    ap.add_argument("--actions", required=True, help="comma list or LO-HI")
    ap.add_argument("--worlds", required=True, help="LO-HI inclusive")
    ap.add_argument("--top", type=int, default=0)
    a = ap.parse_args()

    if "-" in a.actions and "," not in a.actions:
        lo, hi = (int(x) for x in a.actions.split("-"))
        acts = list(range(lo, hi + 1))
    else:
        acts = [int(x) for x in a.actions.split(",") if x != ""]
    wlo, whi = (int(x) for x in a.worlds.split("-"))
    worlds = list(range(wlo, whi + 1))

    out, missing = [], []
    for act in acts:
        s = score(a.evdir, act, worlds)
        if s is None:
            missing.append(act)
        else:
            out.append((s[0], act, s[1]))
    out.sort()
    if missing:
        sys.stderr.write(f"rank: {len(missing)} of {len(acts)} actions "
                         f"incomplete over worlds {wlo}-{whi}, dropped: "
                         f"{missing[:12]}{'...' if len(missing) > 12 else ''}\n")
    for v, act, n in (out[:a.top] if a.top else out):
        print(f"{act} {v:.6f} {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
