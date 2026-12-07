#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # arms.py
#
# **What it is:** the list of the seventeen scenarios in one place, plus
# the loader every analysis script uses to find their results.
#
# ## Why this file exists
#
# The full results set mixes seventeen scenarios with four reward variants.
# The headline comparison is one column of that, and it is exactly these
# seventeen rows: nine non-learning baselines, five offline algorithms and
# three online ones.
#
# Writing that ordering down once, here, is what stops a figure, a table
# and a verification gate from disagreeing about which row is row seven.
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ## What it reads, and what it writes
#
# - **Reads** `data/baseline_map.json`, which says where each non-learning
#   baseline's evaluation files live, and then the per-episode `*.json` files
#   of every arm it is asked for.
# - **Writes** nothing. It is a library, not a step.
# - **Used by** `build_comparison.py`, `analysis_notebook.py` and
#   `verify_identity.py`, so all three agree on what the seventeen scenarios
#   are and how each one is loaded.
#
#
# ## How to run it
#
# It is imported, not run. To see what it resolves to:
#
# ```bash
# python3 -c "import sys; sys.path.insert(0,'5-analysis'); \
#     import arms; print(len(arms.SCENARIOS), 'scenarios')"
# ```
# ---------------------------------------------------------------------------

"""
arms.py -- the 17 scenarios, in the order the project defines them, and the
one loader every script in comparison/ uses to reach their json.

WHY A SEPARATE MODULE. The 41-row table mixes 17 scenarios with 4 reward
variants. The headline comparison is the Eq.(1) column alone, and that column
IS exactly the 17 scenarios: 9 non-learning baselines + 5 offline algorithms +
3 online algorithms. Writing that ordering down once, here, is what keeps a
figure, a table and a gate from disagreeing about which row is row 7.

READ ONLY. Every path below is read; nothing in comparison/ writes outside
comparison/. The baseline and offline trees are chmod dr-xr-xr-x.
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ONLINE = os.path.abspath(os.path.join(HERE, ".."))
TWT = os.path.abspath(os.path.join(ONLINE, ".."))

NUM_STA = 16          # asserted against both trees' constants by verify_identity.py
N_ACTIONS = 760       # 2 OFDMA states x 20 TWT schedules x 19 group assignments
EVAL_LO, EVAL_HI = 90000, 90050
N_WORLDS = EVAL_HI - EVAL_LO

_BMAP = json.load(open(os.path.join(ONLINE, "data", "baseline_map.json")))

# (number, label, kind, how to find the json)
#   baseline -> one directory of 50 json
#   offline  -> <root>/s*_<algo>/, one directory per training seed
#   online   -> <ONLINE>/results/runs/<algo>_eq1_s*/eval_h1_s*.json
SCENARIOS = []
for i, b in enumerate(_BMAP["baselines"], 1):
    SCENARIOS.append(dict(n=i, label=b["label"], kind="baseline",
                          src=("dir", os.path.join(TWT, b["dir"]))))

_OFF_ROOT = os.path.join(TWT, _BMAP["offline"]["eq1"])
for i, (algo, label) in enumerate(
        [("iql", "IQL"), ("dueling", "Dueling+CQL"), ("dqn", "DQN+CQL"),
         ("ddqn", "DDQN"), ("bc", "BC")], 10):
    SCENARIOS.append(dict(n=i, label=label, kind="offline", algo=algo,
                          src=("fits", os.path.join(_OFF_ROOT, f"s*_{algo}"))))

for i, (algo, label) in enumerate(
        [("ppo", "PPO"), ("a2c", "A2C"), ("dqn", "DQN")], 15):
    SCENARIOS.append(dict(n=i, label=label, kind="online", algo=algo,
                          src=("fits", os.path.join(
                              ONLINE, "results", "runs", f"{algo}_eq1_s*"))))

assert len(SCENARIOS) == 17, len(SCENARIOS)
assert [s["n"] for s in SCENARIOS] == list(range(1, 18))


def _read(f):
    try:
        r = json.load(open(f))
    except Exception:
        return None
    if not isinstance(r, dict) or "energy_mj_total" not in r:
        return None
    return r


def _records(d, pattern="*.json"):
    out = []
    for f in sorted(glob.glob(os.path.join(d, pattern))):
        r = _read(f)
        if r is None:
            continue
        out.append(dict(
            seed=int(r.get("seed", -1)),
            energy_J=float(r["energy_mj_total"]) / 1000.0,
            throughput_mbps=float(r.get("throughput_mbps", float("nan"))),
            fairness=float(r.get("fairness", float("nan"))),
            ofdma_share=float(r.get("ofdma_on_share", float("nan"))),
            # Delay is carried because the first question anyone asks
            # of an energy result is whether it was bought with
            # latency. It is already in every json; leaving it out
            # would be a choice, not an omission.
            delay_ms_mean=float(r.get("delay_ms_mean", float("nan"))),
            delay_ms_p95=float(r.get("delay_ms_p95", float("nan"))),
            delay_viol=float(
                r.get("delay_budget_viol_frac", float("nan"))),
            # world identity, the fields that define which world a seed is
            world=(int(r.get("seed", -1)),
                   r.get("load_step_at_s"), r.get("load_step_mult"),
                   bool(r.get("stepped"))),
            path=f))
    return out


def fits(sc):
    """A list of fits; each fit is a list of per-world records.

    A baseline is one fit of 50 worlds. A learned arm is one fit per training
    seed, so the spread ACROSS fits is seed-to-seed and the spread WITHIN a fit
    is world-to-world. Keeping them separate is what lets the table report the
    right n and the figure draw the right error bar.
    """
    how, where = sc["src"]
    if how == "dir":
        return [_records(where)]
    out = []
    for d in sorted(glob.glob(where)):
        pat = "eval_h1_s*.json" if sc["kind"] == "online" else "*.json"
        recs = _records(d, pat)
        if recs:
            out.append(recs)
    return out
