#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # freeze_reward_constants.py
#
# **What it is:** computes the eight frozen constants of Equation (1) from
# the offline training split and writes them to a JSON file.
#
# ## Why this file exists
#
# Equation (1) needs normalisation statistics, and those must come from the
# offline training data so that both halves of the study optimise
# numerically the same objective. This script reads that data once, refits
# exactly what the offline pipeline fitted, and writes the result to
# `results/reward_constants.json`.
#
# After that the numbers never move. Recomputing them per run, or fitting
# them on the fly from online experience, would make every arm's reward
# subtly different and the comparison meaningless.
#
# The data it reads is treated as read-only; this script never writes back
# into the offline project.
#
# ## What it reads, and what it writes
#
# - **Reads** the offline training split, `data/matched_stat_e2.npz`.
# - **Writes** `data/reward_constants.json`, with a hash of the input beside
#   the constants so a later run can prove which data they came from.
# - **Comes before** everything. It is run **once**; after that the constants
#   are frozen and `online_reward.py` only loads them.
#
# Refitting these on new data would silently change the objective mid-study and
# make every earlier run incomparable, which is why this is a separate script
# you have to choose to run rather than something the environment does on
# startup.
#
# ## How to run it
#
# ```bash
# python3 freeze_reward_constants.py --out ../results/reward_constants.json
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
freeze_reward_constants.py -- extract the eight frozen numbers of Eq. (1).

Reads the offline TRAINING npz (read-only) and refits exactly what
`wifi6-twt-ofdma-matched/code/build_energy_v2.py` fit when it built the shipped
`rewards` array:

  * z-statistics of -tanh(E/8000), r_sum and r_fairness, on the TRAIN split only
  * the affine (k, b) mapping that result onto the shipped energy preset's
    scale, 0.25*r_sum + 0.15*r_fairness + 0.60*r_network

Writes `data/reward_constants.json`. Gate 1 then proves these eight numbers
reproduce the shipped array, after which the online env may use them.

The holdout split is deliberately NOT read: it contributed nothing to the reward
definition offline and must contribute nothing here either.

Nothing outside this folder is written.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from online_reward import E_SCALE, W_ENERGY, W_SUM, W_FAIR, total_energy  # noqa: E402

TWT = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_TRAIN = os.path.join(TWT, "release-20261115", "data", "datasets",
                             "matched_stat_e2.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=DEFAULT_TRAIN,
                    help="offline TRAIN npz (read-only)")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "data",
                                                  "reward_constants.json"))
    a = ap.parse_args()

    with open(a.train, "rb") as fh:
        md5 = hashlib.md5(fh.read()).hexdigest()
    d = np.load(a.train, allow_pickle=True)

    E = total_energy(d["states"])
    e = -np.tanh(E / E_SCALE)
    r_sum, r_fair = np.asarray(d["r_sum_orig"]), np.asarray(d["r_fairness_orig"])
    r_net = np.asarray(d["r_network_orig"])

    z = {"e": [float(e.mean()), float(e.std())],
         "s": [float(r_sum.mean()), float(r_sum.std())],
         "f": [float(r_fair.mean()), float(r_fair.std())]}

    core = (W_ENERGY * (e - z["e"][0]) / z["e"][1]
            + W_SUM * (r_sum - z["s"][0]) / z["s"][1]
            + W_FAIR * (r_fair - z["f"][0]) / z["f"][1])
    shipped = 0.25 * r_sum + 0.15 * r_fair + 0.60 * r_net
    k = float(shipped.std() / core.std())
    b = float(shipped.mean() - k * core.mean())

    out = {
        "_source": a.train,
        "_source_md5": md5,
        "_n_transitions": int(len(E)),
        "_note": ("Eq. (1) frozen on the offline TRAIN split. r = k*(0.30*z_e"
                  "(-tanh(E/8000)) + 0.55*z_s(r_sum) + 0.15*z_f(r_fair)) + b. "
                  "Refit by freeze_reward_constants.py; proven by "
                  "verify/gate1_reward_identity.py. Do not hand-edit."),
        "e_scale": E_SCALE,
        "weights": {"energy": W_ENERGY, "sum": W_SUM, "fair": W_FAIR},
        "z": z,
        "affine": {"k": k, "b": b},
        "_observed": {"energy_mj_min": float(E.min()), "energy_mj_max": float(E.max()),
                      "reward_mean": float((k * core + b).mean()),
                      "reward_sd": float((k * core + b).std())},
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")

    print(f"train      {a.train}")
    print(f"           md5 {md5}  n={len(E):,}")
    print(f"z_e        mean={z['e'][0]:+.9f}  sd={z['e'][1]:.9f}")
    print(f"z_s        mean={z['s'][0]:+.9f}  sd={z['s'][1]:.9f}")
    print(f"z_f        mean={z['f'][0]:+.9f}  sd={z['f'][1]:.9f}")
    print(f"affine     k={k:.9f}  b={b:+.9f}")
    print(f"energy     {E.min():.1f} .. {E.max():.1f} mJ")
    print(f"-> {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
