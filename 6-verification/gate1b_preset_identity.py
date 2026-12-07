#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # gate1b_preset_identity.py
#
# **What it is:** the same proof as Gate 1, for the other three reward
# variants.
#
# ## Why this file exists
#
# Each of the three inherited presets has its own stored reward array,
# produced when the offline preset arms were trained. This replays the
# online preset object against each of them.
#
# Same logic, same consequence: if a preset does not reproduce, that whole
# column of the results table is not comparable and should not be reported.
#
# ## What it reads, and what it writes
#
# - **Reads** the same dataset splits, and imports `reward_presets.py`.
# - **Writes** nothing; prints PASS or FAIL per preset.
# - **Why it is separate from gate 1:** gate 1 checks the reward the report
#   uses. This one checks the three legacy presets the report compares against,
#   so a claim about Eq. (1) beating them rests on all four being computed the
#   same way.
#
# ## How to run it
#
# ```bash
# python3 gate1b_preset_identity.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
GATE 1b -- preset reward identity. Same role as Gate 1, for the other three
online rewards.

Proves `reward_presets.PresetReward`, the object the env calls once per step,
reproduces the `rewards` array stored in each `preset_<name>.npz` -- the arrays
the offline preset arms were trained and checkpoint-selected on. Checked on the
train split and on the holdout, for all three presets.

Cheap (no simulation) and blocking: if a preset's online reward is not the
published function, that preset's offline/online comparison is meaningless.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# Where the modules live depends on the layout; gate_paths.py decides, once,
# for all four gates. See that file.
sys.path.insert(0, HERE)
import gate_paths  # noqa: E402
gate_paths.add_code_paths()
from reward_presets import PRESETS, PresetReward          # noqa: E402

# See gate_paths.require_offline_datasets: found by walking up, overridable
# with OFFLINE_DATASETS, and a clean exit 3 when absent rather than a wall of
# "missing file" lines.
DATA = gate_paths.require_offline_datasets("gate1b_preset_identity.py")
TOL = 1e-5            # float32 component storage, as in Gate 1
rc = 0


def chk(label, got, want, tol=TOL):
    global rc
    ok = abs(got - want) <= tol
    rc |= 0 if ok else 1
    print(f"{'PASS' if ok else '**FAIL**':9s} {label:50s} {got:>14.9f}  exp {want:g}")


def main():
    for name in sorted(PRESETS):
        rw = PresetReward(name)
        print(f"--- {name}  {rw}")
        for split, suffix in (("train", ""), ("holdout", "_holdout")):
            path = os.path.join(DATA, f"preset_{name}{suffix}.npz")
            if not os.path.exists(path):
                print(f"**FAIL**  missing {path}")
                globals().__setitem__("rc", 1)
                continue
            d = np.load(path, allow_pickle=True)
            got = rw(None, d["r_sum_orig"].astype(np.float64),
                     d["r_fairness_orig"].astype(np.float64),
                     d["r_network_orig"].astype(np.float64))
            want = np.asarray(d["rewards"], dtype=np.float64)
            chk(f"{name}/{split}: max |online - shipped|",
                float(np.max(np.abs(got - want))), 0.0)
            chk(f"{name}/{split}: mean", float(got.mean()), float(want.mean()))
            chk(f"{name}/{split}: sd", float(got.std()), float(want.std()))
        print()

    # The weights must be the published ones, not plausible ones.
    print("--- published weights")
    for name, w in sorted(PRESETS.items()):
        exp = {"balanced": (0.40, 0.25, 0.35), "energy": (0.25, 0.15, 0.60),
               "throughput": (0.55, 0.20, 0.25)}[name]
        same = tuple(w) == exp
        globals().__setitem__("rc", rc | (0 if same else 1))
        print(f"{'PASS' if same else '**FAIL**':9s} {name:12s} {w} expected {exp}")

    print()
    print("GATE 1b PASSED" if rc == 0 else "GATE 1b FAILED")
    return rc


if __name__ == "__main__":
    sys.exit(main())
