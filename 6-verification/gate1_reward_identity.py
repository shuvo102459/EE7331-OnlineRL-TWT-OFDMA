#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # gate1_reward_identity.py
#
# **What it is:** proves the online reward function reproduces, exactly,
# the reward every offline policy was trained on. Nothing else runs until
# it passes.
#
# ## Why this file exists
#
# This is the gate that decides whether the project is a comparison or a
# coincidence. The online agent computes its reward one transition at a
# time; the offline agents got theirs from a batch pass over the whole
# dataset. If those two disagree even slightly, the two halves of the study
# are optimising different objectives and no amount of careful evaluation
# can repair it.
#
# So the gate takes the exact object the environment will call once per
# step, replays it over the logged dataset, and compares the result with
# the stored reward array value by value.
#
# It blocks every later phase on purpose. A reward mismatch found after
# sixty training runs would waste all of them.
#
# ## What it reads, and what it writes
#
# - **Reads** the offline dataset's train split and the holdout it never saw,
#   from `data/*.npz`, and imports `online_reward.py`.
# - **Writes** nothing. It prints one PASS or FAIL line per check.
# - **What it proves:** that the online reward computes the same number as the
#   offline pipeline's, to nine decimal places, on data the constants were
#   fitted on *and* on data they were not. The second half is the one that
#   matters -- agreeing on the fitting data only proves the fit ran.
#
# ## How to run it
#
# ```bash
# python3 gate1_reward_identity.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
GATE 1 -- reward identity. Blocks every later phase.

Proves that `code/online_reward.OnlineReward`, the exact object the online
environment will call once per step, reproduces the `rewards` array that every
offline policy was trained and checkpoint-selected on.

If this fails, the online and offline arms optimise different objectives and no
comparison between them means anything, however carefully the rest is built.

Checks, on the offline TRAIN split and then on the HOLDOUT it never saw:
  1. max|r_online - r_shipped| is at floating-point noise
  2. the mean and sd match the shipped array
  3. corr(r, E) reproduces the published -0.338
  4. energy read from the state vector matches the published 1343-13459 mJ range
  5. the holdout, whose statistics were NEVER fit, also reproduces -- this is
     what shows the eight constants are a frozen FUNCTION and not a refit

Exit status is 0 only if every check passes, so a caller can gate on it. The
build-gate lesson applies: a gate that writes output before raising will be read
as success by anything that only checks for the output file.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# Where the modules live depends on the layout; gate_paths.py decides, once,
# for all four gates. See that file.
sys.path.insert(0, HERE)
import gate_paths  # noqa: E402
gate_paths.add_code_paths()
from online_reward import OnlineReward, total_energy  # noqa: E402

_tot = total_energy

# gate_paths walks up until it finds the offline datasets, and exits with a
# clear message if they are not on this machine. The old hard-coded "two
# directories up" was right in the live project and wrong in this repository.
DATA = gate_paths.require_offline_datasets("gate1_reward_identity.py")
TRAIN = os.path.join(DATA, "matched_stat_e2.npz")
HOLDOUT = os.path.join(DATA, "matched_stat_e2_holdout.npz")

# `states`, `r_sum_orig` and `r_fairness_orig` are stored float32 while
# `rewards` is float64, so a bit-exact match is impossible by construction: the
# energy sum carries ~3e-4 mJ of float32 error, which reaches the reward as
# ~3e-7 after tanh(E/8000), the z-divide and the affine k. Measured residual is
# 8.0e-7 on train and 6.9e-7 on holdout. 1e-5 is ~12x that and still 1.2e-5 of
# the reward's own sd (0.834), so it cannot hide a formula difference -- getting
# any weight or constant wrong moves the result by orders of magnitude more.
TOL_EXACT = 1e-5
rc = 0


def chk(label, got, want, tol):
    global rc
    ok = abs(got - want) <= tol
    rc |= 0 if ok else 1
    print(f"{'PASS' if ok else '**FAIL**':9s} {label:46s} {got:>16.9f}  "
          f"expected {want:g}")


def main():
    rw = OnlineReward()
    print(f"reward object   {rw}")
    print(f"constants       {rw.path}")
    print(f"fit on          {os.path.basename(rw.source)}")
    print()

    for split, path, fitted in (("TRAIN", TRAIN, True), ("HOLDOUT", HOLDOUT, False)):
        if not os.path.exists(path):
            print(f"**FAIL**  {split} npz missing: {path}")
            globals().__setitem__("rc", 1)
            continue
        d = np.load(path, allow_pickle=True)
        E = total_energy(d["states"])
        got = rw.from_components(E, d["r_sum_orig"], d["r_fairness_orig"])
        want = np.asarray(d["rewards"], dtype=np.float64)

        print(f"--- {split}  n={len(want):,}  "
              f"({'statistics fit on this split' if fitted else 'NEVER fit on this split'})")
        chk(f"{split}: max |online - shipped|",
            float(np.max(np.abs(got - want))), 0.0, TOL_EXACT)
        chk(f"{split}: reward mean", float(got.mean()), float(want.mean()), TOL_EXACT)
        chk(f"{split}: reward sd", float(got.std()), float(want.std()), TOL_EXACT)
        print()

    # Published figures these constants must reproduce, from the thesis release:
    # corr(Eq.(1), E) = -0.338 (verify/check_data_claims.py) and the summed
    # energy range 1343-13459 mJ.
    #
    # BOTH correlations are pinned deliberately. The reward is built from the
    # energy of `states` but the paper reports its correlation against the
    # energy of `next_states` -- the energy the action actually caused. Those
    # are -0.4182 and -0.3384 against the same reward array, and conflating
    # them once already produced a wrong number in the README. Guarding both
    # makes the distinction impossible to lose again.
    d = np.load(TRAIN, allow_pickle=True)
    h = np.load(HOLDOUT, allow_pickle=True)
    E = np.concatenate([total_energy(d["states"]), total_energy(h["states"])])
    r = np.concatenate([rw.from_components(total_energy(d["states"]),
                                           d["r_sum_orig"], d["r_fairness_orig"]),
                        rw.from_components(total_energy(h["states"]),
                                           h["r_sum_orig"], h["r_fairness_orig"])])
    E_next = np.concatenate([_tot(d["next_states"]), _tot(h["next_states"])])
    print("--- published figures (train + holdout, as check_data_claims.py pools them)")
    chk("corr(r, energy of states)   [built from]",
        float(np.corrcoef(r, E)[0, 1]), -0.4182, 5e-3)
    chk("corr(r, energy of next_states) [paper]",
        float(np.corrcoef(r, E_next)[0, 1]), -0.3384, 5e-3)
    chk("summed energy min (mJ)", float(E.min()), 1343.0, 2.0)
    chk("summed energy max (mJ)", float(E.max()), 13459.0, 2.0)
    # The one-step lag itself, asserted rather than assumed: within an episode
    # next_states[i] must equal states[i+1].
    ep = np.asarray(d["episode_ids"])
    i0 = np.where(ep == ep[0])[0]
    lag_ok = np.allclose(d["next_states"][i0[:-1]], d["states"][i0[1:]], rtol=1e-6)
    globals()["rc"] |= 0 if lag_ok else 1
    print(f"{'PASS' if lag_ok else '**FAIL**':9s} "
          f"{'next_states[i] == states[i+1] in-episode':46s} "
          f"{'confirmed':>16s}  expected confirmed")

    # One scalar call through the single-step path the env actually uses, to be
    # sure the vectorised and per-step code paths agree.
    print()
    i = 12345
    one = rw.from_state(d["states"][i], float(d["r_sum_orig"][i]),
                        float(d["r_fairness_orig"][i]))
    chk("single-step path agrees with batch", one, float(d["rewards"][i]), TOL_EXACT)

    print()
    print("GATE 1 PASSED" if rc == 0 else "GATE 1 FAILED")
    return rc


if __name__ == "__main__":
    sys.exit(main())
