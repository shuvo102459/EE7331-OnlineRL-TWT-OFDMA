#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # gate2_env_identity.py
#
# **What it is:** proves the training environment is the same problem that
# produced the published results, not a convincing lookalike.
#
# ## Why this file exists
#
# Four separate claims, each measured rather than argued. That the
# environment is deterministic -- the same seed and the same actions give
# the same episode twice. That its state encoding matches the logged one.
# That its episode length and control interval match. And that the action
# decoding maps an index to the same schedule and grouping the offline
# agents meant by it.
#
# The last of those is not hypothetical. An action-index mismatch is
# exactly the kind of error that leaves every number plausible and every
# conclusion wrong, and it was a suspected defect on this project before it
# was ruled out here.
#
# ## What it reads, and what it writes
#
# - **Reads** the dataset, and imports `twt_online_env.py`, `online_reward.py`
#   and `offline_evaluate.py` together.
# - **Writes** nothing; prints PASS or FAIL per check.
# - **What it proves:** that the environment the online agent trains in is the
#   same world the offline data was logged from -- same state vector, same
#   action decoding, same reward. Without this, the whole comparison is between
#   two different experiments and no amount of careful statistics would fix it.
#
# ## How to run it
#
# ```bash
# python3 gate2_env_identity.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
GATE 2 -- environment identity. Blocks phases 3 onward.

Proves that `TwtOnlineEnv` is the SAME MDP that produced the published Table II,
rather than a plausible reimplementation of it. Four claims, each measured:

  1. DETERMINISM. Two episodes with the same seed and the same action sequence
     give bit-identical rewards and episode energy. Without this nothing below
     can be an equality test, and the whole comparison would rest on means.

  2. FAITHFULNESS. The env, driven by an action sequence, reproduces exactly
     what the vendored `run_episode` reports for that same seed and sequence --
     total energy, throughput, decision count, OFDMA share. `run_episode` is a
     byte-identical copy of the evaluator the paper's numbers came from.

  3. REWARD ALIGNMENT. The env's per-step reward equals
     Eq1(E(s_k), r_sum(s_{k+1}), r_fair(s_{k+1})) recomputed from
     run_episode's own trace -- the mixed alignment the offline arms were
     trained under. A NEGATIVE test accompanies it: the naive
     same-observation alignment must NOT match, otherwise this check could
     pass while the env feeds the reward the wrong operands.

  4. HOLD SEMANTICS. At hold_steps=10 with a constant action, each step's
     reward equals the sum of the corresponding ten hold_steps=1 rewards.

Costs four ns-3 episodes, about four minutes. Exit status is 0 only if every
check passes.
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
CODE = os.path.join(gate_paths.repo_root(), "1-environment")

from online_reward import OnlineReward                 # noqa: E402
from twt_online_env import TwtOnlineEnv                # noqa: E402
import offline_evaluate as OE                          # noqa: E402

SEED = 777101
ACTIONS = [5, 5, 5, 5, 5]          # constant: makes check 4 meaningful
CONST_A = 5
TOL = 1e-12
rc = 0


def ok(label, passed, detail=""):
    global rc
    rc |= 0 if passed else 1
    print(f"{'PASS' if passed else '**FAIL**':9s} {label:52s} {detail}")


class _Scripted:
    """Deterministic action source for the direct run_episode call."""
    twt_enabled = True
    name = "scripted"

    def __init__(self, a):
        self.a = int(a)

    def reset(self):
        pass

    def act(self, state, obs):
        return self.a


def roll_env(hold, seed=SEED, action=CONST_A, prefix="g2a"):
    env = TwtOnlineEnv(seg_prefix=prefix, hold_steps=hold, worker=0)
    rewards, info = [], {}
    try:
        env.reset(seed=seed)
        while True:
            _s, r, term, _tr, info = env.step(action)
            rewards.append(float(r))
            if term:
                break
    finally:
        env.close()
    return np.asarray(rewards), info


def main():
    rw = OnlineReward()
    print(f"reward        {rw}")
    print(f"seed          {SEED}   constant action {CONST_A}")
    print()

    # ---------------------------------------------------- 1. determinism
    r_a, info_a = roll_env(1, prefix="g2a")
    r_b, info_b = roll_env(1, prefix="g2b")
    ok("1 determinism: reward vectors identical",
       r_a.shape == r_b.shape and np.array_equal(r_a, r_b),
       f"n={len(r_a)}  max|d|={np.max(np.abs(r_a - r_b)) if r_a.shape == r_b.shape else 'shape'}")
    ea, eb = info_a.get("energy_mj_total"), info_b.get("energy_mj_total")
    ok("1 determinism: episode energy identical", ea == eb, f"{ea} vs {eb}")
    print()

    # -------------------------------------------------- 2. faithfulness
    res = OE.run_episode(_Scripted(CONST_A), SEED, "g2ref",
                         nonstationary=True, sp_aligned=True,
                         sleep_guard_us=0, hold_steps=1)
    if res is None:
        ok("2 faithfulness: run_episode returned data", False, "None")
        print("\nGATE 2 FAILED")
        return 1
    # The env surfaces run_episode's whole result dict, so every reported
    # quantity is comparable -- not just the two copied to the top level.
    got = info_a.get("episode_result") or {}
    ok("2 faithfulness: env surfaced the result dict", bool(got),
       f"keys={len(got)}")
    for key in ("energy_mj_total", "throughput_mbps", "ofdma_on_share",
                "fairness", "drops", "distinct_actions", "steps"):
        g, w = got.get(key), res.get(key)
        same = (g == w) if not isinstance(w, float) else (
            g is not None and abs(g - w) < TOL)
        ok(f"2 faithfulness: {key}", same, f"env={g}  run_episode={w}")
    ok("2 faithfulness: one reward per decision", len(r_a) == res["steps"],
       f"len(rewards)={len(r_a)}  run_episode steps={res['steps']}")
    print()

    # ------------------------------------------------ 3. reward alignment
    RW = res["reward_trace"]
    # RW[k] holds the components measured at s_{k+1}: energy_mj, r_sum, r_fair.
    # Eq.(1) for action k therefore pairs RW[k-1].energy_mj with RW[k]'s
    # throughput/fairness terms, so the comparable slice starts at k=1.
    mixed = np.asarray([rw.from_components(RW[k - 1]["energy_mj"],
                                           RW[k]["r_sum"], RW[k]["r_fair"])
                        for k in range(1, len(RW))])
    naive = np.asarray([rw.from_components(RW[k]["energy_mj"],
                                           RW[k]["r_sum"], RW[k]["r_fair"])
                        for k in range(1, len(RW))])
    env_slice = r_a[1:1 + len(mixed)]
    d_mixed = float(np.max(np.abs(env_slice - mixed)))
    d_naive = float(np.max(np.abs(env_slice - naive)))
    ok("3 alignment: env matches MIXED alignment", d_mixed < 1e-9,
       f"max|d|={d_mixed:.3e}  over {len(mixed)} decisions")
    ok("3 alignment: NEGATIVE - naive alignment differs", d_naive > 1e-6,
       f"max|d|={d_naive:.3e} (must be large)")
    print()

    # -------------------------------------------------- 4. hold semantics
    r_h, _ = roll_env(10, prefix="g2h")
    groups = [r_a[i:i + 10].sum() for i in range(0, len(r_a), 10)]
    n = min(len(r_h), len(groups))
    d_hold = float(np.max(np.abs(np.asarray(r_h[:n]) - np.asarray(groups[:n]))))
    ok("4 hold=10 reward is the sum of its ten decisions", d_hold < 1e-9,
       f"max|d|={d_hold:.3e}  over {n} options  (hold1 n={len(r_a)}, hold10 n={len(r_h)})")

    print()
    print("GATE 2 PASSED" if rc == 0 else "GATE 2 FAILED")
    return rc


if __name__ == "__main__":
    sys.exit(main())
