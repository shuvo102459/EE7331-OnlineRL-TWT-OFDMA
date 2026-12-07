#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # online_reward.py
#
# **What it is:** Equation (1) of the report, rewritten so it can be
# computed from a single transition instead of a whole dataset.
#
# ## Why this file exists
#
# The offline agents got their reward from a batch pass over 101,052 logged
# transitions: the script fitted normalisation statistics on the training
# split, then rescaled everything onto a fixed range. An online agent never
# sees a dataset -- it gets one transition at a time -- so the same reward
# has to be expressible as a formula plus a handful of constants frozen in
# advance.
#
# There are eight such constants, not six. Three pairs normalise the
# energy, throughput and fairness terms, and a final pair rescales the
# result. Leaving the last pair out would put the online reward on a
# different scale from the one every offline policy was trained under, and
# the comparison would quietly stop being fair.
#
# One detail is deliberately preserved rather than fixed: the energy term
# is measured one decision earlier than the throughput and fairness terms.
# That is how the offline reward was built, and matching it matters more
# than tidying it.
#
# ## What it reads, and what it writes
#
# - **Reads** `data/reward_constants.json` -- the eight numbers that were
#   frozen on the offline training split and must never be refitted.
# - **Writes** nothing. It is the reward function itself.
# - **Used by** `twt_online_env.py` (every step of every training run),
#   `reward_presets.py`, `freeze_reward_constants.py` and the identity gates.
#
# This is Eq. (1) of the report. If this file and the offline pipeline ever
# disagreed by so much as a rounding step, the whole online-versus-offline
# comparison would be between two different objectives -- which is exactly what
# `6-verification/gate1_reward_identity.py` exists to rule out.
#
# ## How to run it
#
# ```bash
# python3 -c "import online_reward; print(online_reward.__doc__)"
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
online_reward.py -- Eq. (1) as a FUNCTION OF ONE TRANSITION, for online RL.

WHY THIS FILE EXISTS. The offline arm built its reward in a batch pass over the
whole dataset (`wifi6-twt-ofdma-matched/code/build_energy_v2.py`): it fit
z-statistics on the training split, then affinely mapped the result onto the
shipped preset's scale using that split's mean and sd. An online agent gets one
transition at a time and has no split, so the reward must be reducible to a
closed-form function of a single transition plus FROZEN constants.

    r = k * [ 0.30*z_e(-tanh(E/8000)) + 0.55*z_s(r_sum) + 0.15*z_f(r_fair) ] + b

There are EIGHT frozen numbers, not six. Missing the affine (k, b) would leave
the online reward on a different scale from the one every offline policy was
trained and checkpoint-selected under, and DQN's +/-50 Bellman target clip is
calibrated for that scale. The three z-pairs alone are not enough.

E IS READ FROM THE STATE VECTOR, not from the observation dicts:
build_energy_v2.py takes E = sum_i state[2 + i*8 + 7], because
scenario4_collect.py writes 8 fields per station and the last is d_energy[i].
Reading energy anywhere else is how the two arms would silently diverge.

THE ENERGY TERM IS LAGGED BY ONE DECISION, AND THAT IS DELIBERATELY PRESERVED.
Measured 2026-11-17: `next_states[i]` equals `states[i+1]` within an episode,
and the `energy_mj` column of the preset npz equals the energy of
`next_states`, not of `states`. Since build_energy_v2.py reads `states`, the
reward at transition i is computed from the energy of the window BEFORE action
i -- i.e. the energy caused by action i-1. Hence two different, both-correct
correlations against the same reward:

    corr(r, energy of states)      = -0.4182   <- what Eq. (1) is built from
    corr(r, energy of next_states) = -0.3384   <- energy the action caused;
                                                  the figure the paper reports

This is a state-based reward r_i = f(s_i), which is legitimate: a_i's effect
still reaches the objective through gamma*V(s_{i+1}), attenuated once by
gamma = 0.95. It is not a defect to repair here. It IS, however, load-bearing
for parity: the five offline policies were trained and checkpoint-selected
under the lagged objective, so an online agent given the better-aligned
next-state energy would be optimising a strictly easier problem and any win
would be confounded. `energy_source="state"` (the default) reproduces the
offline objective exactly; `"next_state"` exists only for the lag-cost ablation.

It also gives a second, independent reason the ten-decision hold matters: with
an action held for ten decisions, nine of the ten rewards in a block reflect
the same action that is being taken, so a one-step lag is nearly harmless --
and would be far more damaging at hold = 1.

THIS FILE DEFINES NOTHING ITSELF. Every constant is read from
`data/reward_constants.json`, which `freeze_reward_constants.py` extracts from
the offline training npz and which `verify/gate1_reward_identity.py` proves
reproduces the shipped `rewards` array. Do not hand-edit that json.

Precedent for the danger: an earlier offline rebuild used the legacy
self-amplifying drop denominator and inflated the reward scale 3.7x, which only
surfaced at the return gate.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_constants():
    """Locate reward_constants.json.

    It was `data/reward_constants.json` in the live project and is
    `results/reward_constants.json` in this repository, where the generated
    artefacts are grouped together. Both are checked, plus whatever
    REWARD_CONSTANTS points at, so the module works in either tree. The
    returned path may not exist: callers that need the file say so themselves,
    with a better message than an open() traceback.
    """
    env = os.environ.get("REWARD_CONSTANTS")
    if env:
        return env
    cands = (os.path.join(HERE, "..", "data", "reward_constants.json"),
             os.path.join(HERE, "..", "results", "reward_constants.json"))
    for c in cands:
        if os.path.exists(c):
            return c
    return cands[0]


DEFAULT_CONSTANTS = _find_constants()

# Layout of the 130-d state, identical to build_energy_v2.py:60-62.
N_STA = 16
IDX = 2 + np.arange(N_STA) * 8      # per-station block starts
OFF_ENERGY = 7                      # d_energy is the 8th field of each block

# Eq. (1) structural constants (build_energy_v2.py:56-57). These are part of the
# objective's definition, not fitted, so they live here rather than in the json.
E_SCALE = 8000.0
W_ENERGY, W_SUM, W_FAIR = 0.30, 0.55, 0.15


def total_energy(states):
    """Per-decision energy summed over stations, in mJ. Accepts (n,130) or (130,)."""
    s = np.atleast_2d(np.asarray(states, dtype=np.float64))
    return s[:, IDX + OFF_ENERGY].sum(axis=1)


class OnlineReward:
    """Eq. (1) with the offline training split's statistics frozen.

    Stateless and vectorised: the same object serves a single online step and a
    whole-dataset replay, which is what lets Gate 1 test the exact code path the
    online env will use rather than a parallel reimplementation.
    """

    def __init__(self, path=DEFAULT_CONSTANTS, energy_source="state"):
        if energy_source not in ("state", "next_state"):
            raise ValueError("energy_source must be 'state' or 'next_state'")
        # "state" reproduces the offline objective, lag included. "next_state"
        # is the lag-cost ablation ONLY; never the headline arm.
        self.energy_source = energy_source
        with open(path) as fh:
            c = json.load(fh)
        self.path = os.path.abspath(path)
        self.source = c.get("_source", "unknown")
        z = c["z"]
        self.e_mean, self.e_sd = z["e"]
        self.s_mean, self.s_sd = z["s"]
        self.f_mean, self.f_sd = z["f"]
        self.k = c["affine"]["k"]
        self.b = c["affine"]["b"]
        for name, sd in (("e", self.e_sd), ("s", self.s_sd), ("f", self.f_sd)):
            if not sd > 0:
                raise ValueError(f"z-statistic '{name}' has non-positive sd {sd}")

    # ---------------------------------------------------------------- core
    def from_components(self, energy_mj, r_sum, r_fair):
        """The reward from already-extracted components. Scalars or arrays."""
        e = -np.tanh(np.asarray(energy_mj, dtype=np.float64) / E_SCALE)
        core = (W_ENERGY * (e - self.e_mean) / self.e_sd
                + W_SUM * (np.asarray(r_sum, dtype=np.float64) - self.s_mean) / self.s_sd
                + W_FAIR * (np.asarray(r_fair, dtype=np.float64) - self.f_mean) / self.f_sd)
        return self.k * core + self.b

    def from_state(self, state, r_sum, r_fair, next_state=None):
        """The reward for one online step.

        Energy comes from `state` under the default `energy_source="state"`,
        which is the offline objective. Under the `"next_state"` ablation the
        caller must supply `next_state`, so a missing argument raises instead
        of silently falling back to the lagged value.
        """
        if self.energy_source == "next_state":
            if next_state is None:
                raise ValueError("energy_source='next_state' requires next_state")
            src = next_state
        else:
            src = state
        return float(self.from_components(total_energy(src)[0], r_sum, r_fair))

    def __repr__(self):
        return (f"OnlineReward(k={self.k:.6f}, b={self.b:.6f}, "
                f"energy_source={self.energy_source!r}, "
                f"source={os.path.basename(self.source)})")
