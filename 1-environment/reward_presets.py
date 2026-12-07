#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # reward_presets.py
#
# **What it is:** the three simpler reward functions inherited from the
# earlier project, behind one dispatcher shared with Equation (1).
#
# ## Why this file exists
#
# Besides Equation (1) the study scores three older reward recipes --
# throughput-leaning, energy-leaning and balanced. They are plain weighted
# sums with no normalisation, and all their terms are measured over the
# same decision window, so they avoid the timing subtlety Equation (1)
# carries.
#
# Putting all four behind one function with one signature keeps the
# environment ignorant of which reward it is serving. That is what makes
# the reward a clean experimental variable: the report's analysis of
# algorithm choice against reward choice is only meaningful if swapping the
# reward changes nothing else.
#
# One of these presets is worth understanding because it explains an
# ablation in the report: its energy term saturates almost completely, so
# it barely rewards sleeping at all. Measured against Equation (1) its
# correlation with energy is near zero.
#
# ## What it reads, and what it writes
#
# - **Reads** nothing directly; it builds on `online_reward.py`.
# - **Writes** nothing.
# - **Used by** `twt_online_env.py`, which picks a preset by name, and by
#   `6-verification/gate1b_preset_identity.py`.
#
# The presets are the three legacy reward shapes the report compares Eq. (1)
# against. Keeping them here, built from the same code path, is what makes
# "Eq. (1) beats all three" a statement about rewards rather than about four
# different implementations.
#
# ## How to run it
#
# ```bash
# python3 -c "from reward_presets import REWARD_KINDS; print(REWARD_KINDS)"
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
reward_presets.py -- the three inherited presets, plus one dispatcher for all
four online rewards.

THE PRESETS ARE EASIER THAN Eq. (1), AND DIFFERENTLY ALIGNED.
`build_presets.py` shows the published definition is a plain weighted sum

    r = w_sum * r_sum  +  w_fair * r_fairness  +  w_net * r_network

with no z-statistics and no affine map. All three components come from a single
`reward_per_sta_with_fairness` call on a single observation, so a preset reward
is **uniformly aligned**: every term measures the same decision window. The
mixed alignment that Eq. (1) suffers from (energy on `states[i]`,
throughput/fairness on `next_states[i]`) simply does not arise here.

That difference is why both live behind one dispatcher with one signature: the
env must not have to know which alignment a reward wants.

WHY r_network CARRIES NO ENERGY SIGNAL, which is the whole point of the
ablation: `r_network`'s energy term is `-0.20 * tanh(total_energy / 400)` with
total_energy summed over 16 stations, so the argument spans 3.4-33.6 and the
tanh is pinned in [0.997573, 1.000000] with sd 4.6e-05. What remains alive in
r_network -- throughput +0.08, drops -0.20, quality +0.11, coordination +0.12 --
rewards serving harder, not sleeping. Measured corr(reward, energy): -0.007 for
the "energy" preset against -0.338 for Eq. (1).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from online_reward import OnlineReward                       # noqa: E402

# (w_sum, w_fairness, w_network) -- verbatim from build_presets.py:35-39
PRESETS = {
    "balanced":   (0.40, 0.25, 0.35),
    "energy":     (0.25, 0.15, 0.60),
    "throughput": (0.55, 0.20, 0.25),
}

REWARD_KINDS = ("eq1",) + tuple(sorted(PRESETS))


class PresetReward:
    """An inherited preset. Uniformly aligned; ignores `prev_energy`."""

    uses_prev_energy = False

    def __init__(self, name):
        if name not in PRESETS:
            raise ValueError(f"unknown preset {name!r}; have {sorted(PRESETS)}")
        self.name = name
        self.w_sum, self.w_fair, self.w_net = PRESETS[name]

    def __call__(self, prev_energy, r_sum, r_fair, r_net):
        return (self.w_sum * r_sum
                + self.w_fair * r_fair
                + self.w_net * r_net)

    def __repr__(self):
        return (f"PresetReward({self.name!r}, w=({self.w_sum}, "
                f"{self.w_fair}, {self.w_net}))")


class Eq1Reward:
    """Eq. (1). Mixed alignment: energy from the state the action was chosen in."""

    uses_prev_energy = True

    def __init__(self, constants=None):
        self.name = "eq1"
        self._r = OnlineReward(**({"path": constants} if constants else {}))

    def __call__(self, prev_energy, r_sum, r_fair, r_net):
        return float(self._r.from_components(prev_energy, r_sum, r_fair))

    def __repr__(self):
        return f"Eq1Reward({self._r!r})"


def make_reward(kind, constants=None):
    """The one entry point the env uses. `kind` in REWARD_KINDS."""
    if kind == "eq1":
        return Eq1Reward(constants)
    return PresetReward(kind)
