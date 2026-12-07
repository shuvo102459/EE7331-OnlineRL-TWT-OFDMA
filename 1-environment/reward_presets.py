#!/usr/bin/env python3
# # reward_presets.py
#
# ## Purpose
# Select which reward an online experiment optimizes.
#
# ## Connections
# Combines `online_reward.py` with the raw reward components supplied by
# `twt_online_env.py`. `gate1b_preset_identity.py` checks the preset
# paths.
#
# ## Expected result
# A callable for Eq. (1) or one of the balanced, energy, and throughput
# presets.
#
# ## Invocation notes
# ```bash
# python3 -c "from reward_presets import REWARD_KINDS; print(REWARD_KINDS)"
# ```
#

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
