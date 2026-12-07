#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # sb3_policy_adapter.py
#
# **What it is:** a thin wrapper that makes a trained Stable-Baselines3
# model look like the policy object the published evaluator expects.
#
# ## Why this file exists
#
# This small file is what makes the whole comparison trustworthy. The five
# offline methods were scored by one evaluation routine. If the online
# models were instead scored with Stable-Baselines3's own helper, the two
# halves of the results table would come from two different loops, and any
# difference between them could be the loop rather than the learning.
#
# So an SB3 model is dressed up to look exactly like the offline
# evaluator's policy class, and the online rows go through the very same
# scorer.
#
# Two things are deliberately left out. There is no input normalisation,
# because the offline agents consumed raw 130-number states and adding it
# would change what the network sees. And there is no action masking,
# because the action space must stay the same flat set of 760 choices the
# offline agents ranged over.
#
# ## What it reads, and what it writes
#
# - **Reads** a Stable-Baselines3 `model.zip` when asked to load one.
# - **Writes** nothing.
# - **Used by** `3-evaluation/eval_online.py`.
#
# It exists so a trained online policy can be scored by the *offline* study's
# evaluator without that evaluator knowing anything about SB3. Same scorer for
# both arms is the whole basis of the comparison, so the adapter goes on the
# policy, never on the scorer.
#
# ## How to run it
#
# ```bash
# # imported by eval_online.py; not run on its own
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
sb3_policy_adapter.py -- makes a trained SB3 model evaluable by the PUBLISHED path.

WHY THIS FILE IS THE HINGE OF THE WHOLE COMPARISON. The five offline arms were
scored by `evaluate.py --policy learned:<ckpt>`, which builds a policy object
with `.reset()` / `.act(state, obs) -> int` and hands it to `run_episode`. If the
online arms were instead scored by SB3's own `evaluate_policy`, the two halves of
the table would come from two different evaluation loops and the comparison would
quietly stop being apple-to-apple -- same simulator, but different metric
assembly, different episode accounting, possibly different settings.

So an SB3 model is wrapped to look exactly like `evaluate.py`'s `Learned` class,
and the online arms go through `run_episode` -- the byte-identical vendored copy
of the evaluator that produced Table II.

TWO THINGS DELIBERATELY NOT DONE HERE:

* **No observation normalisation.** The offline arms consumed raw 130-d states,
  so these do too. The reference repo wraps its env in `VecNormalize`
  (norm_obs=True, norm_reward=True); adopting that would change both the input
  distribution and the objective. If a `VecNormalize` arm is ever trained, its
  statistics must be loaded here too or the policy is evaluated on inputs it
  never saw -- hence `vecnormalize_path`, which errors rather than guessing.

* **No action masking or clipping.** The action space is exactly Discrete(760),
  the same flat index space the offline arms' `argmax_a Q` ranged over.

THE CADENCE CAVEAT, stated here because this is where it bites. The online arms
are trained with action repeat (hold_steps=10) because at hold=1 the schedule
explains almost none of the per-decision energy variance (eta^2 = 0.0002 against
0.38). The offline arms, by contrast, learned a ONE-decision policy from data
whose behaviour policy happened to be sticky, so they are native to hold=1. An
online policy trained at hold=10 is therefore off-cadence when deployed at
hold=1. Both are reported: hold=1 is the published protocol and the headline,
hold=10 is the online arm's native cadence. The principled fix -- sticky
EXPLORATION with a one-decision policy, i.e. eps-z-greedy -- is future work, not
something to build for three algorithms in one week.
"""
import os

import numpy as np

ALGOS = ("ppo", "a2c", "dqn")


def _load(path, algo):
    from stable_baselines3 import PPO, A2C, DQN
    cls = {"ppo": PPO, "a2c": A2C, "dqn": DQN}[algo]
    return cls.load(path, device="cpu")


def infer_algo(path):
    """Algorithm from the checkpoint path; explicit beats guessing."""
    base = os.path.basename(path).lower()
    hits = [a for a in ALGOS if a in base]
    if len(hits) != 1:
        raise ValueError(
            f"cannot infer algorithm from {base!r}; pass algo= explicitly "
            f"(candidates {hits or list(ALGOS)})")
    return hits[0]


class SB3Policy:
    """Quacks like `evaluate.py`'s `Learned`, so `run_episode` can score it."""

    twt_enabled = True          # read by run_episode for enableTwt

    def __init__(self, path, algo=None, deterministic=True,
                 vecnormalize_path=None):
        self.path = os.path.abspath(path)
        self.algo = (algo or infer_algo(path)).lower()
        if self.algo not in ALGOS:
            raise ValueError(f"algo must be one of {ALGOS}, got {self.algo!r}")
        self.model = _load(self.path, self.algo)
        self.deterministic = bool(deterministic)
        self.name = f"online_{self.algo}_" + os.path.basename(path).replace(".zip", "")

        self._vn = None
        if vecnormalize_path:
            # Only reachable for an explicitly-normalised arm. Loading the
            # statistics is mandatory there: a VecNormalize-trained policy
            # evaluated on raw observations is being fed inputs it never saw.
            from stable_baselines3.common.vec_env import VecNormalize
            if not os.path.exists(vecnormalize_path):
                raise FileNotFoundError(
                    f"vecnormalize statistics missing: {vecnormalize_path}")
            self._vn = VecNormalize.load(vecnormalize_path, venv=None)
            self._vn.training = False

    def reset(self):
        pass

    def act(self, state, obs):
        s = np.asarray(state, dtype=np.float32).reshape(1, -1)
        if self._vn is not None:
            s = self._vn.normalize_obs(s)
        a, _ = self.model.predict(s, deterministic=self.deterministic)
        return int(np.asarray(a).reshape(-1)[0])

    def __repr__(self):
        return (f"SB3Policy({self.algo}, deterministic={self.deterministic}, "
                f"normalised={self._vn is not None}, "
                f"{os.path.basename(self.path)})")
