#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # train_online.py
#
# **What it is:** trains one combination of (algorithm, reward, seed) and
# can be stopped and resumed at any point.
#
# ## Why this file exists
#
# Every training run in the study goes through this file. It takes an
# algorithm, a reward, a seed and a budget measured in decisions, and it
# trains until that budget is spent.
#
# One run per process, deliberately. Raising the number of parallel
# environments would change PPO's internal batch structure, which would
# make a parallel PPO a different algorithm from a single-environment one
# and add a confound to the comparison. Where the offline agents fixed a
# hyperparameter -- the discount factor, the network size -- this matches
# them; where there is no offline counterpart, it uses tuned values from a
# reference implementation.
#
# Resumability is a requirement rather than a convenience, because runs are
# later extended to two and four times the original budget. A checkpoint
# therefore stores the optimiser state and the environment's episode
# counter as well as the weights, so a resumed run draws fresh worlds
# instead of silently replaying ones it has already trained on.
#
# ## What happens when it runs, step by step
#
# 1. Builds the environment and the agent from the command-line arguments.
# 2. Loads an existing checkpoint if one is present, and works out how many
#    decisions are still owed.
# 3. Trains, writing a snapshot and updating `progress.txt` as it goes so a
#    watchdog can tell work from a hang.
# 4. Records what it did in `manifest.json` -- budget, seeds, energy spent
#    -- which is the file every later stage trusts.
#
# ## What it reads, and what it writes
#
# - **Reads** `manifest.json` in the output directory if one exists, and
#   resumes from it.
# - **Writes**, into `--outdir`: `model.zip` (the policy), `progress.txt` (the
#   decision count, rewritten atomically), `manifest.json` (budget, seeds,
#   energy spent) and `episodes.jsonl`.
# - **Uses** `twt_online_env.py` and `reward_presets.py`.
# - **Run by** `supervise_online.sh`, which is run by `run_rounds.sh`.
# - **Comes before** `3-evaluation/eval_online.py`, which scores the `model.zip`.
#
# `manifest.json` is written in a `finally` block, so it survives a kill. That
# matters more than it sounds: a reboot once left a `model.zip` with no
# manifest, and a resume would have silently retrained worlds it had already
# seen and counted them twice.
#
# ## How to run it
#
# ```bash
# python3 train_online.py --algo a2c --reward eq1 --seed 42 \
#     --target-decisions 3328 --outdir ../results/runs/a2c_eq1_s42
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
train_online.py -- one online run: (algorithm, reward, seed), resumable.

ONE RUN PER PROCESS, BY DESIGN. Parallelism in this project is K independent OS
processes pulled from a work queue, never a VecEnv and never a
multiprocessing.Pool. Two reasons, both load-bearing:
  * `TwtOnlineEnv` spawns the simulator as a child process, and a daemonic Pool
    worker may not have children -- the first version of the throughput
    measurement died on exactly that.
  * raising `n_envs` changes PPO's rollout structure (`n_steps x n_envs` per
    update), so a 5-env PPO is not the same algorithm as a 1-env PPO. Keeping
    `n_envs=1` matches the reference's DummyVecEnv and removes that confound
    from the offline/online comparison.

HYPERPARAMETERS. Where the offline arms fix a value, parity wins: `gamma=0.95`
(their +/-50 target clip is calibrated for it) and `net_arch=[128,128]`
(capacity is one of the six quantities held identical). Where there is no
offline counterpart -- PPO's and A2C's own knobs -- the reference repo's tuned
values are adopted. Observation and reward normalisation are OFF: the offline
arms consumed raw 130-d states, and normalising the reward would change the
objective, which is condition 2 of the comparison.

THE BUDGET IS IN DECISIONS, NOT AGENT STEPS. At hold=1 they coincide; at hold=10
one agent step is ten decisions. Wall clock tracks decisions, so decisions are
what is budgeted and what the manifest records.

RESUMABILITY IS A FIRST-CLASS REQUIREMENT, not a nicety: the plan is to start
small and extend the same runs to 50k and 100k later. A checkpoint therefore
stores the model AND optimizer state, the replay buffer for DQN, and the env's
episode counter so a resumed run draws NEW worlds instead of silently replaying
the ones it has already seen.
"""
import argparse
import json
import os
import sys
import time

import gymnasium as gym
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# --- find the project's other code folders -------------------------------
# This repository groups modules by role, so a sibling folder's module is not
# importable by default. project_paths.py at the repository root is the single
# place that knows the layout; this walks up to find it and lets it do the
# work. See that file for why this is not done per-script.
_d = os.path.dirname(os.path.abspath(__file__))
while _d != os.path.dirname(_d) and not os.path.exists(
        os.path.join(_d, "project_paths.py")):
    _d = os.path.dirname(_d)
if _d not in sys.path:
    sys.path.insert(0, _d)
import project_paths as _pp  # noqa: E402
_pp.add_code_paths()
# -------------------------------------------------------------------------

from reward_presets import REWARD_KINDS                      # noqa: E402

ALGOS = ("ppo", "a2c", "dqn")
DECISIONS_HINT = 42          # decisions per episode, for episode-count recovery

# Held identical to the offline arms.
GAMMA = 0.95
NET_ARCH = [128, 128]

# No offline counterpart; adopted from the reference repo's tuned run.
PPO_KW = dict(learning_rate=3e-4, n_steps=256, batch_size=64, n_epochs=10,
              gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.5,
              max_grad_norm=0.5)
A2C_KW = dict(learning_rate=7e-4, n_steps=5, gae_lambda=1.0, ent_coef=0.01,
              vf_coef=0.5, max_grad_norm=0.5)
# DQN mirrors the offline DQN as closely as SB3 exposes. The +/-50 Bellman
# target clip is NOT exposed by SB3 and is the single unmatched detail.
DQN_KW = dict(learning_rate=1e-3, batch_size=512, tau=0.005, train_freq=4,
              gradient_steps=1, learning_starts=1000, target_update_interval=200,
              exploration_fraction=0.3, exploration_final_eps=0.05)


class ResilientEnv(gym.Wrapper):
    """Turns an env failure into a truncated episode instead of a dead run.

    Subclasses `gymnasium.Wrapper` because SB3 type-checks its env and rejects
    a plain duck-typed object ("not a Gymnasium environment"). The wrapper also
    forwards spaces and metadata, so those no longer need copying by hand.

    A simulator can time out or die mid-episode. Propagating that would kill a
    13-hour run; swallowing it silently would corrupt the budget. So the episode
    is ended with `truncated=True` (correct: it was cut short, not terminal, and
    SB3 then bootstraps rather than treating it as absorbing), the partial
    decisions are still counted because they really happened, and the failure is
    recorded. Past `max_consecutive` failures the run gives up loudly -- a
    silently-retrying loop that never progresses is worse than a crash.
    """

    def __init__(self, env, max_consecutive=5, log=print):
        super().__init__(env)
        self.max_consecutive = max_consecutive
        self._log = log
        self.failures = 0
        self._consecutive = 0
        self._last_obs = None
        self.decisions = 0

    def reset(self, **kw):
        while True:
            try:
                obs, info = self.env.reset(**kw)
                self._consecutive = 0
                self._last_obs = obs
                return obs, info
            except BaseException as e:
                self.failures += 1
                self._consecutive += 1
                self._log(f"[env] reset failed ({self._consecutive}): {e!r}")
                try:
                    self.env.close()
                except Exception:
                    pass
                if self._consecutive >= self.max_consecutive:
                    raise RuntimeError(
                        f"{self._consecutive} consecutive reset failures") from e
                time.sleep(5)

    def step(self, action):
        try:
            obs, r, term, trunc, info = self.env.step(action)
        except BaseException as e:
            self.failures += 1
            self._consecutive += 1
            self._log(f"[env] step failed ({self._consecutive}): {e!r}")
            # Nothing to credit here any more: every decision of this episode
            # was already credited as it happened, and the step that just
            # raised produced none. Adding _decisions would double-count.
            try:
                self.env.close()
            except Exception:
                pass
            if self._consecutive >= self.max_consecutive:
                raise RuntimeError(
                    f"{self._consecutive} consecutive step failures") from e
            obs = (self._last_obs if self._last_obs is not None
                   else np.zeros(self.observation_space.shape))
            return obs, 0.0, False, True, {"env_error": repr(e)[:200]}
        self._consecutive = 0
        self._last_obs = obs
        # CREDIT EVERY STEP, NOT ONLY AT EPISODE BOUNDARIES.
        #
        # Crediting on `term or trunc` livelocked the entire grid for 2.5 days.
        # With a 3,072-decision target and a 42-decision episode, 73 episodes
        # land on exactly 3,066 and the last 6 decisions can NEVER be credited:
        # `learn(total_timesteps=6)` stops mid-episode, the boundary never
        # arrives, `env.decisions` stays 0, the manifest is written back
        # unchanged, and the supervisor relaunches the run forever -- 285 to 299
        # times per run here, each pass training on ~10 steps that the ledger
        # never saw. Credit-on-boundary plus a target that is not a multiple of
        # the episode length is a permanent livelock, and it also silently
        # breaks the budget, which is the one control variable of this whole
        # comparison.
        #
        # `decisions_this_step` is per-step (not the episode-cumulative
        # `decisions`), so this counts each decision exactly once, counts
        # partial episodes, and lets the ledger reach any target whether or not
        # it is aligned to the episode length.
        self.decisions += int(info.get("decisions_this_step", 0))
        return obs, r, term, trunc, info

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass


class LiveProgress:
    """Writes decisions-so-far and periodically checkpoints, DURING learn().

    WHY THIS IS NOT OPTIONAL. The manifest is written in `finally`, i.e. only
    when the run finishes. Without a live signal the supervisor's
    progress-based watchdog sees 0 decisions for the ~76 minutes a 3,072-decision
    run takes, concludes "stalled" at STALL_MIN, kills four healthy trainers,
    relaunches them with no manifest to resume from, and loops forever making no
    progress. A progress-based watchdog needs something that actually
    progresses.

    Periodic checkpointing is the second half: it bounds what a kill -9, a
    reboot or a watchdog kill can cost to one checkpoint interval instead of the
    whole run.
    """

    def __init__(self, outdir, env, algo, every_steps=256, log=print,
                 manifest=None, manifest_path=None, base_env=None):
        from stable_baselines3.common.callbacks import BaseCallback

        class _CB(BaseCallback):
            def __init__(inner, verbose=0):
                super().__init__(verbose)
                inner.n = 0

            def _on_step(inner) -> bool:
                inner.n += 1
                if inner.n % every_steps:
                    return True
                # env.decisions is now the true running total, partial
                # episode included, so adding _decisions would double-count.
                dec = env.decisions
                tmp = os.path.join(outdir, "progress.tmp")
                with open(tmp, "w") as fh:
                    fh.write(str(dec))
                os.replace(tmp, os.path.join(outdir, "progress.txt"))
                try:
                    inner.model.save(os.path.join(outdir, "model.zip"))
                    if algo == "dqn":
                        inner.model.save_replay_buffer(
                            os.path.join(outdir, "replay_buffer.pkl"))
                    # THE ACCOUNTING MUST BE CHECKPOINTED TOO. A reboot on
                    # 2026-11-17 killed four runs outright: model.zip survived
                    # because it was saved here, but manifest.json did not,
                    # because it was only written in `finally`. On restart the
                    # run would have resumed from decisions_done=0 -- retraining
                    # what it had already done and, with episodes_done=0,
                    # replaying the very worlds it had already seen. Weights
                    # without accounting is not a resumable checkpoint.
                    if manifest is not None and manifest_path:
                        snap = dict(manifest)
                        snap["decisions_done"] = manifest["_base_decisions"] + dec
                        snap["agent_steps_done"] = int(inner.model.num_timesteps)
                        snap["episodes_done"] = (
                            manifest["_base_episodes"]
                            + int(getattr(base_env, "_episode", 0)))
                        snap["env_failures"] = (
                            manifest["_base_failures"] + env.failures)
                        snap["checkpointed_at"] = time.strftime("%F %T")
                        snap.pop("_base_decisions", None)
                        snap.pop("_base_episodes", None)
                        snap.pop("_base_failures", None)
                        mt = manifest_path + ".tmp"
                        with open(mt, "w") as fh:
                            json.dump(snap, fh, indent=2)
                        os.replace(mt, manifest_path)
                except Exception as e:
                    log(f"[ckpt] save failed: {e!r}")
                return True

        self.cb = _CB()


def build_model(algo, env, seed, tb=None):
    from stable_baselines3 import PPO, A2C, DQN
    pk = dict(net_arch=NET_ARCH)
    common = dict(policy="MlpPolicy", env=env, gamma=GAMMA, seed=seed,
                  verbose=0, device="cpu", policy_kwargs=pk,
                  tensorboard_log=tb)
    if algo == "ppo":
        return PPO(**common, **PPO_KW)
    if algo == "a2c":
        return A2C(**common, **A2C_KW)
    if algo == "dqn":
        return DQN(**common, **DQN_KW,
                   buffer_size=200_000, replay_buffer_kwargs=None)
    raise ValueError(algo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=ALGOS)
    ap.add_argument("--reward", required=True, choices=list(REWARD_KINDS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--target-decisions", type=int, required=True)
    ap.add_argument("--hold", type=int, default=1)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--seed-lo", type=int, default=100)
    ap.add_argument("--seed-hi", type=int, default=2506)
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    logf = open(os.path.join(a.outdir, "train.log"), "a", buffering=1)

    def log(*m):
        s = f"{time.strftime('%F %T')} " + " ".join(str(x) for x in m)
        print(s, flush=True)
        logf.write(s + "\n")

    man_path = os.path.join(a.outdir, "manifest.json")
    man = {"algo": a.algo, "reward": a.reward, "seed": a.seed, "hold": a.hold,
           "decisions_done": 0, "agent_steps_done": 0, "episodes_done": 0,
           "env_failures": 0, "target_decisions": a.target_decisions,
           "history": []}
    if os.path.exists(man_path):
        with open(man_path) as fh:
            man.update(json.load(fh))
        man["target_decisions"] = a.target_decisions      # may have been raised
        log(f"[resume] manifest found: decisions_done={man['decisions_done']}")
    elif os.path.exists(os.path.join(a.outdir, "progress.txt")):
        # Hard-kill recovery: weights were checkpointed but the manifest was
        # not. progress.txt is the next-best record of how far this run got.
        # Counting it as done is the conservative choice -- it slightly
        # UNDER-trains rather than silently repeating work and replaying worlds.
        try:
            with open(os.path.join(a.outdir, "progress.txt")) as fh:
                recovered = int(fh.read().strip() or 0)
        except Exception:
            recovered = 0
        if recovered > 0:
            man["decisions_done"] = recovered
            man["episodes_done"] = recovered // DECISIONS_HINT
            man["recovered_from_progress_txt"] = True
            log(f"[recover] no manifest; recovered decisions_done={recovered} "
                f"from progress.txt (episodes~{man['episodes_done']})")

    remaining_dec = a.target_decisions - man["decisions_done"]
    if remaining_dec <= 0:
        log(f"[done] already at {man['decisions_done']} >= {a.target_decisions}")
        with open(os.path.join(a.outdir, "RUN_DONE"), "w") as fh:
            fh.write("1\n")
        return 0
    remaining_steps = max(1, remaining_dec // max(1, a.hold))

    if a.no_build:
        import offline_evaluate as OE
        if "--no-build" not in OE.NS3_TARGET:
            OE.NS3_TARGET = OE.NS3_TARGET + " --no-build"
    from twt_online_env import TwtOnlineEnv

    # Resume must draw NEW worlds. The episode counter is carried in the
    # manifest and advances the seed-pool offset, so a resumed run never
    # replays the episodes the earlier segment already trained on.
    pool = list(range(a.seed_lo, a.seed_hi))
    off = man["episodes_done"] % len(pool)
    pool = pool[off:] + pool[:off]
    log(f"[env] seed pool rotated by {off} (episodes_done={man['episodes_done']})")

    base = TwtOnlineEnv(seg_prefix=f"on{a.algo[0]}{a.reward[0]}",
                        hold_steps=a.hold, reward_kind=a.reward,
                        worker=a.worker, seed_pool=pool,
                        nonstationary=True, sp_aligned=True, sleep_guard_us=0)
    env = ResilientEnv(base, log=log)

    model_path = os.path.join(a.outdir, "model.zip")
    buf_path = os.path.join(a.outdir, "replay_buffer.pkl")
    resumed = os.path.exists(model_path)
    if resumed:
        from stable_baselines3 import PPO, A2C, DQN
        cls = {"ppo": PPO, "a2c": A2C, "dqn": DQN}[a.algo]
        model = cls.load(model_path, env=env, device="cpu")
        if a.algo == "dqn" and os.path.exists(buf_path):
            model.load_replay_buffer(buf_path)
            log(f"[resume] replay buffer restored ({model.replay_buffer.size()})")
        log(f"[resume] model restored from {model_path}")
    else:
        model = build_model(a.algo, env, a.seed,
                            tb=os.path.join(a.outdir, "tb"))
        log(f"[init] {a.algo} gamma={GAMMA} net_arch={NET_ARCH}")

    log(f"[train] reward={a.reward} hold={a.hold} "
        f"remaining_decisions={remaining_dec} remaining_agent_steps={remaining_steps}")
    # Seed progress.txt immediately so the watchdog has a value from second one,
    # not only after the first callback fires.
    with open(os.path.join(a.outdir, "progress.txt"), "w") as fh:
        fh.write(str(man["decisions_done"]))
    man["_base_decisions"] = man["decisions_done"]
    man["_base_episodes"] = man["episodes_done"]
    man["_base_failures"] = man["env_failures"]
    # CHECKPOINT CADENCE MUST BE IN DECISIONS, NOT AGENT STEPS. One agent step
    # spends `hold` decisions, so a fixed 256 agent steps means 256 decisions at
    # hold=1 but 2,560 at hold=10 -- and a hold=10 cell is only 332 agent steps
    # long, so the FIRST checkpoint would land at 77% of the run, ~2.7 h in.
    # The supervisor reads progress.txt and kills a run it believes is stalled
    # (STALL_MIN), so nothing would ever reach its first checkpoint: kill,
    # relaunch from zero, forever. That is the same livelock the progress.txt
    # mechanism was introduced to fix, reintroduced through its cadence.
    # 256 // 1 == 256, so hold=1 behaviour -- and the published grid -- is
    # unchanged bit for bit.
    ckpt_steps = max(8, 256 // max(1, a.hold))
    log(f"[ckpt] every {ckpt_steps} agent steps "
        f"= {ckpt_steps * a.hold} decisions (hold={a.hold})")
    live = LiveProgress(a.outdir, env, a.algo, every_steps=ckpt_steps, log=log,
                        manifest=man, manifest_path=man_path, base_env=base)
    t0 = time.time()
    try:
        model.learn(total_timesteps=remaining_steps,
                    reset_num_timesteps=not resumed,
                    progress_bar=False, callback=live.cb)
    finally:
        model.save(model_path)
        if a.algo == "dqn":
            model.save_replay_buffer(buf_path)
        dec = env.decisions
        man.pop("_base_decisions", None)
        man.pop("_base_episodes", None)
        man.pop("_base_failures", None)
        man["decisions_done"] += dec
        man["agent_steps_done"] = int(model.num_timesteps)
        man["episodes_done"] += int(getattr(base, "_episode", 0))
        man["env_failures"] += env.failures
        man["history"].append(
            dict(at=time.strftime("%F %T"), decisions=dec,
                 wall_s=round(time.time() - t0, 1),
                 dec_per_s=round(dec / max(1e-9, time.time() - t0), 4),
                 env_failures=env.failures, resumed=resumed))
        with open(man_path, "w") as fh:
            json.dump(man, fh, indent=2)
        with open(os.path.join(a.outdir, "progress.txt"), "w") as fh:
            fh.write(str(man["decisions_done"]))
        env.close()
        log(f"[save] decisions_done={man['decisions_done']} "
            f"agent_steps={man['agent_steps_done']} failures={env.failures} "
            f"wall={time.time() - t0:.0f}s")

    # ── ZERO-PROGRESS CIRCUIT BREAKER ──────────────────────────────────────
    # A launch that credits nothing while the target is still unmet is the
    # livelock signature, and it must not be survivable in silence. The root
    # cause above is fixed, but a progress-based supervisor also needs to be
    # able to GIVE UP on a run rather than relaunch it forever: the 2.5-day
    # livelock burned ~56 process-hours precisely because no component was
    # allowed to conclude "this run is not advancing".
    if dec == 0 and man["decisions_done"] < a.target_decisions:
        man["zero_progress_launches"] = man.get("zero_progress_launches", 0) + 1
    else:
        man["zero_progress_launches"] = 0
    if man["zero_progress_launches"] >= 3:
        why = (f"3 consecutive launches credited 0 decisions at "
               f"{man['decisions_done']}/{a.target_decisions}")
        with open(os.path.join(a.outdir, "RUN_BLOCKED"), "w") as fh:
            fh.write(why + "\n")
        log(f"[blocked] {why}; wrote RUN_BLOCKED so the supervisor stops "
            f"relaunching instead of looping")
    with open(man_path, "w") as fh:
        json.dump(man, fh, indent=2)

    if man["decisions_done"] >= a.target_decisions:
        with open(os.path.join(a.outdir, "RUN_DONE"), "w") as fh:
            fh.write("1\n")
        log("[done] target reached")
    return 0


if __name__ == "__main__":
    sys.exit(main())
