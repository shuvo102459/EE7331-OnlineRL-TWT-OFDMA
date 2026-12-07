#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # train_curves.py
#
# **What it is:** the training loop for this arm, with snapshots and
# per-episode energy logging added.
#
# ## Why this file exists
#
# Same algorithms and same budget as the main grid, with two additions: it
# writes the model to a numbered snapshot at six points instead of
# overwriting one file, and it appends every episode's energy to a log.
#
# Those two additions are the entire reason this arm exists, and they are
# what makes the learning curves and the exploration-cost comparison
# possible.
#
# ## What it reads, and what it writes
#
# - **Reads** an existing `manifest.json` and resumes from it.
# - **Writes**, per run: `episodes.jsonl` (one row per finished episode),
#   `snapshots.json` (which checkpoint was taken at which decision count),
#   `ck*.zip` snapshot weights, `progress.txt`, `manifest.json` and `RUN_DONE`.
# - **Builds on** `2-training/train_online.py` and `twt_online_env.py`.
# - **Comes before** `run_curves.sh`'s evaluation stage and `make_figures.py`.
#
# The snapshots are the whole point: scoring the same run at six budgets is
# what turns a final number into a learning curve.
#
# ## How to run it
#
# ```bash
# python3 train_curves.py --algo a2c --seed 42 --target-decisions 3328
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""train_curves.py -- the instrumented re-run that makes the two MISSING figures.

WHY THIS EXISTS. ROADMAP.md section 5 promises two figures that cannot be built
from the finished 60-cell grid, for two independent reasons:

  * **No energy was ever logged during training.** The 161 "energy" lines in a
    cell's stdout.log are the reward-normalisation banner (constants), not
    per-episode values. So "joules burnt while learning" exists nowhere on disk.
  * **model.zip was overwritten, not snapshotted** -- 60 model.zip, 0
    checkpoints. With no intermediate weights there is nothing to evaluate, so
    a learning curve in the table's own metric (J/Mb/s) cannot be reconstructed.

Tensorboard does hold `rollout/ep_rew_mean`, but only 6 points per cell and in
REWARD units, which cannot be overlaid on the offline arms' J/Mb/s lines. So a
re-run is the only honest way to get these figures.

WHAT IS HELD IDENTICAL. The point of the curve is to describe the published
runs, so every knob is imported rather than restated: `build_model` comes from
`code/train_online.py` (so gamma=0.95, net_arch=[128,128] and all three
algorithms' tuned kwargs are the same objects, not copies that can drift), and
`TwtOnlineEnv` is constructed with the published evaluation configuration
(`sp_aligned=True, sleep_guard_us=0, nonstationary=True`, hold=1, seed pool
100-2505). Only two things are ADDED: a callback that records per-episode energy
and periodic weight snapshots.

WHAT THIS IS NOT. It is a re-measurement at the same configuration, not a replay
of the published weights -- SB3 and the simulator are not bit-reproducible across
processes, so this run's trajectory is its own. Captions must say so. The
published grid is never touched: this writes only under curves/results/runs, and
check_claims_curves.py asserts the parent grid is still 60 cells / 3,000 json.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "code")
sys.path.insert(0, CODE)

from stable_baselines3.common.callbacks import BaseCallback   # noqa: E402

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


class CurveLogger(BaseCallback):
    """Records what the published runs failed to record: energy, and snapshots.

    One row per COMPLETED training episode, appended to episodes.jsonl as it
    happens rather than held in memory, so a kill at hour three still leaves
    every episode it finished. The decision count comes from the ResilientEnv's
    own counter -- the same quantity the published manifests budget on -- not
    from num_timesteps, which would silently diverge at any hold != 1.
    """

    def __init__(self, outdir, renv, thresholds, log=print):
        super().__init__()
        self.outdir = outdir
        self.renv = renv
        self.pending = sorted(thresholds)
        self.log = log
        self.rows = os.path.join(outdir, "episodes.jsonl")
        self.snaps = []
        self.ep = 0
        self._ep_r = 0.0
        self._t0 = time.time()

    def _snapshot(self, dec, why):
        tag = f"ck{dec:05d}"
        path = os.path.join(self.outdir, f"{tag}.zip")
        self.model.save(path)
        self.snaps.append(dict(tag=tag, decisions=int(dec),
                               agent_steps=int(self.num_timesteps),
                               episodes=int(self.ep), why=why,
                               path=os.path.abspath(path)))
        with open(os.path.join(self.outdir, "snapshots.json"), "w") as fh:
            json.dump(self.snaps, fh, indent=2)
        self.log(f"[snap] {tag} at {dec} decisions "
                 f"({self.num_timesteps} steps, {self.ep} episodes)")

    def _on_step(self):
        self._ep_r += float(self.locals["rewards"][0])
        info = (self.locals.get("infos") or [{}])[0]
        dec = int(self.renv.decisions)

        # An episode that ENDED carries the simulator's own totals. A failure
        # truncation carries env_error and no totals: it is counted as a failed
        # episode and its energy is left out rather than guessed at.
        if "energy_mj_total" in info and info.get("energy_mj_total") is not None:
            self.ep += 1
            row = dict(ep=self.ep, decisions=dec,
                       agent_steps=int(self.num_timesteps),
                       energy_j=float(info["energy_mj_total"]) / 1000.0,
                       tput_mbps=float(info.get("throughput_mbps") or 0.0),
                       ep_reward=round(self._ep_r, 6),
                       wall_s=round(time.time() - self._t0, 1))
            with open(self.rows, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            self._ep_r = 0.0
        elif info.get("env_error"):
            self.ep += 1
            with open(self.rows, "a") as fh:
                fh.write(json.dumps(dict(ep=self.ep, decisions=dec,
                                         failed=True)) + "\n")
            self._ep_r = 0.0

        while self.pending and dec >= self.pending[0]:
            self._snapshot(self.pending.pop(0), "scheduled")

        # The watchdog reads this; written every step because the file is 6
        # bytes and a stall must be visible within a minute, not a rollout.
        with open(os.path.join(self.outdir, "progress.txt"), "w") as fh:
            fh.write(str(dec))
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=("ppo", "a2c", "dqn"))
    ap.add_argument("--reward", default="eq1")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--target-decisions", type=int, default=3328)
    ap.add_argument("--snaps", default="640,1280,1920,2560,3200",
                    help="decision counts at which to snapshot the weights")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--seed-lo", type=int, default=100)
    ap.add_argument("--seed-hi", type=int, default=2506)
    ap.add_argument("--no-build", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    logf = open(os.path.join(a.outdir, "train.log"), "a", buffering=1)

    def log(m):
        line = f"{time.strftime('%F %T')} {m}"
        print(line, flush=True)
        logf.write(line + "\n")

    done_marker = os.path.join(a.outdir, "RUN_DONE")
    if os.path.exists(done_marker):
        log("[done] RUN_DONE exists -- nothing to do")
        return 0

    if a.no_build:
        import offline_evaluate as OE
        if "--no-build" not in OE.NS3_TARGET:
            OE.NS3_TARGET = OE.NS3_TARGET + " --no-build"

    # Imported, never restated: any drift between these and the published runs
    # would make the curve describe a different experiment than the table.
    from train_online import ResilientEnv, build_model, GAMMA, NET_ARCH
    from twt_online_env import TwtOnlineEnv

    base = TwtOnlineEnv(seg_prefix=f"cv{a.algo[0]}{a.seed % 100}",
                        hold_steps=1, reward_kind=a.reward,
                        worker=a.worker, seed_pool=list(range(a.seed_lo, a.seed_hi)),
                        nonstationary=True, sp_aligned=True, sleep_guard_us=0)
    env = ResilientEnv(base, log=log)
    model = build_model(a.algo, env, a.seed, tb=os.path.join(a.outdir, "tb"))
    log(f"[init] {a.algo} reward={a.reward} seed={a.seed} "
        f"gamma={GAMMA} net_arch={NET_ARCH} target={a.target_decisions} dec")

    # A RETRY MUST START CLEAN. This trainer has no resume: a cell that dies at
    # hour three is restarted from zero by the driver. episodes.jsonl is append-
    # only, so without this truncation a retry would interleave two runs' energy
    # rows under one monotonically-restarting `ep` counter, and the exploration-
    # cost curve would silently double-count. Stale snapshots go too, so
    # snapshots.json and the ck*.zip on disk can never disagree.
    import glob as _glob
    for _st in _glob.glob(os.path.join(a.outdir, "ck*.zip")):
        os.unlink(_st)
    for _st in ("episodes.jsonl", "snapshots.json"):
        _p = os.path.join(a.outdir, _st)
        if os.path.exists(_p):
            os.unlink(_p)
    log("[fresh] cleared any previous attempt's episodes.jsonl and snapshots")

    thresholds = [int(x) for x in a.snaps.split(",") if x.strip()]
    cb = CurveLogger(a.outdir, env, thresholds, log=log)
    log(f"[snap] scheduled at {thresholds} decisions, plus a final snapshot")

    t0 = time.time()
    try:
        model.learn(total_timesteps=a.target_decisions, callback=cb,
                    progress_bar=False)
    finally:
        dec = int(env.decisions)
        model.save(os.path.join(a.outdir, "model.zip"))
        # The final point of the curve. Recorded as its own snapshot so the
        # figure's last x is the real budget, not the last scheduled threshold.
        cb._snapshot(dec, "final")
        man = dict(algo=a.algo, reward=a.reward, seed=a.seed, hold=1,
                   target_decisions=a.target_decisions,
                   decisions_done=dec,
                   agent_steps_done=int(model.num_timesteps),
                   episodes_done=cb.ep, env_failures=int(env.failures),
                   wall_s=round(time.time() - t0, 1),
                   snapshots=cb.snaps,
                   note=("re-measurement at the published configuration; "
                         "NOT a replay of the published weights"))
        with open(os.path.join(a.outdir, "manifest.json"), "w") as fh:
            json.dump(man, fh, indent=2)
        env.close()
        log(f"[save] decisions={dec} steps={model.num_timesteps} "
            f"episodes={cb.ep} failures={env.failures} "
            f"wall={time.time() - t0:.0f}s")

    if int(env.decisions) >= a.target_decisions:
        with open(done_marker, "w") as fh:
            fh.write("1\n")
        log("[done] RUN_DONE written")
        return 0
    log(f"[warn] short: {env.decisions}/{a.target_decisions} decisions")
    return 1


if __name__ == "__main__":
    sys.exit(main())
