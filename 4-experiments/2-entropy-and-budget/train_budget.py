#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # train_budget.py
#
# **What it is:** the training entry point for this arm, which adds the
# entropy-bonus setting and records the entropy trace.
#
# ## Why this file exists
#
# Identical to the main training script except that the exploration bonus
# is settable from the command line and the policy's entropy is logged as
# training proceeds.
#
# That trace is what turns a result into an explanation: it is how the
# report can say the agent stopped improving because its entropy hit 0.002
# rather than merely observing that its score plateaued.
#
# ## What it reads, and what it writes
#
# - **Reads** `manifest.json` to resume.
# - **Writes** `manifest.json` (written to a temp name and renamed, so a kill
#   cannot corrupt it), `episodes.jsonl`, `progress.txt`, snapshots and
#   `RUN_DONE`.
# - **Builds on** `train_curves.py` and `2-training/train_online.py`.
#
# This is the arm that answers whether the plateau is a budget problem or an
# exploration problem: the same algorithm at four times the budget, with the
# entropy bonus at its published value and at ten times it.
#
# ## How to run it
#
# ```bash
# python3 train_budget.py --algo a2c --ent-coef 0.10 --seed 42 \
#     --target-decisions 13312
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""train_budget.py -- the 4x-budget / entropy-coefficient arm.

WHY THIS EXISTS. The finished curves run answered "what does A2C score at
3,328 decisions" but not "is that score a ceiling". The TensorBoard logs it
left behind say the policy's entropy fell to 0.086 nats of a possible 6.633
(ln 760), i.e. ~99.3% of the probability mass on ONE action, while PPO's never
moved off uniform (6.569). Those two facts predict opposite things about a
longer run:

  * A2C has no probability mass left to explore with, so more decisions alone
    should reproduce 5.679 exactly. Only a larger entropy bonus can falsify
    that.
  * PPO never started, so more decisions alone may well change its result.

This file runs both tests. It writes ONLY under budget/results; the published
curves run, the 17-scenario comparison and the report are read-never-written.

WHAT IS HELD IDENTICAL to the published runs: `build_model`, `GAMMA`,
`NET_ARCH` and `ResilientEnv` are imported from code/train_online.py, and the
environment is constructed with the same published evaluation configuration
(sp_aligned=True, sleep_guard_us=0, nonstationary=True, hold=1, pool 100-2505).
Exactly two things differ, both on the command line: --target-decisions and
--ent-coef.

WHY THIS TRAINER RESUMES AND curves/train_curves.py DOES NOT. A curves cell was
3.5 h, so a restart-from-zero was cheaper than resume logic. A cell here is
~14 h, and this machine rebooted mid-run once already. So the resume follows
code/train_online.py's proven pattern -- manifest, seed-pool rotation by
episodes_done, reset_num_timesteps=False -- with one addition it needs and the
published trainer does not: because a SIGKILL skips the `finally` block, the
rows in episodes.jsonl can run PAST the last checkpoint. On resume they are
truncated back to the checkpoint, so the exploration-energy total can never
double-count a replayed episode.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASE, "code"))
sys.path.insert(0, os.path.join(BASE, "curves"))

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

from train_curves import CurveLogger                          # noqa: E402

# Checkpoint cadence, in DECISIONS (not agent steps, not episodes). At hold=1
# one decision is one step, so 256 decisions is ~11 min -- far inside any stall
# threshold, and it bounds how much work a reboot can cost.
CKPT_EVERY = 256


class BudgetLogger(CurveLogger):
    """CurveLogger with a resume offset.

    CurveLogger reads `renv.decisions`, which is a per-PROCESS counter: after a
    resume it restarts at zero. Left alone, every snapshot threshold would fire
    a second time and the x-axis would fold back on itself. Every decision
    count here is therefore `base + renv.decisions`, where `base` is what the
    manifest says previous processes completed.
    """

    def __init__(self, outdir, renv, thresholds, base_dec, base_ep,
                 model_path, log=print):
        super().__init__(outdir, renv, thresholds, log=log)
        self.base_dec = int(base_dec)
        self.ep = int(base_ep)
        self.model_path = model_path
        self._next_ckpt = self.base_dec + CKPT_EVERY
        # Thresholds already passed in an earlier process must not re-fire.
        self.pending = [t for t in self.pending if t > self.base_dec]

    def total_decisions(self):
        return self.base_dec + int(self.renv.decisions)

    def _snapshot(self, dec, why):
        """Same as the parent, but `dec` is already a TOTAL, and the path is
        tagged with that total so tags stay stable across resumes."""
        return super()._snapshot(int(dec), why)

    def checkpoint(self, why="periodic"):
        """Write the weights AND the accounting together.

        Weights alone are not a checkpoint: a resume that restored model.zip
        but not episodes_done would rotate the seed pool to the wrong offset
        and silently retrain on worlds it had already seen.
        """
        dec = self.total_decisions()
        self.model.save(self.model_path)
        man = dict(decisions_done=int(dec),
                   episodes_done=int(self.ep),
                   agent_steps_done=int(self.num_timesteps),
                   checkpoint_why=why,
                   checkpoint_at=time.strftime("%F %T"))
        tmp = os.path.join(self.outdir, "manifest.json.tmp")
        with open(tmp, "w") as fh:
            json.dump(man, fh, indent=2)
        os.replace(tmp, os.path.join(self.outdir, "manifest.json"))
        return dec

    def _on_step(self):
        self._ep_r += float(self.locals["rewards"][0])
        info = (self.locals.get("infos") or [{}])[0]
        dec = self.total_decisions()

        if info.get("energy_mj_total") is not None:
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

        if dec >= self._next_ckpt:
            self.checkpoint()
            self._next_ckpt = dec + CKPT_EVERY

        with open(os.path.join(self.outdir, "progress.txt"), "w") as fh:
            fh.write(str(dec))
        return True


def load_manifest(outdir):
    """What previous processes of this cell completed, or a zero manifest.

    progress.txt is the fallback: it is written every step, so it survives a
    kill that took the manifest with it. Its decision count is authoritative
    for 'how far did we get'; episodes_done is then estimated from it, which is
    what code/train_online.py does for the same reason.
    """
    man = dict(decisions_done=0, episodes_done=0, agent_steps_done=0)
    p = os.path.join(outdir, "manifest.json")
    if os.path.exists(p):
        try:
            with open(p) as fh:
                man.update(json.load(fh))
        except json.JSONDecodeError:
            pass          # a torn write; the progress.txt path below recovers
    prog = os.path.join(outdir, "progress.txt")
    if os.path.exists(prog):
        try:
            with open(prog) as fh:
                seen = int(fh.read().strip() or 0)
            if seen > man["decisions_done"]:
                # Only trust it for the DECISION count. Episodes are re-derived
                # at the 42-decision episode length the env guarantees.
                man["decisions_done"] = seen
                man["episodes_done"] = max(man["episodes_done"], seen // 42)
        except ValueError:
            pass
    return man


def truncate_rows(outdir, decisions_done, log):
    """Drop episode rows written past the checkpoint we are resuming from.

    A SIGKILL (a reboot) skips the `finally` save, so episodes.jsonl can hold
    rows for episodes whose weights were never persisted. Those episodes are
    about to be lived again. Kept, they would be counted twice in the
    exploration-energy total -- the headline number of this whole study.
    """
    p = os.path.join(outdir, "episodes.jsonl")
    if not os.path.exists(p):
        return 0
    keep, dropped = [], 0
    with open(p) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                dropped += 1         # a torn final line
                continue
            if int(r.get("decisions", 0)) <= decisions_done:
                keep.append(line)
            else:
                dropped += 1
    if dropped:
        with open(p, "w") as fh:
            fh.write("\n".join(keep) + ("\n" if keep else ""))
        log(f"[resume] dropped {dropped} episode row(s) past the checkpoint "
            f"at {decisions_done} decisions -- they are about to be re-lived")
    return dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=("ppo", "a2c", "dqn"))
    ap.add_argument("--reward", default="eq1")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--target-decisions", type=int, required=True)
    ap.add_argument("--snaps", required=True,
                    help="TOTAL decision counts at which to save weights")
    ap.add_argument("--ent-coef", type=float, default=None,
                    help="override the published entropy coefficient (ppo/a2c)")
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

    from train_online import ResilientEnv, build_model, GAMMA, NET_ARCH
    from twt_online_env import TwtOnlineEnv

    man = load_manifest(a.outdir)
    done = int(man["decisions_done"])
    if done >= a.target_decisions:
        with open(done_marker, "w") as fh:
            fh.write("1\n")
        log(f"[done] already at {done}/{a.target_decisions} decisions")
        return 0
    if done:
        log(f"[resume] {done}/{a.target_decisions} decisions, "
            f"{man['episodes_done']} episodes done")
        truncate_rows(a.outdir, done, log)

    # The seed pool is rotated by the episode count so a resumed run draws NEW
    # worlds. twt_online_env.py hard-codes `np.random.default_rng(0)`, so
    # without this a restart replays the exact world sequence it just trained
    # on and the extra decisions teach it nothing.
    pool = list(range(a.seed_lo, a.seed_hi))
    off = int(man["episodes_done"]) % len(pool)
    pool = pool[off:] + pool[:off]
    log(f"[env] seed pool rotated by {off}")

    base = TwtOnlineEnv(seg_prefix=f"bg{a.algo[0]}{a.seed % 100}",
                        hold_steps=1, reward_kind=a.reward,
                        worker=a.worker, seed_pool=pool,
                        nonstationary=True, sp_aligned=True, sleep_guard_us=0)
    env = ResilientEnv(base, log=log)

    model_path = os.path.join(a.outdir, "model.zip")
    resumed = done > 0 and os.path.exists(model_path)
    if resumed:
        from stable_baselines3 import PPO, A2C, DQN
        cls = {"ppo": PPO, "a2c": A2C, "dqn": DQN}[a.algo]
        model = cls.load(model_path, env=env, device="cpu")
        log(f"[resume] model restored from {model_path}")
    else:
        model = build_model(a.algo, env, a.seed,
                            tb=os.path.join(a.outdir, "tb"))

    # The one deliberate departure from the published configuration. Applied
    # after construction so build_model stays the single source of every other
    # hyperparameter, and asserted so a silent no-op cannot be mistaken for a
    # negative result -- the whole point of this arm is the value of ent_coef.
    if a.ent_coef is not None:
        if a.algo == "dqn":
            log("[ent] DQN has no entropy coefficient -- ignoring --ent-coef")
        else:
            was = float(model.ent_coef)
            model.ent_coef = float(a.ent_coef)
            assert float(model.ent_coef) == float(a.ent_coef), \
                "ent_coef override did not take"
            log(f"[ent] ent_coef {was} -> {model.ent_coef}")

    log(f"[init] {a.algo} reward={a.reward} seed={a.seed} gamma={GAMMA} "
        f"net_arch={NET_ARCH} target={a.target_decisions} resumed={resumed}")

    thresholds = [int(x) for x in a.snaps.split(",") if x.strip()]
    cb = BudgetLogger(a.outdir, env, thresholds, done,
                      int(man["episodes_done"]), model_path, log=log)
    log(f"[snap] remaining thresholds {cb.pending} (+ a final snapshot)")

    remaining = a.target_decisions - done
    t0 = time.time()
    try:
        model.learn(total_timesteps=remaining, callback=cb,
                    reset_num_timesteps=not resumed, progress_bar=False)
    finally:
        dec = cb.checkpoint(why="final")
        cb._snapshot(dec, "final")
        env.close()
        log(f"[save] decisions={dec} episodes={cb.ep} "
            f"failures={env.failures} wall={time.time() - t0:.0f}s")

    if dec >= a.target_decisions:
        with open(done_marker, "w") as fh:
            fh.write("1\n")
        log("[done] RUN_DONE written")
        return 0
    log(f"[warn] short: {dec}/{a.target_decisions} decisions")
    return 1


if __name__ == "__main__":
    sys.exit(main())
