#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # gate3_nonaligned_target.py
#
# **What it is:** proves a budget that is not a whole number of episodes
# can still finish -- the livelock that cost 2.5 days.
#
# ## Why this file exists
#
# An episode is 42 decisions. A target of 3,072 is not a multiple of 42, so
# the last few decisions fall inside an unfinished episode.
#
# The driver credited progress only when an episode completed. So the
# learner would stop mid-episode, the episode boundary would never arrive,
# the ledger would never advance, and the supervisor would relaunch the run
# -- forever. It did that for two and a half days and took sixteen of
# thirty-six cells with it.
#
# This gate runs a deliberately non-aligned target and requires it to
# terminate. It is the regression test for a bug that was invisible while
# it was happening, because every individual component looked healthy.
#
# ## How to run it
#
# ```bash
# python3 gate3_nonaligned_target.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
GATE 3 -- a budget target that is NOT a multiple of the episode length must
still complete.

WHY THIS GATE EXISTS. The grid livelocked for 2.5 days on exactly this case.
The episode is 42 decisions; the round-1 target was 3,072; 73 episodes land on
3,066; and `ResilientEnv.step` credited `info["decisions"]` only when an
episode ended. So the final 6 decisions could never be credited:
`learn(total_timesteps=6)` stops mid-episode, no boundary arrives, the manifest
is written back unchanged at 3,066, and the supervisor relaunches the run
forever -- 285 to 299 times per run, each pass training on ~10 steps the ledger
never saw. 16 of 36 cells had to be discarded.

THE GATE IS DISCRIMINATING BY CONSTRUCTION. It asks for 50 decisions, which is
not a multiple of 42. The pre-fix code could only ever credit 42 (one completed
episode) or 0; crediting exactly 50 is a result the old code cannot produce.

Run: venv/bin/python verify/gate3_nonaligned_target.py > out 2>&1; echo "SCRIPT EXIT=$?"
(no pipe -- a pipe reports the exit status of the LAST command, which has let a
failed gate look like a pass four times in this project.)
"""
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPISODE = 42
TARGET = 50                      # 50 % 42 == 8, deliberately not aligned
OUT = os.path.join(HERE, "results", "gate3_nonaligned")

checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""),
          flush=True)


def main():
    assert TARGET % EPISODE, "the gate is pointless if TARGET is episode-aligned"
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)

    cmd = [os.path.join(HERE, "venv", "bin", "python"),
           os.path.join(HERE, "code", "train_online.py"),
           "--algo", "a2c", "--reward", "eq1", "--seed", "42",
           "--target-decisions", str(TARGET), "--hold", "1",
           "--outdir", OUT, "--worker", "91", "--no-build"]
    print("$ " + " ".join(cmd), flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    wall = time.time() - t0
    print(p.stdout[-3000:], flush=True)
    if p.returncode != 0:
        print("STDERR:\n" + p.stderr[-3000:], flush=True)
    check("trainer exited 0", p.returncode == 0, f"rc={p.returncode} wall={wall:.0f}s")

    man_p = os.path.join(OUT, "manifest.json")
    check("manifest written", os.path.exists(man_p), man_p)
    if not os.path.exists(man_p):
        return 1
    man = json.load(open(man_p))
    dec = man["decisions_done"]
    steps = man["agent_steps_done"]

    # THE GATE. 50 credited, not 42, not 0.
    check("target reached exactly", dec == TARGET, f"decisions_done={dec} target={TARGET}")
    check("NOT the old episode-aligned undercount", dec != EPISODE,
          f"decisions_done={dec}; pre-fix code could only credit {EPISODE} or 0")
    check("credit is not episode-quantised", dec % EPISODE != 0,
          f"{dec} % {EPISODE} = {dec % EPISODE}")
    # At hold=1 one agent step IS one decision, so the two ledgers must agree.
    check("decisions == agent steps at hold=1", dec == steps,
          f"decisions={dec} agent_steps={steps}")
    check("partial episode was counted", man["episodes_done"] >= 2,
          f"episodes_done={man['episodes_done']} "
          f"(42 + 8 decisions spans two episodes)")
    check("RUN_DONE written", os.path.exists(os.path.join(OUT, "RUN_DONE")))
    check("RUN_BLOCKED not written", not os.path.exists(os.path.join(OUT, "RUN_BLOCKED")))
    check("no env failures", man["env_failures"] == 0, f"{man['env_failures']}")
    h = man.get("history", [])
    check("single launch sufficed", len(h) == 1, f"{len(h)} launch(es)")
    check("that launch credited > 0", h and h[0]["decisions"] > 0,
          f"decisions={h[0]['decisions'] if h else None}")
    check("zero_progress counter clean", man.get("zero_progress_launches", 0) == 0,
          f"{man.get('zero_progress_launches', 0)}")
    check("progress.txt agrees", open(os.path.join(OUT, "progress.txt")).read().strip()
          == str(dec))

    npass = sum(1 for _, ok, _ in checks if ok)
    print(f"\n{npass}/{len(checks)} checks passed", flush=True)
    if npass == len(checks):
        print("GATE 3 PASSED: a non-episode-aligned budget target completes.", flush=True)
        return 0
    print("GATE 3 FAILED", flush=True)
    for n, ok, d in checks:
        if not ok:
            print("  FAILED:", n, d, flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
