#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # check_claims_h10.py
#
# **What it is:** re-derives this arm's numbers from its runs and compares
# them with the report.
#
# ## Why this file exists
#
# The usual guard, with one piece of history attached. An earlier version
# of this check asserted that decisions equalled agent steps times ten. But
# an episode is 42 decisions and 42 is not divisible by ten, so an episode
# is actually spent as four full holds and a remainder of two -- 8.4
# decisions per step, never exactly ten.
#
# The assertion was therefore impossible to satisfy, and it rejected nine
# cells of perfectly good data after a ten-hour run. It was replaced with a
# stricter reconstruction rather than deleted, because the thing it was
# trying to verify was still worth verifying.
#
# ## What it reads, and what it writes
#
# - **Reads** each run's `manifest.json`, the `num_timesteps` recorded inside
#   `model.zip` itself, and the evaluation JSONs.
# - **Writes** nothing; prints problems and exits non-zero.
#
# It cross-checks the manifest against the model's own step count, because
# this arm has a separate runs root and a path mix-up would otherwise score
# the main pipeline's models and call them the ablation's.
#
# ## How to run it
#
# ```bash
# python3 check_claims_h10.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""Gates for the hold=10 ablation. A SEPARATE verifier, not a patch.

`code/check_claims_online.py` cannot be reused here and must not be edited:
it asserts HOLD_IDENTITY (agent_steps_done == decisions_done, true only at
hold=1) and COVERAGE (one row per algo x 4 rewards). Both fail by construction
on a 9-cell eq1-only hold=10 grid, so reusing it would mean either weakening
the gates that protect the published tables or reading a red result as real.

The last gate is the one that matters most: ISOLATION proves this ablation
did not write into the main tree. The run directory name carries no hold tag
(`jobdir(){ echo "$RUNS/${1}_${2}_s${3}"; }`), so a hold=10 run pointed at the
parent's results/runs would silently overwrite the finished 60-cell grid's
model.zip and manifest.json. That is why hold10/ has its own runs root, and
why we assert the parent is intact rather than assume it.
"""
import argparse
import glob
import json
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RUNS = os.path.join(HERE, "results", "runs")
PARENT_RUNS = os.path.join(BASE, "results", "runs")

ALGOS = ("ppo", "a2c", "dqn")
REWARD = "eq1"
SEEDS = (42, 43, 44)
HOLD = 10
# An episode is 42 decisions and 42 % HOLD != 0, which drives HOLD_ARITH below.
EP_DECISIONS = 42
STEPS_PER_EP = -(-EP_DECISIONS // HOLD)      # ceil: [10,10,10,10,2] -> 5 steps
EVAL_LO, EVAL_HI = 90000, 90049


class Report:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail=""):
        self.rows.append((name, bool(ok), detail))

    def render(self):
        bad = 0
        for name, ok, detail in self.rows:
            tag = "PASS" if ok else "FAIL"
            if not ok:
                bad += 1
            print(f"  [{tag}] {name}" + (f" -- {detail}" if detail else ""))
        return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=3328,
                    help="decision budget per cell")
    a = ap.parse_args()

    cells = [f"{al}_{REWARD}_s{s}" for al in ALGOS for s in SEEDS]
    rep = Report()
    print(f"verifying the hold={HOLD} ablation under {RUNS}")
    print(f"  grid   {' '.join(ALGOS)} x {REWARD} x {' '.join(map(str, SEEDS))}"
          f" = {len(cells)} cells")
    print(f"  target {a.target} decisions/run, hold={HOLD}\n")

    mans, missing = {}, []
    for c in cells:
        mp = os.path.join(RUNS, c, "manifest.json")
        if not os.path.exists(mp):
            missing.append(c)
            continue
        try:
            mans[c] = json.load(open(mp))
        except Exception as e:
            missing.append(f"{c}({e.__class__.__name__})")
    rep.add("GRID every promised cell has a manifest", not missing,
            f"{len(mans)}/{len(cells)} present"
            + (f"; missing {', '.join(missing)}" if missing else ""))

    # Every per-cell gate below must also require the FULL cell count. A check
    # written as "no cell violates X" passes vacuously when no cell exists,
    # which is how a gate silently stops being a gate -- the same shape as a
    # build gate that checks for an output file instead of an exit status.
    allcells = len(mans) == len(cells)

    # --- budget, in DECISIONS (the axis every arm in the paper is matched on)
    short = [f"{c}:{m.get('decisions_done')}" for c, m in mans.items()
             if (m.get("decisions_done") or 0) < a.target]
    rep.add(f"BUDGET every cell credited >= {a.target} decisions",
            allcells and not short,
            (f"min={min((m.get('decisions_done') or 0) for m in mans.values())}"
             if mans else "no cells")
            + (f"; short {', '.join(short)}" if short else ""))

    wrong = [f"{c}:hold={m.get('hold')}" for c, m in mans.items()
             if m.get("hold") != HOLD]
    rep.add(f"HOLD every manifest records hold={HOLD}", allcells and not wrong,
            ", ".join(wrong) or f"{len(mans)} cells")

    # HOLD ARITHMETIC -- the first version of this gate was WRONG, and failed
    # all 9 cells on correct data. It asserted
    #     0 <= decisions_done - agent_steps_done * HOLD < HOLD
    # which is the hold=1 identity (dec == steps) generalised by multiplying by
    # the hold. That is structurally impossible here: an episode is 42
    # decisions, and `TwtOnlineEnv.step` breaks its hold loop on
    # `_decisions >= max_decisions`, so an episode is spent as [10,10,10,10,2]
    # -- ceil(42/10) = 5 agent steps for 42 decisions, i.e. 8.4 decisions per
    # step, never 10. `42 % 10 != 0` is the entire cause. A gate may not be
    # deleted because it is red, so this replacement is TIGHTER, not looser.
    #
    # Each training segment is one `model.learn` call and one `history` entry,
    # and each starts a fresh episode, so a segment's decisions must decompose
    # as full*42 + rem*HOLD with rem in 0..STEPS_PER_EP-1, and the agent steps
    # that decomposition implies -- summed over segments -- must equal the step
    # count SB3 itself reports in the manifest. Nothing is free to vary: a
    # wrong hold, a wrong episode length, a segment credited twice, a resume
    # that replayed, or a hand-edited manifest each break it.
    bad = []
    for c, m in mans.items():
        hist = m.get("history") or []
        if not hist:
            bad.append(f"{c}: no history to check")
            continue
        steps, broke = 0, False
        for h in hist:
            full, r = divmod(int(h.get("decisions") or 0), EP_DECISIONS)
            if r % HOLD:
                bad.append(f"{c}: segment of {h.get('decisions')} decisions "
                           f"leaves {r} over whole episodes, not a multiple "
                           f"of {HOLD}")
                broke = True
                break
            steps += full * STEPS_PER_EP + r // HOLD
        if broke:
            continue
        tot = sum(int(h.get("decisions") or 0) for h in hist)
        if tot != (m.get("decisions_done") or 0):
            bad.append(f"{c}: history sums to {tot} but decisions_done="
                       f"{m.get('decisions_done')}")
        elif steps != (m.get("agent_steps_done") or 0):
            bad.append(f"{c}: {m.get('decisions_done')} decisions imply "
                       f"{steps} agent steps, manifest says "
                       f"{m.get('agent_steps_done')}")
    rep.add(f"HOLD_ARITH decisions decompose into {EP_DECISIONS}-decision "
            f"episodes at hold={HOLD} "
            f"({EP_DECISIONS / STEPS_PER_EP:g} dec/agent step)",
            allcells and not bad,
            "; ".join(bad) or f"{len(mans)} cells agree")

    drift = []
    for c in mans:
        mz = os.path.join(RUNS, c, "model.zip")
        if not os.path.exists(mz):
            drift.append(f"{c}: no model.zip")
            continue
        try:
            with zipfile.ZipFile(mz) as z:
                nt = int(json.loads(z.read("data").decode())["num_timesteps"])
        except Exception as e:
            drift.append(f"{c}: UNREADABLE {e.__class__.__name__}")
            continue
        if mans[c].get("agent_steps_done") != nt:
            drift.append(f"{c}: manifest={mans[c].get('agent_steps_done')}"
                         f" model.zip={nt}")
    rep.add("CKPT_DRIFT manifest agent_steps_done == num_timesteps",
            allcells and not drift,
            "; ".join(drift) or f"{len(mans)} cells agree")

    mism = [c for c, m in mans.items()
            if c != f"{m.get('algo')}_{m.get('reward')}_s{m.get('seed')}"]
    rep.add("IDENTITY manifest algo/reward/seed match the directory",
            allcells and not mism,
            ", ".join(mism) or f"{len(mans)} cells")

    # --- evaluation
    ev = {c: sorted(glob.glob(os.path.join(RUNS, c, f"eval_h{HOLD}_s*.json")))
          for c in cells}
    nev = sum(len(v) for v in ev.values())
    wrong = [f"{c}:{len(v)}" for c, v in ev.items() if len(v) != 50]
    rep.add("EVAL_COUNT every cell has 50 episodes", not wrong,
            f"{nev} json over {len(cells)} cells"
            + (f"; wrong {', '.join(wrong)}" if wrong else ""))

    badseed, badhold, badsteps, badmodel, stale = [], [], [], [], []
    for c, paths in ev.items():
        seen = set()
        mz = os.path.join(RUNS, c, "model.zip")
        mt = os.path.getmtime(mz) if os.path.exists(mz) else 0
        for p in paths:
            try:
                d = json.load(open(p))
            except Exception as e:
                badsteps.append(f"{os.path.basename(p)}:{e.__class__.__name__}")
                continue
            s = d.get("seed")
            if not (EVAL_LO <= (s or -1) <= EVAL_HI) or s in seen:
                badseed.append(f"{c}:{s}")
            seen.add(s)
            if d.get("hold_steps") != HOLD:
                badhold.append(f"{c}:{d.get('hold_steps')}")
            if d.get("steps") != 42:
                badsteps.append(f"{c}:{d.get('steps')}")
            if os.path.abspath(os.path.join(RUNS, c)) not in \
                    os.path.abspath(d.get("model") or ""):
                badmodel.append(f"{os.path.basename(p)}")
            if os.path.getmtime(p) < mt:
                stale.append(os.path.basename(p))

    rep.add(f"EVAL_RESERVED seeds distinct and in [{EVAL_LO},{EVAL_HI}]",
            nev == 50 * len(cells) and not badseed, ", ".join(badseed[:6]) or f"{nev}/{50*len(cells)} episodes")
    rep.add(f"EVAL_HOLD every episode scored at hold={HOLD}",
            nev == 50 * len(cells) and not badhold,
            ", ".join(sorted(set(badhold))[:6]) or f"{nev}/{50*len(cells)} episodes")
    rep.add("EVAL_STEPS every episode ran 42 decisions",
            nev == 50 * len(cells) and not badsteps,
            ", ".join(sorted(set(badsteps))[:6]) or f"{nev}/{50*len(cells)} episodes")
    rep.add("EVAL_MODEL every episode scored its own cell's weights",
            nev == 50 * len(cells) and not badmodel, ", ".join(badmodel[:6]) or f"{nev}/{50*len(cells)} episodes")
    rep.add("FRESHNESS every score newer than its model.zip",
            nev == 50 * len(cells) and not stale,
            ", ".join(stale[:6]) or f"{nev}/{50*len(cells)} episodes")

    # --- the gate that protects the published work
    pcells = [d for d in sorted(os.listdir(PARENT_RUNS))
              if os.path.isdir(os.path.join(PARENT_RUNS, d))] \
        if os.path.isdir(PARENT_RUNS) else []
    pj = len(glob.glob(os.path.join(PARENT_RUNS, "*", "eval_h1_s*.json")))
    pbad = []
    for d in pcells:
        mp = os.path.join(PARENT_RUNS, d, "manifest.json")
        if not os.path.exists(mp):
            continue
        try:
            if json.load(open(mp)).get("hold") != 1:
                pbad.append(d)
        except Exception:
            pbad.append(f"{d}(unreadable)")
    ok = (RUNS != PARENT_RUNS and len(pcells) == 60 and pj == 3000 and not pbad)
    rep.add("ISOLATION the main 60-cell grid is untouched", ok,
            f"{len(pcells)} cells (want 60), {pj} eval_h1 json (want 3000)"
            + (f", NOT hold=1: {', '.join(pbad)}" if pbad else ""))

    bad = rep.render()
    n = len(rep.rows)
    if bad:
        print(f"\nRESULT: {bad} of {n} CHECKS FAILED -- not reportable")
        sys.exit(1)
    print(f"\nRESULT: ALL {n} CHECKS PASSED -- the hold={HOLD} ablation is reportable")


if __name__ == "__main__":
    main()
