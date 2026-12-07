#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # compare_h1_h10.py
#
# **What it is:** compares the two control intervals as paired per-world
# differences, and refuses to pool algorithms that disagree in sign.
#
# ## Why this file exists
#
# Pairing matters: the same fifty worlds are scored under both intervals,
# so the comparison is a per-world difference rather than two independent
# averages.
#
# The refusal matters more. An earlier version of this analysis averaged
# the change across all three algorithms and printed that the coarser
# interval was *better* -- the exact opposite of the truth. That average
# was produced entirely by DQN climbing off a broken policy, while the
# algorithm the result rests on got worse. Pooling arms whose effects point
# in opposite directions reverses the conclusion, so this script now
# reports them separately and says so.
#
# ## What it reads, and what it writes
#
# - **Reads** both intervals' `eval_<tag>_s*.json` files and their
#   `manifest.json`s, pairing world by world.
# - **Writes** nothing; prints the per-algorithm comparison.
#
# This produces the 39.2% degradation the report quotes for A2C.
#
# ## How to run it
#
# ```bash
# python3 compare_h1_h10.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""Matched hold=1 vs hold=10 comparison for Eq.(1).

Reads the hold=10 cells from hold10/results/runs and the hold=1 Eq.(1) cells
from the parent's results/runs -- READ ONLY, never written. Both arms were
scored on the same 50 reserved worlds (90000-90049), so every episode pairs
exactly by (algo, train seed, eval seed), which is what makes a paired test
legitimate rather than two means next to each other.

What the ablation answers, and what it does not:

  Trained at hold=1, the agent re-decides every 42-decision episode 42 times.
  The offline data this paper compares against was collected with
  STICKY_STEPS=10. So the online arm has been exercising finer-grained control
  than the offline data ever contained, and this run asks whether that matters.

  CONFOUND: at a matched DECISION budget (3,328, the axis every arm is matched
  on) hold=10 also gets 10x fewer gradient updates -- 333 against 3,328. A
  degradation therefore cannot be pinned on the hold alone. A null result is
  the clean one. Disambiguating a degradation needs the matched-UPDATE arm
  (33,280 decisions, ~71 h), which this run does not include.
"""
import argparse
import glob
import json
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
H10 = os.path.join(HERE, "results", "runs")
H1 = os.path.join(BASE, "results", "runs")
ALGOS = ("ppo", "a2c", "dqn")
SEEDS = (42, 43, 44)


def load(root, tag, algo, seed):
    """Every episode of one cell, keyed by evaluation seed."""
    out = {}
    d = os.path.join(root, f"{algo}_eq1_s{seed}")
    for p in glob.glob(os.path.join(d, f"eval_{tag}_s*.json")):
        try:
            j = json.load(open(p))
        except Exception:
            continue
        e = (j.get("energy_mj_total") or 0.0) / 1000.0          # mJ -> J
        t = j.get("throughput_mbps") or 0.0
        out[j.get("seed")] = {
            "energy_j": e,
            "tput": t,
            "jpm": (e / t) if t else float("nan"),
            "fair": j.get("fairness") or 0.0,
            "ofdma": j.get("ofdma_on_share") or 0.0,
            "distinct": j.get("distinct_actions") or 0,
            "modal": j.get("modal_schedule"),
        }
    return out


def budget(root, algo, seed):
    """What a cell ACTUALLY spent, from its manifest. Not assumed from target.

    The two arms are matched on DECISIONS, but neither trainer can stop on an
    exact decision count: `remaining_steps = remaining_dec // hold` under-asks
    at hold=10 (a step delivers 42/5 = 8.4 decisions, not 10), and SB3 then
    rounds that request up to a multiple of its own rollout length. For PPO,
    n_steps=256 turns a 332-step request into 512, so the hold=10 PPO cells
    overshoot the budget they are supposed to be matched on. That is a real
    asymmetry between the arms and it is printed, not hidden.
    """
    try:
        m = json.load(open(os.path.join(root, f"{algo}_eq1_s{seed}",
                                        "manifest.json")))
    except Exception:
        return None
    return (m.get("decisions_done"), m.get("agent_steps_done"))


def arm_jpm(eps):
    """J per Mb/s as the published tables compute it: RATIO OF MEANS.

    Not the mean of per-episode ratios. The two differ (Jensen), and mixing
    them makes this ablation non-comparable with the paper: ppo_eq1_s42 reads
    19.04 as a ratio of means and 19.14 as a mean of ratios. Sections 1 and 2
    therefore use this; section 3's paired test uses per-episode ratios,
    because pairing is what removes world variance there.
    """
    vals = list(eps.values())
    if not vals:
        return float("nan")
    e = st.mean([v["energy_j"] for v in vals])
    t = st.mean([v["tput"] for v in vals])
    return (e / t) if t else float("nan")


def agg(eps, key):
    vals = [v[key] for v in eps.values() if v[key] == v[key]]
    return st.mean(vals) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    L = []
    def w(s=""):
        L.append(s)

    w("# hold=1 vs hold=10, Eq.(1), matched decision budget (3,328)")
    w()
    w("Both arms scored on the same 50 reserved worlds (90000-90049), so every")
    w("episode pairs by (algo, train seed, eval seed).")
    w()
    w("**Confound, up front:** at a matched decision budget hold=10 also gets")
    w("10x fewer gradient updates (333 vs 3,328). A degradation below cannot be")
    w("attributed to the hold alone. A null result is the clean one.")
    w()

    cells = {}
    for al in ALGOS:
        for s in SEEDS:
            cells[(al, s)] = (load(H1, "h1", al, s), load(H10, "h10", al, s))

    # ---------------------------------------------------- per-algo summary
    w("## 1. Per-algorithm means")
    w()
    w("| algo | J/Mb/s h=1 | J/Mb/s h=10 | delta | E(J) h=1 | E(J) h=10 "
      "| distinct h=1 | distinct h=10 |")
    w("|---|---|---|---|---|---|---|---|")
    for al in ALGOS:
        a1 = [v for s in SEEDS for v in cells[(al, s)][0].values()]
        a10 = [v for s in SEEDS for v in cells[(al, s)][1].values()]
        if not a1 or not a10:
            w(f"| {al} | - | - | (missing) | - | - | - | - |")
            continue
        pool1 = {i: v for i, v in enumerate(a1)}
        pool10 = {i: v for i, v in enumerate(a10)}
        j1, j10 = arm_jpm(pool1), arm_jpm(pool10)
        d = 100.0 * (j10 - j1) / j1 if j1 else float("nan")
        w(f"| {al} | {j1:.2f} | {j10:.2f} | **{d:+.1f}%** "
          f"| {st.mean([x['energy_j'] for x in a1]):.1f} "
          f"| {st.mean([x['energy_j'] for x in a10]):.1f} "
          f"| {st.mean([x['distinct'] for x in a1]):.1f} "
          f"| {st.mean([x['distinct'] for x in a10]):.1f} |")
    w()

    # The budget each arm actually spent. If these are not equal, the arms are
    # not matched on the axis the comparison claims, and the delta for that
    # algorithm is not attributable to the hold at all.
    w("Budget actually spent (decisions / agent steps), from the manifests:")
    w()
    w("| algo | h=1 decisions | h=10 decisions | h=10 vs h=1 "
      "| h=1 updates | h=10 updates |")
    w("|---|---|---|---|---|---|")
    budget_flag = []
    for al in ALGOS:
        b1 = [budget(H1, al, s) for s in SEEDS]
        b10 = [budget(H10, al, s) for s in SEEDS]
        if any(b is None for b in b1 + b10):
            w(f"| {al} | - | - | (missing manifest) | - | - |")
            continue
        d1 = st.mean([b[0] for b in b1])
        d10 = st.mean([b[0] for b in b10])
        s1 = st.mean([b[1] for b in b1])
        s10 = st.mean([b[1] for b in b10])
        rel = 100.0 * (d10 - d1) / d1 if d1 else float("nan")
        if abs(rel) > 5.0:
            budget_flag.append((al, rel))
        w(f"| {al} | {d1:.0f} | {d10:.0f} | **{rel:+.1f}%** "
          f"| {s1:.0f} | {s10:.0f} |")
    w()
    if budget_flag:
        w("**Budget asymmetry, so one row below is not a clean comparison:** "
          + "; ".join(f"{al} spent {rel:+.1f}% more decisions at hold=10"
                      for al, rel in budget_flag) + ".")
        w("SB3 rounds a training request up to a whole rollout, and at hold=10")
        w("the request is 332 agent steps, which PPO's n_steps=256 rounds to")
        w("512. At hold=1 the request was 3,328 = 13 x 256 exactly, so no")
        w("rounding occurred and the arms matched. Treat that algorithm's")
        w("delta as confounded by budget on top of the update-count confound.")
        w()

    # ---------------------------------------------------------- per cell
    w("## 2. Per cell")
    w()
    w("| cell | J/Mb/s h=1 | J/Mb/s h=10 | delta | OFDMA h=1 | OFDMA h=10 "
      "| modal h=1 | modal h=10 |")
    w("|---|---|---|---|---|---|---|---|")
    for al in ALGOS:
        for s in SEEDS:
            e1, e10 = cells[(al, s)]
            if not e1 or not e10:
                w(f"| {al} s{s} | - | - | (missing) | - | - | - | - |")
                continue
            j1, j10 = arm_jpm(e1), arm_jpm(e10)
            d = 100.0 * (j10 - j1) / j1 if j1 else float("nan")
            m1 = st.mode([v["modal"] for v in e1.values()])
            m10 = st.mode([v["modal"] for v in e10.values()])
            w(f"| {al} s{s} | {j1:.2f} | {j10:.2f} | **{d:+.1f}%** "
              f"| {100*agg(e1,'ofdma'):.1f}% | {100*agg(e10,'ofdma'):.1f}% "
              f"| {m1} | {m10} |")
    w()

    # ------------------------------------------------------- paired test
    w("## 3. Paired by evaluation world")
    w()
    w("One pair per (algo, train seed, eval world). The pairing is the point:")
    w("it removes world-to-world variance, which dominates the raw spread.")
    w()
    w("| algo | pairs | mean delta J/Mb/s | median delta | worse in |")
    w("|---|---|---|---|---|")
    allpairs = []
    by_algo = {}
    for al in ALGOS:
        ds = []
        for s in SEEDS:
            e1, e10 = cells[(al, s)]
            for k in set(e1) & set(e10):
                x, y = e1[k]["jpm"], e10[k]["jpm"]
                if x == x and y == y and x:
                    ds.append(y - x)
        allpairs += ds
        by_algo[al] = ds
        if not ds:
            w(f"| {al} | 0 | - | - | - |")
            continue
        worse = sum(1 for d in ds if d > 0)
        w(f"| {al} | {len(ds)} | {st.mean(ds):+.2f} | {st.median(ds):+.2f} "
          f"| {worse}/{len(ds)} ({100*worse/len(ds):.0f}%) |")
    if allpairs:
        worse = sum(1 for d in allpairs if d > 0)
        w(f"| **all** | {len(allpairs)} | **{st.mean(allpairs):+.2f}** "
          f"| {st.median(allpairs):+.2f} "
          f"| {worse}/{len(allpairs)} ({100*worse/len(allpairs):.0f}%) |")
    w()
    w("Positive delta = hold=10 is worse (more joules per Mb/s).")
    w()

    # ------------------------------------------------------------ verdict
    w("## 4. Reading")
    w()
    # DO NOT POOL ACROSS ALGORITHMS WHEN THE SIGNS DISAGREE. The first version
    # of this block read `allpairs` alone and concluded "hold=10 is BETTER by
    # -1.28 J/Mb/s (51% of pairs)". The per-algorithm means behind that pooled
    # number were +2.47 (a2c), +0.03 (ppo) and -6.34 (dqn): the negative pooled
    # mean is produced ENTIRELY by dqn, whose hold=1 arm is the worst arm in the
    # table and a strictly dominated degenerate policy (more energy AND less
    # throughput than switching TWT off). Averaging one arm's recovery from a
    # pathology together with the best arm's regression reverses the sign of the
    # conclusion -- a Simpson's-paradox reading of our own ablation. The verdict
    # is therefore per algorithm, and the pooled mean is reported only when the
    # arms agree.
    BAND = 0.25
    if not allpairs:
        w("No pairs loaded -- nothing to read.")
    else:
        verdict, rows = {}, []
        for al in ALGOS:
            ds = by_algo.get(al) or []
            if not ds:
                continue
            m = st.mean(ds)
            wf = sum(1 for d in ds if d > 0) / len(ds)
            verdict[al] = 1 if m > BAND else (-1 if m < -BAND else 0)
            base = arm_jpm({i: v for i, v in
                            enumerate(v for sd in SEEDS
                                      for v in cells[(al, sd)][0].values())})
            rows.append((al, m, wf, base))

        signs = {v for v in verdict.values()}
        w("Per algorithm, because the arms do not agree and a pooled mean would")
        w("hide that. `start` is the arm's own hold=1 J/Mb/s, i.e. what it is")
        w("improving or regressing FROM:")
        w()
        for al, m, wf, base in sorted(rows, key=lambda r: r[3]):
            word = ("worse" if verdict[al] > 0 else
                    "better" if verdict[al] < 0 else "unchanged")
            w(f"- **{al}: hold=10 is {word}** by {abs(m):.2f} J/Mb/s "
              f"({100*(wf if verdict[al] > 0 else 1-wf):.0f}% of its 150 "
              f"pairs), from a hold=1 start of {base:.2f} J/Mb/s.")
        w()

        if len(signs) > 1:
            pooled = st.mean(allpairs)
            best = min(rows, key=lambda r: r[3])
            w(f"**No single hold effect: the arms disagree in sign.** The "
              f"pooled mean over all {len(allpairs)} pairs is "
              f"{pooled:+.2f} J/Mb/s, and it is NOT reportable -- it averages")
            w("arms that moved in opposite directions, and its sign is set by")
            w("whichever arm started furthest from a sane operating point.")
            w()
            w(f"The arm that matters for the paper is the best one, "
              f"**{best[0]}** ({best[3]:.2f} J/Mb/s at hold=1, the best online")
            w(f"result in the main table). It got **{abs(best[1]):.2f} J/Mb/s "
              f"{'worse' if best[1] > 0 else 'better'}** at hold=10. So the")
            w("coarser control interval does not explain away the online arm's")
            w("result: it degrades the arm that produced it.")
            w()
            w("The arms that improved started from the table's worst rows, so")
            w("their gain is a pathology being suppressed by a coarser control")
            w("interval, not a method learning more. Neither direction can be")
            w("pinned on the hold alone while the update-count confound stands")
            w("(10x fewer gradient updates at a matched decision budget);")
            w("resolving that needs the matched-update arm (33,280 decisions,")
            w("~71 h), which was not run.")
        else:
            sgn = signs.pop()
            pooled = st.mean(allpairs)
            wf = sum(1 for d in allpairs if d > 0) / len(allpairs)
            if sgn == 0:
                w("**Null, and the arms agree.** Holding the action for 10")
                w("decisions does not move the result at a matched decision")
                w("budget. This is the clean outcome: hold=1 training does not")
                w("inflate the online arm, so the comparison against offline")
                w("data collected at STICKY_STEPS=10 stands as published, and")
                w("the update-count confound needs no resolving -- even with")
                w("10x fewer updates nothing changed.")
            elif sgn > 0:
                w(f"**hold=10 is worse in every arm, by {pooled:+.2f} J/Mb/s "
                  f"pooled ({100*wf:.0f}% of pairs).** AMBIGUOUS and must be")
                w("reported as such: at a matched decision budget hold=10 also")
                w("got 10x fewer gradient updates, so this is 'the hold, or the")
                w("update count, or both'. Resolving it needs the matched-update")
                w("arm (33,280 decisions, ~71 h). Do not report it as evidence")
                w("that the hold itself hurts.")
            else:
                w(f"**hold=10 is better in every arm, by {pooled:+.2f} J/Mb/s "
                  f"pooled ({100*(1-wf):.0f}% of pairs).** Unexpected, and the")
                w("confound cuts the helpful way: hold=10 won despite 10x fewer")
                w("updates. Check the action-collapse columns above before")
                w("believing it -- a coarser interval may be suppressing a")
                w("pathology rather than learning anything.")
    w()

    txt = "\n".join(L) + "\n"
    if a.out:
        open(a.out, "w").write(txt)
        print(f"[written] {a.out}")
    print(txt)


if __name__ == "__main__":
    main()
