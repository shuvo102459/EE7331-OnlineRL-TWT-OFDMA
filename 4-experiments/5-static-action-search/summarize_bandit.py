#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # summarize_bandit.py
#
# **What it is:** prices the search from its own episode files and compares
# its winner with the agent's policy.
#
# ## Why this file exists
#
# Writes the summary behind Section IV-D's search paragraph: how many
# episodes it ran, how much energy that cost, what its best action scored,
# and whether that is distinguishable from what the agent found.
#
# One bug here is worth recording, because it is the kind that flatters a
# result. The first version priced the search using the converged agent's
# energy per decision. But a converged agent sits in the cheap, low-duty
# corner of the action space, while a search has to run the expensive
# high-duty schedules too -- so the estimate was systematically low. It now
# sums the actual joules from the search's own files.
#
# ## What it reads, and what it writes
#
# - **Reads** the static-action evaluations, the agent runs' `snapshots.json`
#   and their scores, plus `comparison_17.json` and `budget_summary.json`.
# - **Writes** `results/bandit_summary.json`.
# - **Feeds** the report's claim that an exhaustive screen ties the agent at
#   2.85 times the energy.
#
# ## How to run it
#
# ```bash
# python3 summarize_bandit.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
summarize_bandit.py -- what the successive-halving bandit found, and what it cost.

Three things the paper needs:

1. **The best static action's efficiency**, scored on the same fifty worlds, by
   the same ratio-of-means, as every other row in the table.
2. **The bandit's interaction cost**, in the same units as the agent's
   exploration energy, so "online RL is the cheapest way to find a static
   schedule" becomes a measured comparison instead of a bound. Cost is SUMMED
   FROM THE BANDIT'S OWN EPISODE FILES, not projected from the agent's
   J/decision. Projecting it was the original implementation here and it is
   wrong by a measured 27.6%: the agent collapses onto one cheap low-duty
   action, so its J/episode is drawn from the cheapest corner of the space,
   while a sweep must also run the max-duty schedules that cost 2-3x more.
   The projected figure is still reported, labelled as such, because the gap
   between the two is itself the finding.
3. **WHICH action the agent found.** Evaluation is deterministic given the
   action, so a static action and a learned policy that agree on per-world
   energy AND throughput across all fifty worlds are emitting the same action.
   That identifies the agent's action by fingerprint, which the learned json
   cannot do on its own: they record `modal_schedule`, which is
   `(a % 380) // 19` -- a bucket of nineteen actions, not the action.

Refuses (exit 1) if any finalist lacks all fifty worlds.
"""
import argparse
import glob
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
EVDIR = os.path.join(HERE, "results", "evals")
W_LO, W_HI = 90000, 90050
WORLDS = list(range(W_LO, W_HI))


def fp(pw):
    """A policy's fingerprint: per-world (energy, throughput), rounded hard
    enough to survive json round-tripping but not enough to merge actions."""
    return tuple((round(pw[w][0], 6), round(pw[w][1], 6)) for w in sorted(pw))


def static_perworld(action):
    pw = {}
    for w in WORLDS:
        f = os.path.join(EVDIR, f"a{action:03d}_w{w}.json")
        if not os.path.exists(f):
            return None
        j = json.load(open(f))
        pw[w] = (j["energy_mj_total"] / 1000.0, j["throughput_mbps"])
    return pw


def ratio_of_means(pw):
    return sum(v[0] for v in pw.values()) / sum(v[1] for v in pw.values())


def learned_cells():
    """Every learned cell of the entropy arm, with its per-world fingerprint."""
    out = {}

    def ftag(d):
        p = os.path.join(d, "snapshots.json")
        if not os.path.exists(p):
            return None
        sn = json.load(open(p))
        return next((x["tag"] for x in sn if x.get("why") == "final"),
                    sn[-1]["tag"] if sn else None)

    def cdir(arm, s):
        if s == 42:
            return os.path.join(BASE, "budget", "results", "runs", f"a2c_{arm}_s42")
        if arm == "ent001":
            return os.path.join(BASE, "control5", "results", "runs", f"a2c_ent001_s{s}")
        return os.path.join(BASE, "seeds5", "results", "runs", f"a2c_ent010_s{s}")

    for arm in ("ent001", "ent010"):
        for tag in ("ck03328", "ck06656", "FINAL"):
            for s in (42, 43, 44, 45, 46):
                d = cdir(arm, s)
                if not os.path.isdir(d):
                    continue
                t = ftag(d) if tag == "FINAL" else tag
                if not t:
                    continue
                pw = {}
                for f in glob.glob(os.path.join(d, f"eval_{t}_s900*.json")):
                    j = json.load(open(f))
                    pw[j["seed"]] = (j["energy_mj_total"] / 1000.0,
                                     j["throughput_mbps"])
                if len(pw) == 50:
                    out[(arm, tag, s)] = pw
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    fin = os.path.join(HERE, "results", "finalists.txt")
    if not os.path.exists(fin):
        print("finalists.txt missing -- the run has not reached R4"); return 1
    finalists = [int(x) for x in open(fin).read().split()]

    problems = []
    rows = []
    for act in finalists:
        pw = static_perworld(act)
        if pw is None:
            problems.append(f"action {act}: not all 50 worlds scored")
            continue
        sched, asg, ofdma = (act % 380) // 19, act % 19, act // 380
        rows.append(dict(action=act, schedule=sched, assignment=asg,
                         ofdma=ofdma, J_per_Mbps=ratio_of_means(pw),
                         fp=fp(pw)))
    rows.sort(key=lambda r: r["J_per_Mbps"])

    # ---- cost, in the agent's own units -----------------------------------
    B = json.load(open(os.path.join(BASE, "budget", "results",
                                    "budget_summary.json")))
    a2c_J = B["cells"]["a2c_ent010_s42"]["training"]["energy_J"]
    j_per_dec = a2c_J / 13312.0
    j_per_ep = j_per_dec * 42.0
    n_ep = len(glob.glob(os.path.join(EVDIR, "a*_w*.json")))

    # MEASURED, by summing what the bandit's own episodes actually burnt. Do
    # not price this arm with the agent's J/episode: every episode's energy is
    # in its own json, so a projection here would substitute a model for data
    # that is already in hand -- and that model is known to run 27.6% low.
    bandit_J = 0.0
    for f in glob.glob(os.path.join(EVDIR, "a*_w*.json")):
        bandit_J += json.load(open(f))["energy_mj_total"] / 1000.0
    bandit_J_projected = n_ep * j_per_ep
    bandit_J_per_ep = bandit_J / n_ep if n_ep else None

    # ---- which action did the agent find? ---------------------------------
    lc = learned_cells()
    by_fp = {fp(pw): k for k, pw in lc.items()}
    matches = []
    for r in rows:
        k = by_fp.get(r["fp"])
        if k:
            matches.append(dict(action=r["action"], cell=list(k),
                                J_per_Mbps=r["J_per_Mbps"]))

    comp = json.load(open(os.path.join(BASE, "comparison", "results",
                                       "comparison_17.json")))
    byn = {x["n"]: x for x in comp["rows"]}
    iql = byn[10]["J_per_Mbps"]
    hand = byn[9]["J_per_Mbps"]

    out = dict(
        finalists=[{k: v for k, v in r.items() if k != "fp"} for r in rows],
        best=({k: v for k, v in rows[0].items() if k != "fp"} if rows else None),
        n_episodes=n_ep,
        J_per_decision=j_per_dec,
        J_per_episode=j_per_ep,
        bandit_energy_J=bandit_J,
        bandit_energy_projected_J=bandit_J_projected,
        bandit_J_per_episode_measured=bandit_J_per_ep,
        bandit_projection_error_pct=(
            100.0 * (bandit_J - bandit_J_projected) / bandit_J_projected
            if bandit_J_projected else None),
        a2c_4x_energy_J=a2c_J,
        bandit_over_a2c=bandit_J / a2c_J if a2c_J else None,
        offline_logging_J=499176.0,
        iql_J_per_Mbps=iql,
        hand_J_per_Mbps=hand,
        learned_action_matches=matches,
        problems=problems,
    )
    if rows:
        b = rows[0]["J_per_Mbps"]
        out["best_vs_iql_pct"] = 100.0 * (iql - b) / iql
        out["best_share_of_iql_gain_pct"] = 100.0 * (hand - b) / (hand - iql)

    print("=" * 74)
    print("SUCCESSIVE-HALVING BANDIT over the 380 OFDMA-off static actions")
    print("=" * 74)
    print(f"{'action':>7} {'sched':>6} {'group':>6} {'J/Mb/s':>9}  vs IQL")
    for r in rows:
        print(f"{r['action']:>7} {r['schedule']:>6} {r['assignment']:>6} "
              f"{r['J_per_Mbps']:>9.4f}  {100*(iql-r['J_per_Mbps'])/iql:>+6.1f}%")
    print(f"\nIQL (best offline)        {iql:.4f}")
    print(f"hand-designed             {hand:.4f}")
    print(f"\nepisodes actually run     {n_ep:,}")
    print(f"cost, MEASURED            {bandit_J/1000:.1f} kJ "
          f"({bandit_J_per_ep:.1f} J/episode)")
    print(f"cost, projected from A2C  {bandit_J_projected/1000:.1f} kJ "
          f"({j_per_ep:.1f} J/episode)")
    print(f"  -> the projection runs  "
          f"{100*(bandit_J-bandit_J_projected)/bandit_J_projected:+.1f}%")
    print(f"A2C 4x exploration        {a2c_J/1000:.1f} kJ")
    print(f"bandit / A2C              {bandit_J/a2c_J:.2f}x")
    print(f"=> the bandit costs       {bandit_J/a2c_J:.2f}x the agent")
    if matches:
        print("\nthe agent's action, identified by 50-world fingerprint:")
        for m in matches:
            print(f"  action {m['action']} == learned cell {m['cell']} "
                  f"({m['J_per_Mbps']:.4f} J/Mb/s)")
    else:
        print("\nno finalist fingerprint-matches any learned cell "
              "(the bandit's best is an action the agent never reached)")
    if problems:
        print("\nPROBLEMS -- not reportable:")
        for p in problems:
            print("  " + p)

    with open(a.out + ".tmp", "w") as fh:
        json.dump(out, fh, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(f"\nwrote {a.out}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
