#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # summarize_seeds5.py
#
# **What it is:** summarises the five seeds, per seed and pooled, with a
# paired test against the best offline method.
#
# ## Why this file exists
#
# Writes the JSON the report's headline number comes from. It reports how
# many individual seeds beat the baseline, not just whether the average
# did, because that count is the quantity with a stable meaning when
# results are bimodal.
#
# The paired test compares the two methods world by world over the same
# fifty worlds, which is far more sensitive than comparing two averages.
#
# ## What it reads, and what it writes
#
# - **Reads** each seed's `snapshots.json` and its `eval_<tag>_s*.json` scores.
# - **Writes** `results/seeds5_summary.json`.
# - **Imported by** `summarize_extra.py` and `summarize_control5.py`, so the
#   three arms score cells the same way rather than three similar ways.
#
# It refuses to write `SEEDS5_DONE` over a result it cannot report, which is
# the difference between a finished run and a run that merely stopped.
#
# ## How to run it
#
# ```bash
# python3 summarize_seeds5.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
summarize_seeds5.py -- aggregate A2C ent_coef=0.10 over five training seeds.

WHY THIS IS NOT A ONE-LINER. Three things have gone wrong in this project in
exactly this step, and each is guarded here:

  1. A mean of ratios is not a ratio of means (Jensen). Every J/Mb/s below is
     mean(E) / mean(T), the convention the published table states.
  2. A cell that is only partly evaluated silently reports a biased mean. The
     4x arm was read at 58% complete once. Every cell is checked for exactly
     50 distinct worlds and REFUSED otherwise.
  3. Pooling arms whose signs disagree printed a conclusion backwards once.
     Here the per-seed values are printed individually, so a seed that
     disagrees with the other four is visible rather than averaged away.

Seed 42 lives under budget/ (the finished 4x arm) and seeds 43-46 under
seeds5/. Both are read, never written.

Exit 1 if any cell is missing or incomplete, so the driver cannot write
SEEDS5_DONE over an unreportable result.
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
# SEEDS5_RUNS exists so this script can be exercised against copied fixtures
# before a 15-hour run is committed to it. Unset, it reads the real tree.
RUNS_DIR = os.environ.get("SEEDS5_RUNS") or os.path.join(HERE, "results", "runs")
CELLS = {
    42: os.environ.get("SEEDS5_S42") or
        os.path.join(BASE, "budget", "results", "runs", "a2c_ent010_s42"),
}
for _s in (43, 44, 45, 46):
    CELLS[_s] = os.path.join(RUNS_DIR, f"a2c_ent010_s{_s}")

N_WORLDS = 50
WORLD_LO, WORLD_HI = 90000, 90049


def final_tag(d):
    """The tag the trainer marked final -- its exact decision count lands on an
    episode boundary and so differs per cell; it cannot be hard-coded."""
    p = os.path.join(d, "snapshots.json")
    if not os.path.exists(p):
        return None
    snaps = json.load(open(p))
    for s in snaps:
        if s.get("why") == "final":
            return s["tag"]
    return snaps[-1]["tag"] if snaps else None


def load_cell(d, tag):
    """Returns rows keyed by world seed, so a later paired test cannot mis-align.

    build_comparison.py builds its per_world arrays as
    `[mean over fits of world s for s in sorted(seeds)]`, i.e. ordered by world
    seed 90000..90049. Anything compared against it must be sorted the same way
    or the pairing is silently wrong and so is the p-value.
    """
    by_world = {}
    for f in glob.glob(os.path.join(d, f"eval_{tag}_s*.json")):
        m = re.search(r"_s(\d+)\.json$", f)
        if not m:
            continue
        w = int(m.group(1))
        if not (WORLD_LO <= w <= WORLD_HI):
            continue
        if w in by_world:                    # a duplicate would double-weight
            continue
        by_world[w] = json.load(open(f))
    rows = [by_world[w] for w in sorted(by_world)]
    return rows, set(by_world), by_world


def score(rows):
    n = len(rows)
    E = sum(r["energy_mj_total"] for r in rows) / n / 1000.0
    T = sum(r["throughput_mbps"] for r in rows) / n
    return dict(
        n=n, energy_J=E, throughput=T,
        J_per_Mbps=E / T,                    # ratio of means, never mean of ratios
        fairness=sum(r["fairness"] for r in rows) / n,
        distinct_actions=sum(r["distinct_actions"] for r in rows) / n,
        ofdma_share=sum(r["ofdma_on_share"] for r in rows) / n,
    )


def iql_reference():
    """IQL's published row, read from the comparison json rather than typed.

    Shape is {"meta":..., "rows":[17]}; the row carries J_per_Mbps (a ratio of
    means) and J_per_Mbps_per_world (50 values, ordered by world seed).
    """
    p = os.path.join(BASE, "comparison", "results", "comparison_17.json")
    if not os.path.exists(p):
        return None
    data = json.load(open(p))
    for r in data.get("rows", []):
        if str(r.get("label", "")).strip() == "IQL" and r.get("kind") == "offline":
            return r
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-partial", action="store_true",
                    help="report what exists; NEVER use for a reported number")
    a = ap.parse_args()

    per_seed, problems, pooled = {}, [], []
    by_world_all = {}                        # world -> {seed: row}
    for s in sorted(CELLS):
        d = CELLS[s]
        if not os.path.isdir(d):
            problems.append(f"seed {s}: no directory at {d}")
            continue
        if not os.path.exists(os.path.join(d, "RUN_DONE")):
            problems.append(f"seed {s}: training not finished (no RUN_DONE)")
            continue
        tag = final_tag(d)
        if tag is None:
            problems.append(f"seed {s}: no snapshots.json")
            continue
        rows, worlds, by_world = load_cell(d, tag)
        if len(worlds) != N_WORLDS:
            problems.append(f"seed {s}/{tag}: {len(worlds)} of {N_WORLDS} worlds scored")
            if not a.allow_partial:
                continue
        if not rows:
            continue
        per_seed[s] = dict(tag=tag, **score(rows))
        pooled.extend(rows)
        for w, r in by_world.items():
            by_world_all.setdefault(w, {})[s] = r

    print("=" * 72)
    print("A2C, ent_coef = 0.10 -- per training seed, final checkpoint, 50 worlds")
    print("=" * 72)
    print(f"{'seed':>5} {'tag':>9} {'n':>3} {'E (J)':>7} {'Thr':>6} "
          f"{'Fair':>6} {'J/Mb/s':>7} {'dist':>5} {'OFDMA%':>6}")
    for s, v in sorted(per_seed.items()):
        print(f"{s:>5} {v['tag']:>9} {v['n']:>3} {v['energy_J']:>7.1f} "
              f"{v['throughput']:>6.2f} {v['fairness']:>6.3f} "
              f"{v['J_per_Mbps']:>7.3f} {v['distinct_actions']:>5.2f} "
              f"{100*v['ofdma_share']:>6.1f}")

    out = dict(cells=per_seed, n_seeds=len(per_seed), problems=problems)

    if len(per_seed) >= 2:
        vals = [v["J_per_Mbps"] for v in per_seed.values()]
        agg = score(pooled)                   # pooled ratio of means, as the table does
        sd = statistics.stdev(vals)
        out["aggregate"] = dict(
            **agg,
            per_seed_J_per_Mbps=vals,
            mean_of_seed_J_per_Mbps=statistics.mean(vals),
            sd_across_seeds=sd,
            min_seed=min(vals), max_seed=max(vals),
        )
        print()
        print(f"pooled over {len(per_seed)} seeds ({agg['n']} episodes): "
              f"{agg['J_per_Mbps']:.3f} J/Mb/s "
              f"(E {agg['energy_J']:.1f} J, Thr {agg['throughput']:.2f} Mb/s, "
              f"Fair {agg['fairness']:.3f})")
        print(f"across-seed spread: {min(vals):.3f} to {max(vals):.3f}, "
              f"sd {sd:.3f}")

        iql = iql_reference()
        if iql:
            ij = float(iql["J_per_Mbps"])
            out["iql"] = dict(J_per_Mbps=ij,
                              energy_J=iql.get("energy_J"),
                              throughput_mbps=iql.get("throughput_mbps"))
            delta = 100.0 * (ij - agg["J_per_Mbps"]) / ij
            beat = sum(1 for v in vals if v < ij)
            out["aggregate"]["vs_iql_pct"] = delta
            out["aggregate"]["seeds_beating_iql"] = beat
            print()
            print(f"IQL (best offline): {ij:.3f} J/Mb/s")
            print(f"this arm is {delta:+.1f}% vs IQL "
                  f"({'better' if delta > 0 else 'worse'})")
            print(f"seeds beating IQL individually: {beat} of {len(vals)}")
            if beat != len(vals):
                print("  NOTE: not unanimous -- report the per-seed column, "
                      "not only the mean")

            # Paired per-world test, the same one the published table reports.
            # per_world[w] = mean over seeds of that seed's value in world w,
            # which is build_comparison.py's convention, and both arrays are
            # ordered by world seed so the pairing is correct.
            worlds = sorted(w for w, d_ in by_world_all.items()
                            if len(d_) == len(per_seed))
            iqlpw = iql.get("J_per_Mbps_per_world") or []
            if len(worlds) == N_WORLDS and len(iqlpw) == N_WORLDS:
                mine = []
                for w in worlds:
                    rs = list(by_world_all[w].values())
                    e = sum(r["energy_mj_total"] for r in rs) / len(rs) / 1000.0
                    t = sum(r["throughput_mbps"] for r in rs) / len(rs)
                    mine.append(e / t)
                wins = sum(1 for m, q in zip(mine, iqlpw) if m < q)
                out["aggregate"]["worlds_better_than_iql"] = wins
                out["aggregate"]["J_per_Mbps_per_world"] = mine
                line = f"better than IQL in {wins} of {N_WORLDS} worlds"
                try:
                    from scipy.stats import wilcoxon
                    st, p = wilcoxon(mine, iqlpw)
                    out["aggregate"]["wilcoxon_p"] = float(p)
                    out["aggregate"]["wilcoxon_stat"] = float(st)
                    line += f"  (Wilcoxon signed-rank, paired by world, p={p:.3g})"
                except Exception as exc:      # scipy absent or all-ties
                    out["aggregate"]["wilcoxon_p"] = None
                    line += f"  (no p-value: {exc})"
                print(line)
            else:
                print(f"per-world test skipped: {len(worlds)} complete worlds, "
                      f"{len(iqlpw)} IQL values")

    if problems:
        print()
        print("PROBLEMS:")
        for p in problems:
            print("  -", p)

    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print()
    print(f"wrote {a.out}")

    if problems and not a.allow_partial:
        print("REFUSING: at least one cell is missing or incomplete")
        return 1
    if len(per_seed) < 2:
        print("REFUSING: fewer than two complete seeds")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
