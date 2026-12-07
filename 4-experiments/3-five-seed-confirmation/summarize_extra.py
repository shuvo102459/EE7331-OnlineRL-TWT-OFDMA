#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # summarize_extra.py
#
# **What it is:** summarises the extra checkpoint sets scored by
# `eval_extra.sh`.
#
# ## Why this file exists
#
# Produces the intermediate budget rows of the report's entropy table, in
# the same format as the main summary so the two can be read together.
#
# ## What it reads, and what it writes
#
# - **Reads** the extra cells' evaluations, reusing `summarize_seeds5.py`'s
#   loader, and `comparison_17.json` for the reference values.
# - **Writes** `results/extra_summary.json`, via a temp file and a rename.
#
# The reference numbers come out of `comparison_17.json` rather than being
# typed, so this summary cannot drift from the report's main table.
#
# ## How to run it
#
# ```bash
# python3 summarize_extra.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
summarize_extra.py -- score the two checkpoint sets eval_extra.sh filled in.

WHY IT IMPORTS summarize_seeds5 INSTEAD OF RE-IMPLEMENTING. Every number here
has to sit in the same table as the final-checkpoint numbers, so it must use
the SAME efficiency definition (ratio of means, mean(E)/mean(T), never a mean
of ratios), the SAME world ordering (sorted by world seed, or a paired test is
silently mis-aligned), the SAME duplicate handling and the SAME IQL row read
out of comparison_17.json rather than typed. Importing `score`, `load_cell`
and `iql_reference` makes that identity structural rather than a promise.

WHAT IT ADDS. Two cells of the 2x2 that the main run could not produce:

  ck03328 -- the MATCHED budget (3,328 decisions) at ent_coef = 0.10. This is
    the cell that carries the claim "raised exploration alone does nothing".
    It was one seed; with s43-46 scored it is five.
  ck06656 -- the mid-training point, which stage 2 skipped for s43/44/45
    because the trainer rewrites snapshots.json on resume.

Seed 42 is read from budget/results (the finished 4x arm, read-only).

Refuses (exit 1) unless every cell has exactly 50 distinct worlds, for the
same reason summarize_seeds5.py does: a partly-evaluated cell reports a biased
mean and looks completely normal doing it.
"""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from summarize_seeds5 import (            # noqa: E402  (path set above)
    N_WORLDS, load_cell, score, iql_reference,
)

RUNS = os.path.join(HERE, "results", "runs")
S42 = os.path.join(BASE, "budget", "results", "runs", "a2c_ent010_s42")

# tag -> what it is, and where each seed's episodes live
GROUPS = [
    ("ck03328", "matched budget (3,328 decisions), ent_coef 0.10"),
    ("ck06656", "mid-training (6,656 decisions), ent_coef 0.10"),
]
SEEDS = [42, 43, 44, 45, 46]


def cell_dir(seed):
    return S42 if seed == 42 else os.path.join(RUNS, f"a2c_ent010_s{seed}")


def main():
    out = {"groups": {}, "problems": []}
    iql = iql_reference()
    ij = float(iql["J_per_Mbps"]) if iql else None

    for tag, what in GROUPS:
        per_seed, pooled = {}, []
        for s in SEEDS:
            d = cell_dir(s)
            rows, worlds, _ = load_cell(d, tag)
            if len(worlds) != N_WORLDS:
                out["problems"].append(
                    f"{tag}/seed {s}: {len(worlds)} of {N_WORLDS} worlds scored")
                continue
            per_seed[s] = score(rows)
            pooled.extend(rows)

        if not per_seed:
            continue
        agg = score(pooled)
        vals = [v["J_per_Mbps"] for v in per_seed.values()]
        g = {
            "what": what,
            "cells": per_seed,
            "n_seeds": len(per_seed),
            "pooled": agg,
            "per_seed_J_per_Mbps": vals,
            "mean_of_seed_J_per_Mbps": statistics.mean(vals),
            "sd_across_seeds": statistics.stdev(vals) if len(vals) > 1 else None,
            "min_seed": min(vals), "max_seed": max(vals),
        }
        if ij is not None:
            g["iql_J_per_Mbps"] = ij
            g["vs_iql_pct"] = 100.0 * (ij - agg["J_per_Mbps"]) / ij
            g["seeds_beating_iql"] = sum(1 for v in vals if v < ij)
        out["groups"][tag] = g

        print("=" * 74)
        print(f"{tag} -- {what}")
        print("=" * 74)
        print(f"{'seed':>5} {'n':>3} {'E (J)':>7} {'Thr':>6} {'Fair':>6} "
              f"{'J/Mb/s':>7} {'dist':>5} {'OFDMA%':>6}")
        for s, v in sorted(per_seed.items()):
            print(f"{s:>5} {v['n']:>3} {v['energy_J']:>7.1f} "
                  f"{v['throughput']:>6.2f} {v['fairness']:>6.3f} "
                  f"{v['J_per_Mbps']:>7.3f} {v['distinct_actions']:>5.2f} "
                  f"{100*v['ofdma_share']:>6.1f}")
        print()
        print(f"pooled over {len(per_seed)} seeds ({agg['n']} episodes): "
              f"{agg['J_per_Mbps']:.3f} J/Mb/s")
        print(f"across-seed spread: {min(vals):.3f} to {max(vals):.3f}"
              + (f", sd {g['sd_across_seeds']:.3f}" if g["sd_across_seeds"] else ""))
        if ij is not None:
            print(f"IQL (best offline): {ij:.3f} J/Mb/s  -->  this cell is "
                  f"{g['vs_iql_pct']:+.1f}% vs IQL "
                  f"({'better' if g['vs_iql_pct'] > 0 else 'worse'})")
            print(f"seeds beating IQL individually: {g['seeds_beating_iql']} "
                  f"of {len(vals)}")
        print()

    if out["problems"]:
        print("PROBLEMS -- these numbers are NOT reportable:")
        for p in out["problems"]:
            print("  " + p)

    dst = os.path.join(HERE, "results", "extra_summary.json")
    with open(dst + ".tmp", "w") as fh:
        json.dump(out, fh, indent=1)
    os.replace(dst + ".tmp", dst)
    print(f"wrote {dst}")
    return 1 if out["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
