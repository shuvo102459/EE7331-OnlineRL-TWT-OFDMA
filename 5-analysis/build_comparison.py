#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # build_comparison.py
#
# **What it is:** builds the seventeen-scenario comparison into a single
# JSON file that every table and figure then reads.
#
# ## Why this file exists
#
# One origin for every number. The table script and both figure scripts
# read this file and nothing else, so a value in the report's table cannot
# disagree with the same value in its figure.
#
# It computes energy efficiency as a ratio of means -- mean energy divided
# by mean throughput -- rather than as the average of per-episode ratios.
# The two differ, and mixing them would make the rows non-comparable.
# Confidence intervals are bootstrapped over the fifty worlds.
#
# ## What it reads, and what it writes
#
# - **Reads** roughly 3,700 per-episode evaluation files, found through
#   `arms.py` and `data/baseline_map.json`.
# - **Writes** `results/comparison_17.json` -- the seventeen rows, each with
#   its means, its bootstrap interval and its full list of fifty per-world
#   values, which is what makes the paired tests downstream possible.
# - **Comes after** `verify_identity.py`.
# - **Comes before** everything that prints a number: `emit_table.py`,
#   `emit_ofdma_pairs.py`, both figure scripts, `analysis_notebook.py` and
#   `report/check_report_claims.py`. They read this file and nothing else, so a
#   value in the report's table cannot disagree with the same value in its
#   figure.
#
# The raw evaluation files are not in this repository -- they belong to the
# earlier offline study and would add gigabytes. The JSON this script produces
# *is* committed, which is why a fresh clone can still rebuild every table and
# figure in the report without them.
#
# ## How to run it
#
# ```bash
# python3 build_comparison.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
build_comparison.py -- the 17-scenario comparison, as data.

Produces ONE json that the table script and both figure scripts then read, so
a number in the paper's table and the same number in the paper's figure cannot
disagree: they have one origin.

HOW EACH ARM IS REDUCED, AND WHY

A learned arm has two nested sources of variation and they answer different
questions. Spread ACROSS training seeds says "would I get this again if I
retrained"; spread ACROSS worlds says "does this hold in a network I have not
seen". Collapsing them into one number would answer neither, so both are kept:

    per_world[w]  = mean over fits of that fit's value in world w   (50 values)
    per_fit[k]    = mean over worlds of fit k's values              (n values)

    mean          = mean of per_fit          (= mean of per_world; same number)
    ci95          = bootstrap CI over the 50 per_world values
    sd_fits       = sd of per_fit, or None for a baseline (n = 1)

ENERGY EFFICIENCY IS A RATIO OF MEANS, mean(E)/mean(T), not mean(E/T). The two
differ by Jensen's inequality -- measured here at 19.04 against 19.14 J/Mb/s on
one arm -- and the ratio of means is the quantity that answers "joules per
delivered megabit over the whole evaluation", which is what the paper claims.
The per-world ratio E_w/T_w is kept separately, because a PAIRED test needs one
value per world, and that is the only place it is used.

TESTS. Wilcoxon signed-rank on the 50 paired per-world efficiencies, against
two references: the hand-designed controller (scenario 9, the engineering
baseline anyone would actually deploy) and IQL (scenario 10, the best offline
method, which is the bar the online arm has to clear). Non-parametric because
per-world efficiency over a mixture of stationary and stepped worlds is not
plausibly normal, and paired because every arm saw the same 50 worlds -- which
verify_identity.py proves rather than assumes.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arms  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RNG = np.random.default_rng(20261130)
METRICS = ("energy_J", "throughput_mbps", "fairness", "ofdma_share",
           "delay_ms_mean", "delay_ms_p95", "delay_viol")
REF_HAND, REF_IQL = 9, 10


def boot_ci(x, n=2000):
    """95% bootstrap CI of the mean of x."""
    x = np.asarray(x, float)
    if x.size < 2:
        return [float("nan")] * 2
    idx = RNG.integers(0, x.size, size=(n, x.size))
    m = np.sort(x[idx].mean(axis=1))
    return [float(m[int(0.025 * n)]), float(m[int(0.975 * n)])]


def reduce_arm(sc):
    fits = arms.fits(sc)
    seeds = sorted(r["seed"] for r in fits[0])
    row = dict(n=sc["n"], label=sc["label"], kind=sc["kind"],
               algo=sc.get("algo"), n_fits=len(fits), n_worlds=len(seeds))

    # per-world: average across fits, keyed by seed so fits align by WORLD and
    # not by file order -- two fits list their json in the same order here, but
    # relying on that is how arms get silently misaligned.
    byseed = {m: {s: [] for s in seeds} for m in METRICS}
    per_fit = {m: [] for m in METRICS}
    for f in fits:
        d = {r["seed"]: r for r in f}
        for m in METRICS:
            v = [d[s][m] for s in seeds]
            per_fit[m].append(float(np.mean(v)))
            for s in seeds:
                byseed[m][s].append(d[s][m])

    for m in METRICS:
        pw = np.array([np.mean(byseed[m][s]) for s in seeds], float)
        row[m] = float(np.mean(per_fit[m]))
        row[m + "_per_world"] = pw.tolist()
        row[m + "_ci95"] = boot_ci(pw)
        row[m + "_sd_fits"] = (float(np.std(per_fit[m], ddof=1))
                               if len(fits) > 1 else None)

    # energy efficiency: ratio of means for the headline, per-world for tests
    E = np.array(row["energy_J_per_world"], float)
    T = np.array(row["throughput_mbps_per_world"], float)
    row["J_per_Mbps"] = float(E.mean() / T.mean())
    row["J_per_Mbps_per_world"] = (E / T).tolist()
    row["J_per_Mbps_mean_of_ratios"] = float((E / T).mean())
    # CI of the RATIO: resample worlds, recompute the ratio of means
    idx = RNG.integers(0, E.size, size=(2000, E.size))
    r = np.sort(E[idx].mean(axis=1) / T[idx].mean(axis=1))
    row["J_per_Mbps_ci95"] = [float(r[50]), float(r[1950])]
    if len(fits) > 1:
        pf = [float(np.mean([d[s]["energy_J"] for s in seeds])
                    / np.mean([d[s]["throughput_mbps"] for s in seeds]))
              for d in ({r2["seed"]: r2 for r2 in f} for f in fits)]
        row["J_per_Mbps_sd_fits"] = float(np.std(pf, ddof=1))
        row["J_per_Mbps_per_fit"] = pf
    else:
        row["J_per_Mbps_sd_fits"] = None
    return row


def main():
    rows = [reduce_arm(sc) for sc in arms.SCENARIOS]
    by_n = {r["n"]: r for r in rows}

    for r in rows:
        r["vs"] = {}
        x = np.array(r["J_per_Mbps_per_world"], float)
        for tag, ref_n in (("hand_designed", REF_HAND), ("iql", REF_IQL)):
            y = np.array(by_n[ref_n]["J_per_Mbps_per_world"], float)
            d = dict(ref=by_n[ref_n]["label"],
                     pct_change=float(100.0 * (r["J_per_Mbps"]
                                               - by_n[ref_n]["J_per_Mbps"])
                                      / by_n[ref_n]["J_per_Mbps"]),
                     better_in_worlds=int((x < y).sum()),
                     n_worlds=int(x.size))
            if r["n"] != ref_n:
                st, p = wilcoxon(x, y)
                d.update(wilcoxon_stat=float(st), p=float(p),
                         median_diff=float(np.median(x - y)))
            r["vs"][tag] = d

    os.makedirs(OUT, exist_ok=True)
    meta = dict(
        generated_by="comparison/build_comparison.py",
        n_scenarios=len(rows),
        n_worlds=arms.N_WORLDS,
        eval_seeds=[arms.EVAL_LO, arms.EVAL_HI - 1],
        num_sta=arms.NUM_STA, n_actions=arms.N_ACTIONS,
        episodes_total=sum(r["n_fits"] * r["n_worlds"] for r in rows),
        efficiency_definition="ratio of means, mean(E)/mean(throughput)",
        error_bars="95% bootstrap CI over the 50 evaluation worlds, "
                   "2000 resamples",
        test="Wilcoxon signed-rank on per-world J/Mb/s, paired by world",
        reward="Eq. (1) for every learned row")
    p = os.path.join(OUT, "comparison_17.json")
    json.dump(dict(meta=meta, rows=rows), open(p, "w"), indent=1)

    print(f"{meta['episodes_total']} episodes over {len(rows)} scenarios "
          f"-> {os.path.relpath(p)}\n")
    hdr = (f"{'#':>3} {'scenario':30} {'kind':9} {'n':>3} {'E(J)':>7} "
           f"{'Tput':>6} {'J/Mb/s':>7} {'Fair':>6} {'OFDMA':>6}")
    print(hdr); print("-" * len(hdr))
    for r in sorted(rows, key=lambda z: z["J_per_Mbps"]):
        print(f"{r['n']:>3} {r['label'][:30]:30} {r['kind']:9} "
              f"{r['n_fits']:>3} {r['energy_J']:7.1f} "
              f"{r['throughput_mbps']:6.2f} {r['J_per_Mbps']:7.2f} "
              f"{r['fairness']:6.3f} {100 * r['ofdma_share']:5.1f}%")


if __name__ == "__main__":
    main()
