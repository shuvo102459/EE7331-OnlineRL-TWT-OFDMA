#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # aggregate_all.py
#
# **What it is:** builds the wide table: nine baselines plus five offline
# and three online methods across all four rewards.
#
# ## Why this file exists
#
# The full 41-row picture, of which the report prints the Equation (1)
# column. It reports energy, throughput and fairness for every arm on the
# same fifty paired worlds, with interquartile means and stratified
# bootstrap intervals for energy.
#
# It is strictly read-only with respect to the offline project: it reads
# those results where they sit and never writes back into them.
#
# ## What it reads, and what it writes
#
# - **Reads** `data/baseline_map.json` and the per-episode evaluations of every
#   arm across all four reward variants -- the offline fits, the preset runs and
#   the online runs.
# - **Writes** the wide table to whatever `--out` names, and prints the same
#   rows to the terminal with a warning beside any arm whose energy looks wrong.
# - **Relation to `build_comparison.py`:** that script builds the seventeen rows
#   the *report* prints, under one reward. This one is broader and looser -- all
#   four rewards, 41 rows -- and feeds the extended version rather than the
#   eight-page paper.
#
# ## How to run it
#
# ```bash
# python3 aggregate_all.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
aggregate_all.py -- one table: 9 baselines + 5 offline x 4 rewards + 3 online x 4 rewards.

Reports energy (J), throughput (Mb/s) and fairness for every arm, on the same 50
paired evaluation seeds, plus IQM and stratified-bootstrap CIs for energy.

READ-ONLY with respect to everything outside this folder. Every offline and
baseline number is re-derived from json already on disk -- nothing is re-run,
which is what makes adding the fairness column free.

THREE THINGS THAT WOULD SILENTLY CORRUPT THIS TABLE IF GOT WRONG:

1. **The preset comes from the DIRECTORY, never the filename.** Every checkpoint
   in presets10/ is named `..._balanced_...` whatever preset it was trained
   under -- a known cosmetic defect of the offline pipeline. Parsing the reward
   out of the filename would label all 15 preset arms "balanced".

2. **Aggregation order is fits-within-seed, then seeds.** The published Table II
   convention is "mean over runs averages the ten fits per seed". Pooling all
   (fit, seed) records in one flat mean is a different estimator and does not
   reproduce the published figures.

3. **The bootstrap is STRATIFIED BY EVALUATION SEED.** Agarwal et al. (2021)
   show percentile CIs need ~N=10 runs and that at N=3 they underestimate the
   true 95% CI. The online arms have only 3 training seeds, so resampling runs
   alone would be badly conditioned. Resampling (training fit, evaluation seed)
   pairs within each seed stratum uses all 50 x n_fits records, with the 50
   paired seeds playing the role of Agarwal's tasks. The honest statement in the
   paper remains "3 training runs", not "150 samples".
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TWT = os.path.abspath(os.path.join(HERE, "..", ".."))
ONLINE = os.path.abspath(os.path.join(HERE, ".."))

ALGO_LABEL = {"iql": "IQL", "dueling": "Dueling+CQL", "dqn": "DQN+CQL",
              "ddqn": "DDQN", "bc": "BC",
              "ppo": "PPO", "a2c": "A2C"}
# THE ONLINE ARM NEEDS ITS OWN LABELS. "dqn" means two different algorithms in
# this table: offline it is DQN with a CQL conservatism penalty, online it is
# plain SB3 DQN -- CQL is an offline-RL regulariser and is not used online.
# Sharing ALGO_LABEL printed the online row as "DQN+CQL (online)", which claims
# an algorithm that was never run. Numbers were unaffected; the label was wrong.
ONLINE_LABEL = {"ppo": "PPO", "a2c": "A2C", "dqn": "DQN"}
REWARDS = ("eq1", "balanced", "energy", "throughput")
METRICS = ("energy_J", "throughput_mbps", "fairness")


def load_dir(d):
    """Every json directly under d, as records with the three metrics."""
    out = []
    for f in glob.glob(os.path.join(d, "*.json")):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if not isinstance(r, dict) or "energy_mj_total" not in r:
            continue
        out.append(dict(seed=int(r.get("seed", -1)),
                        energy_J=float(r["energy_mj_total"]) / 1000.0,
                        throughput_mbps=float(r.get("throughput_mbps", np.nan)),
                        fairness=float(r.get("fairness", np.nan)),
                        ofdma=float(r.get("ofdma_on_share", np.nan))))
    return out


def per_seed_means(records_by_fit):
    """{metric: array over seeds} after averaging fits WITHIN each seed."""
    seeds = sorted({r["seed"] for recs in records_by_fit for r in recs})
    out = {m: [] for m in METRICS}
    out["ofdma"] = []
    for s in seeds:
        for m in list(out):
            vals = [r[m] for recs in records_by_fit for r in recs
                    if r["seed"] == s and not np.isnan(r[m])]
            out[m].append(np.mean(vals) if vals else np.nan)
    return {m: np.asarray(v, float) for m, v in out.items()}, seeds


def iqm(x):
    x = np.sort(np.asarray(x, float))
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan
    k = int(np.floor(x.size * 0.25))
    core = x[k:x.size - k] if x.size - 2 * k > 0 else x
    return float(core.mean())


def strat_bootstrap_ci(records_by_fit, metric="energy_J", B=2000, seed=0):
    """Percentile CI for the IQM, resampling (fit, seed) pairs within seed strata."""
    rng = np.random.default_rng(seed)
    by_seed = {}
    for fi, recs in enumerate(records_by_fit):
        for r in recs:
            if not np.isnan(r[metric]):
                by_seed.setdefault(r["seed"], []).append(r[metric])
    seeds = sorted(by_seed)
    if not seeds:
        return (np.nan, np.nan)
    # A single-fit arm (every baseline) has exactly ONE record per seed stratum,
    # so resampling WITHIN strata cannot vary anything and the CI collapses to a
    # point -- observed as [442.1,442.1]. A zero-width interval is worse than no
    # interval: it reads as infinite precision. With one record per stratum the
    # only resamplable unit is the seed itself, so fall back to a plain
    # percentile bootstrap over seeds.
    one_per_stratum = all(len(v) == 1 for v in by_seed.values())
    stats = []
    for _ in range(B):
        if one_per_stratum:
            drawn = rng.choice(seeds, size=len(seeds), replace=True)
            per = [by_seed[s][0] for s in drawn]
        else:
            per = [rng.choice(by_seed[s], size=len(by_seed[s]),
                              replace=True).mean() for s in seeds]
        stats.append(iqm(per))
    return (float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5)))


def arm(label, records_by_fit, kind, reward=None, ref=None):
    if not any(records_by_fit):
        return None
    pm, seeds = per_seed_means(records_by_fit)
    lo, hi = strat_bootstrap_ci(records_by_fit)
    n_fits = len([r for r in records_by_fit if r])
    row = dict(label=label, kind=kind, reward=reward,
               n_fits=n_fits, n_seeds=len(seeds),
               energy_J=float(np.nanmean(pm["energy_J"])),
               energy_sd_over_fits=None,
               energy_iqm=iqm(pm["energy_J"]),
               energy_ci95=[lo, hi],
               throughput_mbps=float(np.nanmean(pm["throughput_mbps"])),
               fairness=float(np.nanmean(pm["fairness"])),
               ofdma_share=float(np.nanmean(pm["ofdma"])))
    if n_fits > 1:
        fit_means = [np.nanmean([r["energy_J"] for r in recs])
                     for recs in records_by_fit if recs]
        row["energy_sd_over_fits"] = float(np.std(fit_means, ddof=1))
        row["fits_beating_ref"] = (
            int(sum(1 for m in fit_means if ref is not None and m < ref))
            if ref else None)
    if ref:
        row["delta_vs_ref_pct"] = 100.0 * (row["energy_J"] - ref) / ref
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ONLINE, "results", "tables",
                                                  "table_all.json"))
    ap.add_argument("--online-runs", default=os.path.join(ONLINE, "results", "runs"))
    ap.add_argument("--hold-tag", default="h1")
    ap.add_argument("--seeds", default="",
                    help="space-separated training seeds for the online "
                         "rows. Empty means every cell on disk, which is "
                         "right for a one-off table and WRONG for a "
                         "phase's table -- see the online loop below.")
    a = ap.parse_args()

    cfg = json.load(open(os.path.join(ONLINE, "data", "baseline_map.json")))
    rows = []

    # ---------------------------------------------------------- baselines
    ref = None
    for b in cfg["baselines"]:
        recs = load_dir(os.path.join(TWT, b["dir"]))
        r = arm(b["label"], [recs], "baseline")
        if r:
            r["published_E_J"] = b["E_J"]
            r["matches_published"] = abs(r["energy_J"] - b["E_J"]) < 1.0
            rows.append(r)
            if b.get("reference"):
                ref = r["energy_J"]
    if ref is None:
        sys.exit("reference arm (hand-designed free choice) not found")
    print(f"reference: hand-designed free choice = {ref:.2f} J\n")

    # ------------------------------------------- offline, Eq.(1) (matched)
    mroot = os.path.join(TWT, cfg["offline"]["eq1"])
    for algo in ("iql", "dueling", "dqn", "ddqn", "bc"):
        fits = [load_dir(d) for d in sorted(glob.glob(os.path.join(mroot, f"s*_{algo}")))]
        r = arm(f"{ALGO_LABEL[algo]} (offline)", fits, "offline", "eq1", ref)
        if r:
            rows.append(r)

    # ----------------------------------------------- offline, 3 presets
    proot = os.path.join(TWT, cfg["offline"]["presets_dir"])
    for preset in ("balanced", "energy", "throughput"):
        for algo in ("iql", "dueling", "dqn", "ddqn", "bc"):
            fits = [load_dir(d) for d in
                    sorted(glob.glob(os.path.join(proot, preset, f"s*_{algo}")))]
            r = arm(f"{ALGO_LABEL[algo]} (offline)", fits, "offline", preset, ref)
            if r:
                rows.append(r)

    # ------------------------------------------------------------ online
    # A PHASE'S TABLE MUST CARRY ONLY THAT PHASE'S SEEDS. The glob below takes
    # every cell on disk, so once the 5-seed phase has been trained, re-running
    # the 3-seed phase aggregates 5 fits per row and writes them to a file named
    # ..._s3_.... Nothing downstream can tell: the row label, the cell count and
    # the episode count all look healthy. Only the ATTRIBUTION gate catches it,
    # by comparing n_fits against the seed list the phase promised -- and it can
    # only catch it, never prevent it. This filter is the prevention.
    want_seeds = set(a.seeds.split())
    for algo in ("ppo", "a2c", "dqn"):
        for reward in REWARDS:
            fits = []
            for d in sorted(glob.glob(os.path.join(a.online_runs,
                                                   f"{algo}_{reward}_s*"))):
                if want_seeds and \
                        os.path.basename(d).rsplit("_s", 1)[-1] not in want_seeds:
                    continue
                # evaluation json are named eval_<tag>_s<seed>.json in the run dir
                recs = []
                for f in glob.glob(os.path.join(d, f"eval_{a.hold_tag}_s*.json")):
                    try:
                        x = json.load(open(f))
                    except Exception:
                        continue
                    recs.append(dict(seed=int(x.get("seed", -1)),
                                     energy_J=float(x["energy_mj_total"]) / 1000.0,
                                     throughput_mbps=float(x.get("throughput_mbps", np.nan)),
                                     fairness=float(x.get("fairness", np.nan)),
                                     ofdma=float(x.get("ofdma_on_share", np.nan))))
                if recs:
                    fits.append(recs)
            r = arm(f"{ONLINE_LABEL[algo]} (online)", fits, "online", reward, ref)
            if r:
                rows.append(r)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump({"reference_E_J": ref, "hold_tag": a.hold_tag, "rows": rows},
                  fh, indent=2)

    # ------------------------------------------------------------- print
    hdr = (f"{'arm':30s} {'reward':11s} {'fits':>4s} {'E (J)':>8s} "
           f"{'IQM':>8s} {'95% CI':>17s} {'tput':>6s} {'fair':>6s} "
           f"{'OFDMA':>6s} {'vs ref':>8s}")
    print(hdr); print("-" * len(hdr))
    for r in rows:
        ci = r["energy_ci95"]
        ci_s = f"[{ci[0]:.1f},{ci[1]:.1f}]" if not np.isnan(ci[0]) else "-"
        d = r.get("delta_vs_ref_pct")
        print(f"{r['label']:30s} {str(r['reward'] or '-'):11s} {r['n_fits']:4d} "
              f"{r['energy_J']:8.1f} {r['energy_iqm']:8.1f} {ci_s:>17s} "
              f"{r['throughput_mbps']:6.2f} {r['fairness']:6.3f} "
              f"{r['ofdma_share']*100:5.1f}% "
              f"{(f'{d:+.1f}%' if d is not None else '-'):>8s}")
        if r["kind"] == "baseline" and not r.get("matches_published", True):
            print(f"  ** WARNING: {r['label']} is {r['energy_J']:.1f} J but "
                  f"Table I publishes {r['published_E_J']} J")
    print(f"\n-> {os.path.abspath(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
