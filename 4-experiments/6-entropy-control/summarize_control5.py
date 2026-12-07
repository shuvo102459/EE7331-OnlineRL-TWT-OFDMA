#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # summarize_control5.py
#
# **What it is:** summarises the control arm per seed and per budget, in
# the shape the report's entropy table needs.
#
# ## Why this file exists
#
# Produces the left-hand column of that table: three budgets, each with a
# score and a count of how many seeds beat the offline method.
#
# It reports the per-seed values alongside the pooled mean because this arm
# is the clearest case of a bimodal result -- three seeds never move and
# two jump the whole gap, so the mean describes nothing that actually
# happened.
#
# ## What it reads, and what it writes
#
# - **Reads** each cell's `snapshots.json` and evaluations, reusing
#   `summarize_seeds5.py`'s loader, and `comparison_17.json` for the
#   references.
# - **Writes** `results/control5_summary.json`, temp file then rename.
#
# Because it shares the loader with the treatment arm, control and treatment
# are scored identically by construction rather than by inspection.
#
# ## How to run it
#
# ```bash
# python3 summarize_control5.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
summarize_control5.py -- the control arm, scored exactly as the treatment was.

It imports `score`, `load_cell` and `iql_reference` from seeds5/summarize_seeds5
for the same reason seeds5/summarize_extra.py does: the control's numbers go in
the same table as the treatment's, so the efficiency definition (ratio of means,
mean(E)/mean(T)), the world ordering (sorted by world seed) and the IQL row
(read out of comparison_17.json, never typed) must be identical by construction
rather than by intention.

Prints the full dose-response, treatment beside control, at all three budgets.

Refuses (exit 1) unless every cell has exactly 50 distinct worlds.
"""
import argparse
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASE, "seeds5"))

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

from summarize_seeds5 import (            # noqa: E402  (path set above)
    N_WORLDS, load_cell, score, iql_reference,
)

SEEDS = [42, 43, 44, 45, 46]
# tag -> label. The final tag differs per cell (it lands on an episode
# boundary), so it is resolved per directory, never hard-coded.
BUDGETS = [("ck03328", "3,328 (1x, matched)"),
           ("ck06656", "6,656 (2x)"),
           ("FINAL",   "13,312 (4x)")]


def cell_dir(arm, seed):
    """Seed 42 of both arms lives under budget/ (the finished 4x run)."""
    if seed == 42:
        return os.path.join(BASE, "budget", "results", "runs", f"a2c_{arm}_s42")
    if arm == "ent001":
        return os.path.join(HERE, "results", "runs", f"a2c_ent001_s{seed}")
    return os.path.join(BASE, "seeds5", "results", "runs", f"a2c_ent010_s{seed}")


def final_tag_of(d):
    p = os.path.join(d, "snapshots.json")
    if not os.path.exists(p):
        return None
    snaps = json.load(open(p))
    for s in snaps:
        if s.get("why") == "final":
            return s["tag"]
    return snaps[-1]["tag"] if snaps else None


def cell(arm, tag, problems):
    """One (arm, budget) cell pooled over whichever seeds are complete."""
    per_seed, pooled = {}, []
    for s in SEEDS:
        d = cell_dir(arm, s)
        if not os.path.isdir(d):
            problems.append(f"{arm}/{tag}/seed {s}: no directory at {d}")
            continue
        t = final_tag_of(d) if tag == "FINAL" else tag
        if t is None:
            problems.append(f"{arm}/{tag}/seed {s}: no snapshots.json")
            continue
        rows, worlds, _ = load_cell(d, t)
        if len(worlds) != N_WORLDS:
            problems.append(
                f"{arm}/{t}/seed {s}: {len(worlds)} of {N_WORLDS} worlds scored")
            continue
        per_seed[s] = dict(tag=t, **score(rows))
        pooled.extend(rows)
    if not per_seed:
        return None
    vals = [v["J_per_Mbps"] for v in per_seed.values()]
    return dict(
        cells=per_seed, n_seeds=len(per_seed), pooled=score(pooled),
        per_seed_J_per_Mbps=vals,
        sd_across_seeds=statistics.stdev(vals) if len(vals) > 1 else None,
        min_seed=min(vals), max_seed=max(vals),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    iql = iql_reference()
    ij = float(iql["J_per_Mbps"]) if iql else None
    problems = []
    out = {"iql_J_per_Mbps": ij, "arms": {}, "problems": problems}

    for arm in ("ent001", "ent010"):
        out["arms"][arm] = {}
        for tag, label in BUDGETS:
            c = cell(arm, tag, problems)
            if c is None:
                continue
            if ij is not None:
                c["vs_iql_pct"] = 100.0 * (ij - c["pooled"]["J_per_Mbps"]) / ij
                c["seeds_beating_iql"] = sum(
                    1 for v in c["per_seed_J_per_Mbps"] if v < ij)
            c["label"] = label
            out["arms"][arm][tag] = c

    print("=" * 78)
    print("DOSE-RESPONSE: A2C online, J/Mb/s (lower is better), 50 worlds/cell")
    print(f"IQL, the best offline method: {ij:.3f}" if ij else "IQL: unavailable")
    print("=" * 78)
    hdr = f"{'budget':>22} | {'ent 0.01 (control)':>26} | {'ent 0.10 (treatment)':>26}"
    print(hdr)
    print("-" * len(hdr))
    for tag, label in BUDGETS:
        line = f"{label:>22} |"
        for arm in ("ent001", "ent010"):
            c = out["arms"].get(arm, {}).get(tag)
            if not c:
                line += f" {'(not run)':>26} |"
                continue
            beat = c.get("seeds_beating_iql", "?")
            line += (f" {c['pooled']['J_per_Mbps']:>8.3f}  "
                     f"{c['n_seeds']}sd  {beat}/{c['n_seeds']} beat |")
        print(line)
    print()
    print("each cell: pooled J/Mb/s, number of seeds, seeds individually below IQL")
    print()

    for arm in ("ent001", "ent010"):
        for tag, label in BUDGETS:
            c = out["arms"].get(arm, {}).get(tag)
            if not c:
                continue
            sd = c["sd_across_seeds"]
            print(f"{arm} @ {label:<22} pooled {c['pooled']['J_per_Mbps']:.3f}  "
                  f"spread {c['min_seed']:.3f}-{c['max_seed']:.3f}  "
                  + (f"sd {sd:.3f}  " if sd else "sd n/a  ")
                  + f"seeds {sorted(c['cells'])}")
    print()

    if problems:
        print("PROBLEMS -- these numbers are NOT reportable:")
        for p in problems:
            print("  " + p)

    with open(a.out + ".tmp", "w") as fh:
        json.dump(out, fh, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
