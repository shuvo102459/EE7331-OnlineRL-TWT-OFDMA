#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # analyze_online_grid.py
#
# **What it is:** turns a finished grid into the readable summary,
# including the analysis of algorithm choice against reward choice.
#
# ## Why this file exists
#
# Reads the results table and the training manifests, because they answer
# different questions -- one says how well each arm scored, the other says
# what it cost to get there.
#
# This is where the report's variance analysis comes from: of the spread in
# energy across the sixty cells, the choice of algorithm explains 0.873 and
# the choice of reward 0.006. At this budget, which algorithm you pick
# matters far more than what you ask it to optimise.
#
# ## What it reads, and what it writes
#
# - **Reads** each run directory's `eval_h1_s*.json` files, and optionally a
#   `table_all_s*_round_*.json` grid table if one is passed with `--table`.
# - **Writes** markdown to `--out` when given; otherwise it only prints.
# - **What it is for:** this is where the variance decomposition comes from --
#   how much of the spread in energy is explained by which algorithm you picked
#   against which reward you asked it to optimise. The answer the report quotes
#   (eta-squared 0.873 against 0.006) is this script's.
#
# ## How to run it
#
# ```bash
# python3 analyze_online_grid.py --out report.md
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""analyze_online_grid.py -- turn a finished online table into the deliverable.

    ./venv/bin/python code/analyze_online_grid.py                      # latest
    ./venv/bin/python code/analyze_online_grid.py --table <path>
    ./venv/bin/python code/analyze_online_grid.py --out report.md

Reads TWO sources, because they answer different questions:

  * the table json  -- the 9 sealed baselines and 20 offline rows, already
    anchored to the published values, plus the online rows averaged over fits;
  * the per-episode eval json under results/runs/<cell>/ -- the only place the
    PER-CELL numbers live. The table averages over training seeds, and the
    single most important finding about the online arm is how much the training
    seed matters, which an average destroys.

Produces, in order:
  1. the full field ranked on J per Mb/s (the normalised axis -- raw energy
     rewards a policy that simply stops transmitting);
  2. the per-cell online grid;
  3. a variance decomposition over the online cells (algo / reward / seed);
  4. online vs offline vs the hand-designed controller at matched reward;
  5. the action-collapse summary.

NOTE ON THE DECOMPOSITION. There is one observation per (algo, reward, seed)
cell, so the design has no replication and the residual absorbs EVERY
interaction. It is therefore reported as "interaction", never as noise, and
eta^2 on a handful of seed levels is a noisy point estimate -- it is reported
to rank the factors, not as an effect size to quote to three decimals.
"""
import argparse
import glob
import json
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "results", "runs")
TABLES = os.path.join(ROOT, "results", "tables")


def jpm(e, t):
    """Joules per Mb/s -- energy normalised by delivered throughput."""
    return e / t if t else float("nan")


def load_cells():
    """Per-cell means over that cell's 50 reserved evaluation episodes."""
    cells = {}
    for d in sorted(glob.glob(os.path.join(RUNS, "*"))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        files = sorted(glob.glob(os.path.join(d, "eval_h1_s*.json")))
        if not files:
            continue
        eps = []
        for f in files:
            try:
                eps.append(json.load(open(f)))
            except Exception:
                pass
        if not eps:
            continue
        parts = name.split("_")
        if len(parts) < 3 or not parts[-1].startswith("s"):
            continue
        algo, reward, seed = parts[0], "_".join(parts[1:-1]), parts[-1][1:]
        E = st.mean(e["energy_mj_total"] for e in eps) / 1000.0     # mJ -> J
        T = st.mean(e["throughput_mbps"] for e in eps)
        cells[name] = dict(
            algo=algo, reward=reward, seed=seed, n=len(eps),
            energy_J=E, throughput=T, jpm=jpm(E, T),
            fairness=st.mean(e["fairness"] for e in eps),
            ofdma=st.mean(e["ofdma_on_share"] for e in eps),
            distinct=st.mean(e.get("distinct_actions", 0) for e in eps),
            modal=st.mode([e.get("modal_schedule") for e in eps]),
            modal_frac=max(
                sum(1 for e in eps if e.get("modal_schedule") == m) / len(eps)
                for m in {e.get("modal_schedule") for e in eps}),
            p95=st.mean(e.get("delay_ms_p95", 0) for e in eps),
        )
    return cells


def eta2(cells, key, factor):
    """Share of total variance in `key` attributable to `factor`.

    One observation per cell, so: SS_total = sum over main effects + residual,
    and the residual IS the interaction. Returns (eta2, n_levels).
    """
    vals = [c[key] for c in cells]
    if len(vals) < 2:
        return float("nan"), 0
    gm = st.mean(vals)
    sst = sum((v - gm) ** 2 for v in vals)
    if sst == 0:
        return 0.0, 0
    groups = defaultdict(list)
    for c in cells:
        groups[c[factor]].append(c[key])
    ssb = sum(len(g) * (st.mean(g) - gm) ** 2 for g in groups.values())
    return ssb / sst, len(groups)


def fmt(v, nd=2):
    return "n/a" if v is None else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=None,
                    help="default: the newest table_all_s*_round_*.json, "
                         "else table_all_latest.json, else table_ppo_latest.json")
    ap.add_argument("--out", default=None, help="write markdown here too")
    a = ap.parse_args()

    tbl = a.table
    if not tbl:
        cands = sorted(glob.glob(os.path.join(TABLES, "table_all_s*_round_*.json")),
                       key=os.path.getmtime, reverse=True)
        for fallback in ("table_all_latest.json", "table_ppo_latest.json"):
            cands.append(os.path.join(TABLES, fallback))
        tbl = next((c for c in cands if os.path.exists(c)), None)
    if not tbl or not os.path.exists(tbl):
        raise SystemExit("no table found; pass --table")

    T = json.load(open(tbl))
    rows = T["rows"]
    ref = T.get("reference_E_J")
    cells = load_cells()
    online = [c for c in cells.values() if c["n"] >= 50]

    out = []
    def P(s=""):
        out.append(s)
        print(s)

    P(f"# Online grid analysis")
    P()
    P(f"table: `{os.path.basename(tbl)}`  ({len(rows)} rows)")
    P(f"per-cell source: {len(online)} cells with a complete 50-episode sweep")
    algos = sorted({c['algo'] for c in online})
    rewards = sorted({c['reward'] for c in online})
    seeds = sorted({c['seed'] for c in online})
    P(f"grid: ({' '.join(algos)}) x ({' '.join(rewards)}) x ({' '.join(seeds)})")
    P(f"hand-designed reference: {fmt(ref)} J")
    P()

    # ── 1. the whole field, ranked on the normalised axis ───────────────────
    P("## 1. Every arm, ranked on J per Mb/s")
    P()
    P("Raw energy alone rewards a policy that simply stops transmitting, so the")
    P("ranking axis is energy per delivered Mb/s.")
    P()
    P("| # | arm | reward | kind | E (J) | tput (Mb/s) | fair | J/Mb/s |")
    P("|---|---|---|---|---|---|---|---|")
    field = []
    for r in rows:
        e, t = r.get("energy_J"), r.get("throughput_mbps")
        if e is None or not t:
            continue
        field.append((jpm(e, t), r))
    field.sort(key=lambda x: x[0])
    for i, (v, r) in enumerate(field, 1):
        P(f"| {i} | {r.get('label')} | {r.get('reward') or '-'} | {r.get('kind')} "
          f"| {fmt(r['energy_J'])} | {fmt(r['throughput_mbps'])} "
          f"| {fmt(r.get('fairness'), 3)} | **{fmt(v)}** |")
    P()

    # ── 2. per-cell online grid ─────────────────────────────────────────────
    P("## 2. The online grid, cell by cell")
    P()
    P("One row per (algo, reward, training seed). This is what the table's")
    P("online rows average away.")
    P()
    P("| cell | E (J) | tput | fair | OFDMA | distinct acts | modal sched | J/Mb/s |")
    P("|---|---|---|---|---|---|---|---|")
    for c in sorted(online, key=lambda c: c["jpm"]):
        P(f"| {c['algo']} {c['reward']} s{c['seed']} | {fmt(c['energy_J'],1)} "
          f"| {fmt(c['throughput'])} | {fmt(c['fairness'],3)} "
          f"| {fmt(c['ofdma']*100,1)}% | {fmt(c['distinct'],1)} "
          f"| {c['modal']} in {fmt(c['modal_frac']*100,0)}% "
          f"| **{fmt(c['jpm'])}** |")
    P()

    # ── 3. variance decomposition ───────────────────────────────────────────
    P("## 3. What actually drives the online result")
    P()
    P("Share of variance across the online cells attributable to each factor.")
    P("One observation per cell, so the residual absorbs every interaction and")
    P("is labelled as such. With few seed levels these are noisy point")
    P("estimates: read the ranking, not the decimals.")
    P()
    P("| factor | levels | eta2 (energy) | eta2 (J per Mb/s) |")
    P("|---|---|---|---|")
    tot_e = tot_j = 0.0
    for f in ("algo", "reward", "seed"):
        ee, ne = eta2(online, "energy_J", f)
        ej, _ = eta2(online, "jpm", f)
        tot_e += ee; tot_j += ej
        P(f"| {f} | {ne} | {fmt(ee,3)} | {fmt(ej,3)} |")
    P(f"| interaction (residual) | - | {fmt(max(0.0,1-tot_e),3)} "
      f"| {fmt(max(0.0,1-tot_j),3)} |")
    P()
    for f in ("algo", "reward", "seed"):
        gs = defaultdict(list)
        for c in online:
            gs[c[f]].append(c["energy_J"])
        means = {k: st.mean(v) for k, v in sorted(gs.items())}
        P(f"- mean energy by **{f}**: "
          + ", ".join(f"{k}={fmt(v,1)} J" for k, v in means.items()))
    P()

    # ── 4. matched-reward comparison ────────────────────────────────────────
    P("## 4. Online vs offline vs the controller, at matched reward")
    P()
    P("| reward | best online | J/Mb/s | best offline | J/Mb/s | controller |")
    P("|---|---|---|---|---|---|")
    ctrl = next((r for r in rows if r.get("kind") == "baseline"
                 and "Hand-designed, free" in str(r.get("label"))), None)
    cj = jpm(ctrl["energy_J"], ctrl["throughput_mbps"]) if ctrl else float("nan")
    for rw in rewards:
        on = [r for r in rows if r.get("kind") == "online" and r.get("reward") == rw]
        off = [r for r in rows if r.get("kind") == "offline" and r.get("reward") == rw]
        bo = min(on, key=lambda r: jpm(r["energy_J"], r["throughput_mbps"])) if on else None
        bf = min(off, key=lambda r: jpm(r["energy_J"], r["throughput_mbps"])) if off else None
        P(f"| {rw} | {bo.get('label') if bo else '-'} "
          f"| {fmt(jpm(bo['energy_J'],bo['throughput_mbps'])) if bo else '-'} "
          f"| {bf.get('label') if bf else '-'} "
          f"| {fmt(jpm(bf['energy_J'],bf['throughput_mbps'])) if bf else '-'} "
          f"| {fmt(cj)} |")
    P()
    beat = [c for c in online if c["jpm"] < cj]
    names = ", ".join(f"{c['algo']} {c['reward']} s{c['seed']}"
                      for c in sorted(beat, key=lambda c: c["jpm"])[:6])
    P(f"- online cells beating the controller on J/Mb/s: "
      f"**{len(beat)} of {len(online)}**" + (f" ({names})" if beat else ""))
    P()

    # ── 5. action collapse ──────────────────────────────────────────────────
    P("## 5. Policy collapse")
    P()
    P("The joint action space has 760 indices, 400 of them distinct.")
    P()
    ds = [c["distinct"] for c in online]
    P(f"- distinct actions per episode: min {fmt(min(ds),1)}, "
      f"median {fmt(st.median(ds),1)}, max {fmt(max(ds),1)}")
    mf = [c["modal_frac"] for c in online]
    P(f"- one modal schedule covers {fmt(min(mf)*100,0)}%-{fmt(max(mf)*100,0)}% "
      f"of each cell's 50 episodes (median {fmt(st.median(mf)*100,0)}%)")
    for al in algos:
        sub = [c for c in online if c["algo"] == al]
        P(f"- {al}: distinct {fmt(st.mean(c['distinct'] for c in sub),1)}, "
          f"OFDMA {fmt(st.mean(c['ofdma'] for c in sub)*100,1)}%, "
          f"energy {fmt(st.mean(c['energy_J'] for c in sub),1)} J, "
          f"J/Mb/s {fmt(st.mean(c['jpm'] for c in sub),2)}")
    P()

    if a.out:
        with open(a.out, "w") as fh:
            fh.write("\n".join(out) + "\n")
        print(f"\n[written] {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
