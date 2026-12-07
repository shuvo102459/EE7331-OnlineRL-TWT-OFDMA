#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # make_fig_compare_1col.py
#
# **What it is:** draws Fig. 2 of the report -- all seventeen scenarios on the
# one metric the paper's claim is about, in a single column.
#
# ## Why this file exists
#
# Two reasons, and the second is the interesting one.
#
# The plain reason is space. The older three-panel figure spanned the full page
# width to show energy efficiency, throughput and fairness side by side, and a
# full-width figure costs roughly twice its own height out of an eight-page
# budget. Table III already gives throughput and fairness as numbers with
# intervals, so two of those three panels were paying a page-sized price to
# restate a table.
#
# The real reason is that the old figure could draw only one kind of
# uncertainty, and there are two here that mean completely different things. A
# bar over the fifty evaluation worlds says *how reliably one trained policy
# scores*. The spread across training seeds says *how reliably the algorithm
# trains at all*. For A2C and DQN these agree and nobody would notice. For PPO
# they differ by about 25 times: the bar spans 0.65 J/Mb/s while the five seeds
# land between 8.89 and 19.04. A reader shown only the bar would conclude PPO
# is the steadiest arm in the study, which is the opposite of true.
#
# So this figure draws both. The filled dot and its bar are the world-level
# interval; the open rings behind it are the five individual training runs.
# Where the rings are tight you can trust the bar. Where they are not, the
# figure tells you so without anybody having to write a caveat.
#
# ## What happens when it runs, step by step
#
# 1. It reads the frozen comparison for the seventeen means and their intervals.
# 2. For each online algorithm it reopens that algorithm's five training runs
#    and recomputes each seed's own score from its fifty evaluation files, so
#    the rings are measured here rather than copied from a summary.
# 3. It plots the seventeen rows ordered by efficiency, colours them by entity
#    from the shared palette, and draws the IQL and hand-designed controller
#    reference lines.
# 4. It saves the figure as PDF, TIFF and a PNG preview.
#
# ## What it reads, and what it writes
#
# - **Reads** `results/comparison_17.json` for the seventeen rows, and
#   `<runs>/<algo>_eq1_s<seed>/eval_h1_s*.json` for the per-seed rings. The runs
#   live beside the training code in the live project and under `run-data/` in a
#   clone; the script tries both, and `ONLINE_RUNS` overrides it.
# - **Writes** `Fig2_scenario_comparison_1col` as `.pdf`, `.tiff` and a preview
#   `.png`, into `results/figures/` by default.
# - **Comes after** `build_comparison.py`.
# - **Comes before** `sync_to_report.sh`, which copies the PDF into
#   `report/figures/` where `report.tex` includes it.
# - **Needs** `fig_helpers.py` for the journal styling and export. It is not in
#   this repository; the script prints where to point `FIG_HELPERS_DIR` if it
#   cannot find it, and the built PDF is committed either way, so you only need
#   this to *redraw* the figure.
#
# ## How to run it
#
# ```bash
# FIG_HELPERS_DIR=/path/to/journal-figures/scripts \
#     python3 5-analysis/make_fig_compare_1col.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
make_fig_compare_1col.py -- the main comparison figure, single column.

WHY THIS REPLACES THE THREE-PANEL VERSION. The three-panel figure* spent two
columns of an eight-page budget restating throughput and fairness, which
Table III already gives numerically with intervals. This keeps the panel the
paper's claim is about (energy efficiency) and spends the space saved on
something the old figure could not show: the INDIVIDUAL TRAINING RUNS.

That matters because the two uncertainties disagree. The bar is a 95% bootstrap
CI over the fifty evaluation worlds -- how reliably one trained policy scores.
The open rings are the individual training seeds -- how reliably the algorithm
TRAINS. For PPO the second is 25x the first, so a figure showing only the bar
would imply a stability PPO does not have. Both are drawn, so neither can be
mistaken for the other.

Reference lines are drawn in INK_SOFT rather than RULE: the reviewer of the
report read the lighter grey as decorative.
"""
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import paths as _paths  # noqa: E402

# Live project or fresh clone -- paths.py decides once, for every script here.
RES = _paths.results_dir(__file__)
OUT = os.environ.get("COMPARISON_OUT", os.path.join(RES, "figures"))


def _runs_dir():
    """Where the per-seed evaluation JSONs live. Same idea as paths.py, but
    for the per-run output rather than the aggregated comparison: the live
    project keeps it beside the training code, a clone of this repository
    keeps it under run-data/."""
    repo = os.path.abspath(os.path.join(HERE, ".."))
    tried = [p for p in (
        os.environ.get("ONLINE_RUNS"),
        os.path.abspath(os.path.join(HERE, "..", "results", "runs")),
        os.path.join(repo, "run-data", "results", "runs"),
        os.path.join(repo, "run-data", "curves", "results", "runs"),
    ) if p]
    for d in tried:
        if os.path.isdir(d):
            return d
    raise SystemExit(
        "Cannot find the per-run evaluation output. Looked in:\n  %s\n\n"
        "Set ONLINE_RUNS to the directory that holds <algo>_eq1_s<seed>/."
        % "\n  ".join(tried))


RUNS = _runs_dir()
def _add_fig_helpers_to_path():
    """Same resolver as make_comparison_figures.py, so both figure scripts
    fail the same way and with the same instructions."""
    cands = [c for c in (
        os.environ.get("FIG_HELPERS_DIR"),
        os.path.join(HERE, "fig_helpers"),
    ) if c]
    for c in cands:
        if os.path.exists(os.path.join(c, "fig_helpers.py")):
            sys.path.insert(0, c)
            return
    raise SystemExit("\n".join((
        "Cannot find fig_helpers.py, which styles and exports the figures.",
        "",
        "This script REGENERATES Fig. 2. The figure itself is already",
        "committed -- see report/figures/ -- so if you are reproducing the",
        "report rather than redrawing it, you do not need this step.",
        "",
        "To redraw it, set the directory holding fig_helpers.py:",
        "    FIG_HELPERS_DIR=/path/to/journal-figures/scripts \\",
        "        python3 " + __file__,
    )))


_add_fig_helpers_to_path()
from fig_helpers import MM, save_figure, set_journal_style  # noqa: E402
import palette as P  # noqa: E402


def per_seed(algo, preset="eq1", seeds=range(42, 47)):
    """Ratio-of-means J/Mb/s for each training seed, from the raw evals.

    Computed the same way as the pooled number in comparison_17.json, just not
    pooled: mean energy over mean throughput across that seed's fifty worlds.
    Returns [] when the raw runs are not present, so the figure still builds
    from the shipped json alone.
    """
    out = []
    for s in seeds:
        fs = sorted(glob.glob(os.path.join(RUNS, f"{algo}_{preset}_s{s}",
                                           "eval_h1_s*.json")))
        if len(fs) != 50:
            continue
        E = T = 0.0
        for f in fs:
            j = json.load(open(f))
            E += j["energy_mj_total"] / 1000.0
            T += j["throughput_mbps"]
        out.append((E / len(fs)) / (T / len(fs)))
    return out


def main():
    src = os.path.join(RES, "comparison_17.json")
    if not os.path.exists(src):
        print(f"inputs absent: {src}", file=sys.stderr)
        return 3
    rows = json.load(open(src))["rows"]
    set_journal_style(font_pt=8)

    order = sorted(rows, key=lambda r: r["J_per_Mbps"])
    y = np.arange(len(order))[::-1]
    fig, ax = plt.subplots(figsize=(89 * MM, 88 * MM))

    ref = next(r for r in rows if r["n"] == 9)["J_per_Mbps"]
    best = next(r for r in rows if r["n"] == 10)["J_per_Mbps"]
    for x, lab, ha in ((ref, "hand-designed", "left"), (best, "IQL", "right")):
        ax.axvline(x, color=P.INK_SOFT, lw=0.9, ls="--", zorder=1)

    for i, r in enumerate(order):
        algo0 = (r.get("algo") or "").lower()
        # Online rows take the per-ALGORITHM colour used for PPO/A2C/DQN
        # everywhere else in the report, so a reader tracks one algorithm
        # across the text, this figure and the learning curves.
        c = P.ALGO[algo0] if (r["kind"] == "online" and algo0 in P.ALGO) \
            else P.KIND[r["kind"]]
        lo, hi = r["J_per_Mbps_ci95"]
        ax.plot([lo, hi], [y[i], y[i]], color=c, lw=1.8, alpha=0.5,
                solid_capstyle="round", zorder=2)
        ax.plot(r["J_per_Mbps"], y[i], marker="o", ms=4.6, ls="none",
                color=c, markeredgecolor=P.EDGE,
                markeredgewidth=0.7 if c in P.LOW_CONTRAST else 0.4, zorder=4)
        if r["kind"] == "online" and algo0 in ("a2c", "ppo", "dqn"):
            seeds = per_seed(algo0)
            if seeds:
                ax.plot(seeds, [y[i]] * len(seeds), marker="o", ms=3.4,
                        ls="none", mfc="none", markeredgecolor=c,
                        markeredgewidth=0.9, alpha=0.95, zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['n']}. {r['label']}" for r in order],
                       fontsize=7.2, color=P.INK)
    ax.set_xlabel("Energy efficiency (J/Mb/s)\n(lower is better)", color=P.INK)
    ax.grid(axis="x", color="#E8E8E8", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.8, len(order) - 0.2)
    ax.annotate("hand-designed", xy=(ref, 0.1), xytext=(3, 0),
                textcoords="offset points", fontsize=6.4, color=P.INK_SOFT,
                va="bottom", ha="left")

    handles = [plt.Line2D([], [], marker="o", ls="none", ms=4.6,
                          color=c0, markeredgecolor=P.EDGE,
                          markeredgewidth=0.6, label=lab)
               for c0, lab in ((P.KIND["baseline"], "No learning"),
                               (P.KIND["offline"], "Offline RL"),
                               (P.ALGO["a2c"], "A2C"),
                               (P.ALGO["ppo"], "PPO"),
                               (P.ALGO["dqn"], "DQN"))]
    handles.append(plt.Line2D([], [], marker="o", ls="none", ms=3.4,
                              mfc="none", markeredgecolor=P.INK_SOFT,
                              markeredgewidth=0.9, label="one training seed"))
    ax.legend(handles=handles, loc="upper right", fontsize=6.3, frameon=True,
              framealpha=0.92, edgecolor="none", ncol=2,
              handletextpad=0.4, borderpad=0.3, columnspacing=0.8)

    os.makedirs(OUT, exist_ok=True)
    save_figure(fig, "Fig2_scenario_comparison_1col", OUT)
    print(f"wrote {OUT}/Fig2_scenario_comparison_1col.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
