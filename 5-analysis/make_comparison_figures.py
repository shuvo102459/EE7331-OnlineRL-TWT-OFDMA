#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # make_comparison_figures.py
#
# **What it is:** draws the figure that compares all seventeen scenarios on
# the three metrics at once.
#
# ## Why this file exists
#
# Three panels sharing one axis of seventeen scenarios, so a reader can
# follow a single row across energy efficiency, throughput and fairness and
# see what a gain in one cost in another. That is the point of the layout:
# two methods can have the same efficiency and be in completely different
# places on throughput.
#
# Rows are ordered by energy efficiency, colours come from the shared
# palette, and the bars are bootstrap confidence intervals over the fifty
# worlds.
#
# ## What it reads, and what it writes
#
# - **Reads** `results/comparison_17.json`.
# - **Writes** `Fig3_scenario_comparison` and `Fig4_energy_throughput_plane`,
#   each as `.pdf`, `.tiff` and a preview `.png`, plus a source-data workbook
#   holding the exact values plotted -- so a reader can check a point on the
#   figure against a number without rerunning anything.
# - **Comes after** `build_comparison.py`.
# - **Comes before** `sync_to_report.sh`.
# - **Needs** `fig_helpers.py`, which is not in this repository. It prints
#   where to point `FIG_HELPERS_DIR` if it cannot find it. The built PDFs are
#   committed, so you only need this to *redraw* them.
#
# These two figures appear in the extended version. The short report prints
# Fig. 2 from `make_fig_compare_1col.py` instead, which fits one column.
#
# ## How to run it
#
# ```bash
# python3 make_comparison_figures.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
make_comparison_figures.py -- the two figures that compare all 17 scenarios.

Fig3  three panels, one per metric the project is judged on: energy efficiency,
      throughput, fairness. One shared categorical axis of 17 scenarios, so a
      reader tracks one row across all three metrics and can see what a gain in
      one cost in another. Sorted by energy efficiency, which is the ordering
      the paper's claim is about; the scenario numbers are kept on the labels
      so the row can still be found in Table~\\ref{tab:all17}.

Fig4  the energy-throughput plane. Efficiency is a RATIO, and a ratio hides
      which of its two parts moved: scenario 1 and scenario 17 both sit near
      440 J but for opposite reasons. The plane separates them and the
      iso-efficiency hyperbolae make "better" visible as a direction rather
      than a column of numbers.

WHY A HORIZONTAL DOT PLOT AND NOT BARS. n = 1 for a baseline and n = 5 or 10
for a learned arm; bars would print identical ink for a deterministic row and a
row with a 2.1x spread across training seeds. Dots with a confidence interval
show the uncertainty where it exists and show none where there is none. The
labels are also long, and a horizontal axis gives them room without rotation.

DATA comes only from comparison_17.json, which build_comparison.py wrote from
the 3,700 episode json. This script computes no statistic of its own.
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths as _paths  # noqa: E402

# See paths.py: this resolves to the live project's results folder, or to the
# frozen copy shipped in this repository, whichever is actually present.
RES = _paths.results_dir(__file__)
OUT = os.path.join(_paths.write_dir(__file__), "figures")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------------
# Finding the figure-styling helper.
#
# These plots are styled by `fig_helpers.py`, which sets the journal's fonts,
# embeds them as TrueType, and writes the vector PDF, the 600 dpi TIFF and the
# source-data workbook together. It is a local tool, not a PyPI package, so the
# path to it cannot be pinned in requirements.txt.
#
# Point FIG_HELPERS_DIR at the directory containing fig_helpers.py to
# regenerate the figures. If you only want to *read* the figures, you do not
# need it at all: the built PDF, TIFF and PNG of every figure are committed
# under figures/ and report/figures/.
# ---------------------------------------------------------------------------
def _add_fig_helpers_to_path():
    import os as _os
    import sys as _sys
    cands = [c for c in (
        _os.environ.get("FIG_HELPERS_DIR"),
        _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                      "fig_helpers"),
    ) if c]
    for c in cands:
        if _os.path.exists(_os.path.join(c, "fig_helpers.py")):
            _sys.path.insert(0, c)
            return
    raise SystemExit(
        "\n".join((
            "Cannot find fig_helpers.py, which styles and exports the figures.",
            "",
            "This script REGENERATES the figures. The figures themselves are",
            "already committed -- see figures/ and report/figures/ -- so if you",
            "are reproducing the report rather than redrawing it, you do not",
            "need this step.",
            "",
            "To redraw them, set the directory holding fig_helpers.py:",
            "    FIG_HELPERS_DIR=/path/to/journal-figures/scripts \\",
            "        python3 " + __file__,
        )))


_add_fig_helpers_to_path()
sys.path.insert(0, HERE)
from fig_helpers import MM, save_figure, save_source_data, set_journal_style  # noqa: E402
import palette as P  # noqa: E402

D = json.load(open(os.path.join(RES, "comparison_17.json")))
ROWS, META = D["rows"], D["meta"]
SOURCE, NOTES = {}, []
set_journal_style(font_pt=8)          # IEEE: 8-10 pt lettering

PANELS = [("J_per_Mbps", "Energy efficiency (J/Mb/s)", "lower is better"),
          ("throughput_mbps", "Throughput (Mb/s)", "higher is better"),
          ("fairness", "Jain fairness", "higher is better")]


def kcol(r):
    return P.KIND[r["kind"]]


def style(r):
    """Marker style. A low-contrast fill always gets a dark outline."""
    c = kcol(r)
    return dict(color=c, markeredgecolor=P.EDGE,
                markeredgewidth=0.7 if c in P.LOW_CONTRAST else 0.4)


# ============================================================ Fig3, 3 panels
order = sorted(ROWS, key=lambda r: r["J_per_Mbps"])
y = np.arange(len(order))[::-1]          # best at the top
labels = [f"{r['n']}. {r['label']}" for r in order]

fig, axes = plt.subplots(1, 3, figsize=(182 * MM, 78 * MM), sharey=True)
for ax, (key, xlabel, sense) in zip(axes, PANELS):
    v = np.array([r[key] for r in order], float)
    ci = np.array([r[key + "_ci95"] for r in order], float)
    for i, r in enumerate(order):
        ax.plot([ci[i, 0], ci[i, 1]], [y[i], y[i]], color=kcol(r),
                lw=1.6, alpha=0.45, solid_capstyle="round", zorder=2)
    for i, r in enumerate(order):
        ax.plot(v[i], y[i], marker="o", ms=4.4, ls="none", zorder=3,
                **style(r))
    ax.set_xlabel(f"{xlabel}\n({sense})", color=P.INK)
    ax.grid(axis="x", color="#E8E8E8", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.8, len(order) - 0.2)

axes[0].set_yticks(y)
axes[0].set_yticklabels(labels, fontsize=7.4, color=P.INK)
# Mark the engineering reference everyone would actually deploy.
ref = next(r for r in ROWS if r["n"] == 9)
for ax, (key, _, _) in zip(axes, PANELS):
    ax.axvline(ref[key], color=P.INK_SOFT, lw=0.8, ls="--", zorder=1)
axes[0].annotate("hand-designed\ncontroller", xy=(ref["J_per_Mbps"], 0.4),
                 xytext=(3, 0), textcoords="offset points", fontsize=6.4,
                 color=P.INK_SOFT, va="bottom", ha="left")

handles = [plt.Line2D([], [], marker="o", ls="none", ms=4.4,
                      color=P.KIND[k], markeredgecolor=P.EDGE,
                      markeredgewidth=0.6, label=lab)
           for k, lab in (("baseline", "No learning"),
                          ("offline", "Offline RL"),
                          ("online", "Online RL"))]
# A figure-level legend below the panels. Inside panel 3 it sat on top of the
# bottom three scenarios -- a legend must never cover data.
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
           fontsize=7.4, handletextpad=0.4, columnspacing=1.8,
           bbox_to_anchor=(0.5, -0.004))
fig.tight_layout(pad=0.5, rect=(0, 0.055, 1, 1))
save_figure(fig, "Fig3_scenario_comparison", OUT, dpi=1000)
plt.close(fig)

SOURCE["Fig3_scenario_comparison"] = pd.DataFrame([
    dict(**{"Row type": "mean", "num": r["n"], "scenario": r["label"],
            "type": r["kind"], "n_runs": r["n_fits"]},
         **{f"{k}": r[k] for k, _, _ in PANELS},
         **{f"{k}_ci95_lo": r[k + "_ci95"][0] for k, _, _ in PANELS},
         **{f"{k}_ci95_hi": r[k + "_ci95"][1] for k, _, _ in PANELS})
    for r in order])
NOTES.append(dict(
    file="Fig3_scenario_comparison.pdf", sheet="Fig3_scenario_comparison",
    plotted="17 scenarios x 3 metrics; mean and 95% bootstrap CI over the 50 "
            "evaluation worlds",
    n="50 worlds per scenario; n_runs independent training runs per learned "
      "scenario (1 for a baseline)"))

# ========================================================= Fig4, the E-T plane
fig, ax = plt.subplots(figsize=(89 * MM, 76 * MM))
E = np.array([r["energy_J"] for r in ROWS], float)
T = np.array([r["throughput_mbps"] for r in ROWS], float)

tt = np.linspace(max(1.0, T.min() * 0.88), T.max() * 1.06, 200)
for eff in (5, 10, 15, 20):
    ax.plot(tt, eff * tt, color=P.RULE, lw=0.6, ls=":", zorder=1)
    xi = min(T.max() * 1.04, (E.max() * 1.07) / eff)
    ax.annotate(f"{eff} J/Mb/s", xy=(xi, eff * xi), fontsize=6.2,
                color=P.INK_SOFT, ha="right", va="bottom", rotation=0,
                xytext=(0, 1.5), textcoords="offset points", zorder=1)

for r in ROWS:
    ax.plot(r["throughput_mbps"], r["energy_J"], marker="o", ms=5.0,
            ls="none", zorder=3, **style(r))
    ax.annotate(str(r["n"]), xy=(r["throughput_mbps"], r["energy_J"]),
                xytext=(0, 0), textcoords="offset points", fontsize=5.2,
                color="white" if r["kind"] != "baseline" else P.EDGE,
                ha="center", va="center", zorder=4)

# Name the four rows a reader needs; the rest are numbered against Table I.
# SHORT names and hand-placed offsets: the full labels collided with their
# neighbours in the dense band around 150-230 J, and a label sitting on
# another scenario's marker is worse than no label at all.
for n, short, dx, dy, ha in ((10, "10. IQL", 7, -9, "left"),
                             (16, "16. A2C", 7, 9, "left"),
                             (9, "9. Hand-designed", -7, -11, "right"),
                             # left, not right: at x = 24.9 of a 26.9 axis
                             # there is no room, and the label ran off the
                             # panel.
                             (1, "1. No TWT", -7, -10, "right")):
    r = next(x for x in ROWS if x["n"] == n)
    ax.annotate(short, xy=(r["throughput_mbps"], r["energy_J"]),
                xytext=(dx, dy), textcoords="offset points", fontsize=6.6,
                color=P.INK, ha=ha, va="center", zorder=4)

ax.set_xlabel("Throughput (Mb/s)", color=P.INK)
ax.set_ylabel("Energy per episode (J)", color=P.INK)
ax.set_ylim(0, E.max() * 1.10)
ax.set_xlim(T.min() * 0.86, T.max() * 1.08)
ax.grid(color="#EEEEEE", lw=0.5, zorder=0)
ax.set_axisbelow(True)
ax.annotate("better", xy=(0.955, 0.075), xycoords="axes fraction",
            fontsize=6.6, color=P.INK_SOFT, ha="right")
ax.annotate("", xy=(0.97, 0.045), xytext=(0.80, 0.14),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", lw=0.7, color=P.INK_SOFT))
ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=7.0,
          handletextpad=0.4, borderpad=0.2)
fig.tight_layout(pad=0.4)
save_figure(fig, "Fig4_energy_throughput_plane", OUT, dpi=1000)
plt.close(fig)

SOURCE["Fig4_energy_throughput"] = pd.DataFrame([
    dict({"Row type": "mean", "num": r["n"], "scenario": r["label"],
          "type": r["kind"], "energy_J": r["energy_J"],
          "throughput_mbps": r["throughput_mbps"],
          "J_per_Mbps": r["J_per_Mbps"]}) for r in ROWS])
NOTES.append(dict(
    file="Fig4_energy_throughput_plane.pdf", sheet="Fig4_energy_throughput",
    plotted="mean energy against mean throughput per scenario, with "
            "iso-efficiency hyperbolae E = eff x Thr.",
    n="50 worlds per scenario"))

NOTES.append(dict(file="(all)", sheet="(all)",
                  plotted=f"source: {META['generated_by']}; "
                          f"{META['episodes_total']} episodes; "
                          f"efficiency = {META['efficiency_definition']}; "
                          f"{META['error_bars']}",
                  n=f"{META['num_sta']} STA, "
                    f"{META['n_actions']}-way joint action, "
                    f"reward {META['reward']}"))
save_source_data(SOURCE, pd.DataFrame(NOTES),
                 os.path.join(OUT, "comparison_source_data.xlsx"))
print("wrote:")
for f in sorted(os.listdir(OUT)):
    print(f"  {f}  {os.path.getsize(os.path.join(OUT, f)):,}")
