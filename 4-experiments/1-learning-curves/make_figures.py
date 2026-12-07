#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # make_figures.py
#
# **What it is:** draws the learning-curve and exploration-cost figures
# from the stored JSON.
#
# ## Why this file exists
#
# Figures are generated from data, never drawn by hand, so the report and
# the results cannot disagree. Re-running this after a re-evaluation
# updates the figures automatically.
#
# Colours come from the shared palette module, so a given method is the
# same colour in every figure of the report. Error bands are bootstrap
# confidence intervals over the fifty worlds, and the script also writes a
# spreadsheet of the exact plotted values.
#
# ## What it reads, and what it writes
#
# - **Reads** each run's `snapshots.json` and its `eval_ck*_s*.json` scores,
#   plus `comparison_17.json` for the reference lines.
# - **Writes** `Fig1_learning_curves` and `Fig2_exploration_cost` as `.pdf`,
#   `.tiff` and preview `.png`, with a source-data workbook.
# - **Needs** `fig_helpers.py`; see `FIG_HELPERS_DIR`.
#
# Fig. 1 appears in the extended version. The eight-page report keeps its
# numbers in prose instead -- the figure was the last thing cut to make the
# page limit.
#
# ## How to run it
#
# ```bash
# python3 make_figures.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""make_figures.py -- the two figures ROADMAP.md section 5 promises and the
finished grid cannot produce.

ASSUMPTIONS, stated here because they belong with the numbers (the skill's rule
when the author is not in the loop for each choice):

  * Target journal IEEE: 88.9 mm single column, 182 mm double, 8 pt lettering,
    vector PDF plus a 1000 dpi TIFF (IEEE asks >600 dpi for line art).
  * ONE training seed per algorithm (42). The published table averages 5 seeds;
    a 6-snapshot curve on 5 seeds would be 4,500 evaluation episodes (~30 h)
    against 900 (~11 h). The curve therefore shows world-level uncertainty, NOT
    seed-to-seed spread, and PPO's seed spread in the published table is 2.1x,
    so the curve must not be read as the typical PPO trajectory.
  * Error band = 95% bootstrap CI over the 50 reserved worlds (2,000 resamples,
    fixed seed), resampling WORLDS and recomputing the ratio of means.
  * No hypothesis test is drawn: none was requested, and the curve's purpose is
    descriptive.

J/Mb/s IS A RATIO OF MEANS -- mean energy over mean throughput, the way the
published tables compute it. The mean of per-episode ratios differs (Jensen:
19.04 against 19.14 for one published cell), and mixing the two would make this
figure non-comparable with the table it is drawn against.

THE OFFLINE ANCHOR IS RECOMPUTED, NEVER HARDCODED. `energy_mj` in the sealed
datasets is per-STA-per-step; the evaluator's `energy_mj_total` is
`sum(E) * NUM_STA`. Forgetting that factor understates the offline logging cost
16-fold. The conversion is applied in one place, `offline_logging_curve`, and
check_claims_curves.py independently asserts the total.
"""
# %%
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RUNS = os.path.join(HERE, "results", "runs")
TABLE = os.path.join(BASE, "results", "tables", "table_all_s5_round_3328.json")
# The 17-scenario comparison, so Fig. 1 can show the published five-seed
# mean beside the single seed it actually traces. Without that marker a
# reader sees PPO end at 6.2 in the figure and 13.5 in Table III and has
# no way to tell which is wrong; with it, the gap IS the result.
COMPARE = os.path.join(BASE, "comparison", "results", "comparison_17.json")
DATASETS = os.path.join(os.path.dirname(BASE), "release-20261115",
                        "data", "datasets")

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
from fig_helpers import (MM, save_figure, save_source_data,       # noqa: E402
                         set_journal_style)

ALGOS = ("ppo", "a2c", "dqn")
LABEL = {"ppo": "PPO", "a2c": "A2C", "dqn": "DQN"}
# ONE palette for the whole paper, defined in comparison/palette.py and used
# here, by the 17-scenario figures and by report.tex. The scheme is
# grey = no learning, blue = offline RL, warm = online RL, so these three
# curves are the three warm hues and the offline reference lines below are
# drawn in the offline blue rather than in grey. Previously PPO was #0072B2,
# which is the offline family's colour -- the figure said "offline" in the
# one place it meant "online".
sys.path.insert(0, os.path.join(BASE, "comparison"))
import palette as P                                              # noqa: E402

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
COLOR = dict(P.ALGO)
MARKER = dict(P.MARKER)
NUM_STA = 16
REWARD, SEED = "eq1", 42
BOOT, RNG = 2000, 12345

SOURCE_DATA, NOTES = {}, []


# %%
def ratio_of_means(E, T):
    E, T = np.asarray(E, float), np.asarray(T, float)
    return float(E.mean() / T.mean()) if T.mean() else float("nan")


def boot_ci(E, T, n=BOOT, seed=RNG):
    """95% CI of the RATIO OF MEANS, by resampling worlds."""
    E, T = np.asarray(E, float), np.asarray(T, float)
    if len(E) < 3:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(E), size=(n, len(E)))
    vals = E[idx].mean(axis=1) / T[idx].mean(axis=1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def load_curve(algo):
    """(decisions, jpm, lo, hi, n) per snapshot for one cell."""
    d = os.path.join(RUNS, f"{algo}_{REWARD}_s{SEED}")
    sp = os.path.join(d, "snapshots.json")
    if not os.path.exists(sp):
        return []
    out = []
    for s in json.load(open(sp)):
        E, T = [], []
        for f in sorted(glob.glob(os.path.join(d, f"eval_{s['tag']}_s*.json"))):
            j = json.load(open(f))
            e, t = j.get("energy_mj_total"), j.get("throughput_mbps")
            if e and t:
                E.append(e / 1000.0)
                T.append(t)
        if not E:
            continue
        lo, hi = boot_ci(E, T)
        out.append(dict(decisions=s["decisions"], episodes=s["episodes"],
                        jpm=ratio_of_means(E, T), lo=lo, hi=hi, n=len(E)))
    return sorted(out, key=lambda r: r["decisions"])


def load_energy(algo):
    """Cumulative joules spent in the simulator while learning."""
    p = os.path.join(RUNS, f"{algo}_{REWARD}_s{SEED}", "episodes.jsonl")
    if not os.path.exists(p):
        return np.array([]), np.array([])
    rows = [json.loads(l) for l in open(p) if l.strip()]
    rows = [r for r in rows if not r.get("failed") and r.get("energy_j")]
    dec = np.array([r["decisions"] for r in rows], float)
    cum = np.cumsum([r["energy_j"] for r in rows])
    return dec, cum


def offline_logging_curve():
    """The logging run's cumulative cost, per episode, in joules.

    x is environment transitions, directly comparable with the online arms'
    decisions: one transition is one decision in the same simulator.
    """
    dec, cum, base = [], [], 0.0
    n_tr = 0
    for name in ("preset_energy.npz", "preset_energy_holdout.npz"):
        p = os.path.join(DATASETS, name)
        if not os.path.exists(p):
            return np.array([]), np.array([])
        z = np.load(p, allow_pickle=True)
        e, eid = z["energy_mj"], z["episode_ids"]
        order = np.argsort(eid, kind="stable")
        e, eid = e[order], eid[order]
        _, starts = np.unique(eid, return_index=True)
        for k, st in enumerate(starts):
            en = starts[k + 1] if k + 1 < len(starts) else len(e)
            base += float(e[st:en].sum()) * NUM_STA / 1000.0
            n_tr += int(en - st)
            dec.append(n_tr)
            cum.append(base)
    return np.array(dec, float), np.array(cum, float)


def offline_reference_lines():
    """Offline eq1 rows and the hand-designed controller, from the table."""
    rows = json.load(open(TABLE))["rows"]
    refs = {}
    for r in rows:
        e, t = r.get("energy_J"), r.get("throughput_mbps")
        if not (e and t):
            continue
        if r.get("kind") == "offline" and r.get("reward") == REWARD:
            refs[r["label"]] = e / t
        if r["label"] == "Hand-designed, free choice":
            refs[r["label"]] = e / t
    return refs


def published_means():
    """Each online algorithm's five-seed J/Mb/s exactly as Table III prints it."""
    if not os.path.exists(COMPARE):
        return {}
    rows = json.load(open(COMPARE))["rows"]
    out = {}
    for r in rows:
        if r.get("kind") != "online":
            continue
        for a, lab in LABEL.items():
            if str(r.get("label", "")).upper() == lab:
                out[a] = (float(r["J_per_Mbps"]), int(r.get("n_fits", 5)))
    return out


# %%
def fig1(out):
    """Learning curves against the published offline methods."""
    import matplotlib.pyplot as plt
    import pandas as pd

    curves = {a: load_curve(a) for a in ALGOS}
    refs = offline_reference_lines()
    if not any(curves.values()):
        print("[fig1] no snapshot evaluations yet -- skipped")
        return

    fig, ax = plt.subplots(figsize=(88.9 * MM, 72 * MM))

    # Reference lines are the OFFLINE family's blue, never one of the three
    # warm online hues: a reader must never mistake a reference for a curve.
    # Only the two references the paper argues about are labelled; the rest
    # carry one legend entry.
    named = {"IQL (offline)": "IQL (best offline)",
             "Hand-designed, free choice": "Hand-designed controller"}
    others = [v for k, v in refs.items() if k not in named]
    for i, v in enumerate(sorted(others)):
        ax.axhline(v, color=P.OFFLINE, lw=0.6, ls=":", alpha=0.45,
                   zorder=1,
                   label="Other offline methods" if i == 0 else None)
    for k, text in named.items():
        if k not in refs:
            continue
        ax.axhline(refs[k], color=(P.INK_SOFT if "Hand" in k
                                   else P.OFFLINE),
                   lw=0.9, ls="--", zorder=2)
        # The hand-designed line sits at 8.66, which is exactly where the
        # A2C curve descends through the left half of the axes, so its label
        # cannot start at the left edge: it placed black text under an orange
        # line. Park it in the empty band between A2C and PPO instead.
        xpos = 0.40 if "Hand" in k else 0.015
        ax.annotate(f"{text} ({refs[k]:.2f})", xy=(xpos, refs[k]),
                    xycoords=("axes fraction", "data"),
                    va="bottom", ha="left", fontsize=6.2, color=P.INK)

    for a in ALGOS:
        c = curves[a]
        if not c:
            continue
        x = [r["decisions"] for r in c]
        y = [r["jpm"] for r in c]
        lo = [r["lo"] for r in c]
        hi = [r["hi"] for r in c]
        ax.fill_between(x, lo, hi, color=COLOR[a], alpha=0.16, lw=0, zorder=3)
        ax.plot(x, y, color=COLOR[a], marker=MARKER[a], ms=3.6, lw=1.1,
                label=LABEL[a], zorder=4)
        SOURCE_DATA[f"Fig1_{LABEL[a]}"] = pd.DataFrame(c)

    # Table III's five-seed mean, as a hollow marker just past the last
    # snapshot. For A2C and DQN it lands on the curve, which is the evidence
    # that those two reproduce; for PPO it lands far above, which is the
    # evidence that PPO does not. The reader should see both without
    # cross-referencing a table.
    pub = published_means()
    xend = max(r["decisions"] for c in curves.values() if c for r in c)
    xpub = xend * 1.055
    first = True
    for a in ALGOS:
        if a not in pub:
            continue
        v, nseed = pub[a]
        ax.plot([xpub], [v], marker=MARKER[a], ms=4.4, mfc="none",
                mec=COLOR[a], mew=1.0, ls="none", zorder=5,
                label=(f"{nseed}-seed mean (Table III)" if first else None))
        first = False
        SOURCE_DATA.setdefault("Fig1_published_means", []).append(
            dict(algo=LABEL[a], seeds=nseed, J_per_Mbps=v))
    if "Fig1_published_means" in SOURCE_DATA and not hasattr(
            SOURCE_DATA["Fig1_published_means"], "columns"):
        SOURCE_DATA["Fig1_published_means"] = pd.DataFrame(
            SOURCE_DATA["Fig1_published_means"])

    ax.set_xlabel("Training interaction (environment decisions)")
    ax.set_ylabel("Energy efficiency (J per Mb/s)")
    ax.set_xlim(0, xpub * 1.03)
    # Headroom so the legend never sits on DQN's plateau, which it did at the
    # default limits: the box and the 20.8 line were the same pixels.
    top = max([r["hi"] for c in curves.values() if c for r in c]
              + [v for v, _ in pub.values()])
    ax.set_ylim(top=top * 1.20)
    ax.legend(frameon=False, fontsize=6.3, loc="upper right", ncol=2)
    fig.tight_layout(pad=0.3)
    save_figure(fig, "Fig1_learning_curves", out, dpi=1000)
    plt.close(fig)
    NOTES.append(dict(
        file="Fig1_learning_curves.pdf", sheet="Fig1_<algo>",
        plotted="J/Mb/s (ratio of means) per snapshot, 95% bootstrap CI over "
                "the 50 reserved worlds",
        n="50 evaluation worlds per point, 1 training seed (42) per algorithm"))
    print("[fig1] written")


# %%
def fig2(out):
    """Exploration cost: joules burnt while learning."""
    import matplotlib.pyplot as plt
    import pandas as pd

    off_x, off_y = offline_logging_curve()
    on = {a: load_energy(a) for a in ALGOS}
    if not off_x.size or not any(v[0].size for v in on.values()):
        print("[fig2] no energy rows yet -- skipped")
        return

    fig, (axA, axB) = plt.subplots(
        # Panel (a)'s job is to show that the online runs are a dot
        # against the logging budget, so most of its area is
        # deliberately empty. 68 mm of height spent on that emptiness
        # pushed the paper to nine pages; 52 mm says the same thing.
        1, 2, figsize=(182 * MM, 52 * MM),
        gridspec_kw=dict(width_ratios=[1.45, 1.0]))

    for ax, xmax, tag in ((axA, None, "(a)"), (axB, 3328, "(b)")):
        if off_x.size:
            m = off_x <= (xmax or off_x.max())
            ax.plot(off_x[m], off_y[m] / 1000.0, color=P.OFFLINE, lw=1.2,
                    ls="--", label="Offline logging (uniform random)", zorder=2)
        for a in ALGOS:
            x, y = on[a]
            if not x.size:
                continue
            m = x <= (xmax or x.max())
            ax.plot(x[m], y[m] / 1000.0, color=COLOR[a], lw=1.1,
                    marker=MARKER[a], ms=2.4, markevery=max(1, m.sum() // 8),
                    label=LABEL[a], zorder=3)
        ax.set_xlabel("Environment transitions")
        ax.annotate(tag, xy=(0.01, 1.02), xycoords="axes fraction",
                    fontsize=8, fontweight="bold")
        ax.xaxis.set_major_formatter(
            plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
        if xmax:
            ax.set_xlim(0, xmax)
    axA.set_ylabel("Cumulative energy in the simulator (kJ)")
    # (b) is a ZOOM on (a), not a shared-scale panel: 16 kJ against 500 kJ.
    # Repeating the unit here stops the two panels being read on one scale.
    axB.set_ylabel("Cumulative energy (kJ)")
    axA.legend(frameon=False, fontsize=6.5, loc="upper left")
    axB.set_title("Online budget only (3,328 decisions)", fontsize=6.8,
                  color="#333333", pad=3)

    for a in ALGOS:
        x, y = on[a]
        if x.size:
            SOURCE_DATA[f"Fig2_{LABEL[a]}"] = pd.DataFrame(
                dict(transitions=x, cumulative_energy_J=y))
    SOURCE_DATA["Fig2_offline_logging"] = pd.DataFrame(
        dict(transitions=off_x, cumulative_energy_J=off_y))

    fig.tight_layout(pad=0.4)
    save_figure(fig, "Fig2_exploration_cost", out, dpi=1000)
    plt.close(fig)

    tot = {a: (on[a][1][-1] if on[a][1].size else float("nan")) for a in ALGOS}
    NOTES.append(dict(
        file="Fig2_exploration_cost.pdf", sheet="Fig2_<arm>",
        plotted="cumulative simulator energy against environment transitions; "
                f"offline logging total {off_y[-1]:,.0f} J over "
                f"{int(off_x[-1]):,} transitions; online totals "
                + ", ".join(f"{LABEL[a]} {tot[a]:,.0f} J" for a in ALGOS),
        n="1 logging run; 1 training seed (42) per online algorithm"))
    print(f"[fig2] written; offline {off_y[-1]:,.0f} J, "
          + ", ".join(f"{LABEL[a]} {tot[a]:,.0f} J" for a in ALGOS))


# %%
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    out = os.path.join(a.out, "figures")
    set_journal_style(font_pt=8)
    fig1(out)
    fig2(out)
    if SOURCE_DATA:
        save_source_data(SOURCE_DATA, NOTES,
                         os.path.join(out, "curves_source_data.xlsx"))
        print(f"[source] {len(SOURCE_DATA)} sheets written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
