#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # palette.py
#
# **What it is:** one colour scheme for every figure and table in the
# report.
#
# ## Why this file exists
#
# The colours carry the argument rather than decorating it: grey means no
# learning, blue means learned offline, warm means learned online. A reader
# who takes in nothing but the colours still sees the three groups the
# report compares.
#
# Because every figure imports this module, a given method is the same
# colour everywhere, and the LaTeX colour definitions in the report are
# generated from it so the text and the figures cannot drift apart. The
# palette is the Okabe-Ito set, which stays distinguishable for the common
# forms of colour blindness and in greyscale.
#
# ## What it reads, and what it writes
#
# - **Reads** and **writes** nothing. It is a handful of colour constants.
# - **Used by** `make_comparison_figures.py`, `make_fig_compare_1col.py`,
#   `analysis_notebook.py` and the learning-curve figures in
#   `4-experiments/1-learning-curves/`. Because every figure imports the same
#   file, a colour means the same thing in all of them: an algorithm keeps its
#   colour from one figure to the next, which is what lets a reader follow it
#   across the report.
#
# ## How to run it
#
# ```bash
# python3 palette.py    # prints the LaTeX colour block for the report preamble
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
palette.py -- ONE colour scheme for every figure and every table in the paper.

THE SCHEME ENCODES THE PAPER'S ARGUMENT:

    grey  = no learning at all   (the 9 baselines)
    blue  = learned OFFLINE      (the 5 offline algorithms)
    warm  = learned ONLINE       (the 3 online algorithms)

so a reader who has absorbed nothing but the colours still sees the three
families the paper compares. Within the online family the three algorithms take
three warm hues; within a figure that compares all 17 scenarios colour encodes
the FAMILY, because 17 distinct hues is not a palette, it is a stained-glass
window.

EVERY HEX HERE IS VALIDATED, not chosen by eye:

    journal-figures/scripts/fig_helpers.py palette <the hexes>

passes for normal, protan, deutan and tritan vision on both triples. Two
colours sit below 3:1 contrast on white -- BASELINE (2.81) and DQN's orange
(2.25) -- so every mark drawn in them carries a thin dark outline and a direct
label, and identity is never colour alone. That is the documented remedy, not
a dismissal of the warning.

CONSUMERS: comparison/make_comparison_figures.py, curves/make_figures.py, and
report/report.tex (via the \\definecolor block, which must match TEX below).
Change a colour HERE and nowhere else.
"""

# --- the three families -----------------------------------------------------
BASELINE = "#9A9A9A"   # no learning
OFFLINE  = "#0072B2"   # Okabe-Ito blue
ONLINE   = "#D55E00"   # Okabe-Ito vermillion

KIND = {"baseline": BASELINE, "offline": OFFLINE, "online": ONLINE}

# --- the three online algorithms, all warm ----------------------------------
# A2C keeps the family colour because it is the headline result; PPO and DQN
# take the other two warm hues.
ALGO = {"a2c": "#D55E00",   # vermillion  (= ONLINE)
        "ppo": "#CC79A7",   # reddish purple
        "dqn": "#E69F00"}   # orange

MARKER = {"a2c": "o", "ppo": "s", "dqn": "^"}

# Marks in these colours must carry an outline and a direct label.
LOW_CONTRAST = {BASELINE, ALGO["dqn"]}

# --- neutrals ---------------------------------------------------------------
INK      = "#222222"   # text
INK_SOFT = "#555555"   # secondary text, annotations
RULE     = "#BBBBBB"   # light reference rules
EDGE     = "#333333"   # marker outlines

# --- text variants ----------------------------------------------------------
# A MARK and a WORD have different contrast requirements. A 4.4 pt marker in
# #E69F00 with a dark outline is legible; the word "DQN" set in it at
# footnote size on white is not -- that orange is 2.25:1, well under the 3:1
# floor. So the three algorithm names are set in darkened variants of the SAME
# hues (DQN's is the only one that actually had to move: A2C is 3.87:1 and PPO
# 3.06:1 as drawn). Measured, not estimated, by the WCAG relative-luminance
# formula.
TEXT = {"a2c": ALGO["a2c"],   # 3.87:1, unchanged
        "ppo": ALGO["ppo"],   # 3.06:1, unchanged
        "dqn": "#A67400"}     # was #E69F00 at 2.25:1, now 4.10:1

# --- what report.tex must declare -------------------------------------------
# The report uses these for INLINE TEXT, so they are the text variants.
TEX = {"cBASE": "#6E6E6E", "cOFF": OFFLINE, "cON": ONLINE,
       "cA2C": TEXT["a2c"], "cPPO": TEXT["ppo"], "cDQN": TEXT["dqn"]}


def tex_block():
    """The \\definecolor lines report.tex must contain, so the paper's inline
    coloured algorithm names cannot drift from the figures."""
    return "\n".join(f"\\definecolor{{{k}}}{{HTML}}{{{v.lstrip('#')}}}"
                     for k, v in TEX.items())


if __name__ == "__main__":
    print(tex_block())
