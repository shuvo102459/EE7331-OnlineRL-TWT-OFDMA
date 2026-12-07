# ---------------------------------------------------------------------------
# # analysis_notebook.py
#
# **What it is:** a readable walkthrough of the main result, written as a
# cell-separated script that converts to a Jupyter notebook.
#
# ## Why this file exists
#
# If you want to understand the result without reading the report, start
# here. It walks through the seventeen scenarios on energy efficiency,
# throughput, fairness and delay, with the figures inline and the reasoning
# in markdown cells between them.
#
# It is kept as a plain `.py` with cell markers rather than as an `.ipynb`
# so that it stays readable in a diff and cannot carry stale saved output.
# Convert it with jupytext, or open it directly in VS Code or PyCharm,
# which both understand the cell markers.
#
# ## What it reads, and what it writes
#
# - **Reads** `results/comparison_17.json`.
# - **Writes** nothing. It prints, and it is meant to be read while it prints.
# - **Uses** `arms.py` for the scenario list and `palette.py` for colours, so
#   the walkthrough shows the same numbers and the same colours as the report.
#
# It is kept as a plain `.py` with `# %%` cell markers rather than as an
# `.ipynb` because a notebook's JSON diffs badly and stores its own output,
# which is one more copy of a number that can go stale.
#
# ## How to run it
#
# ```bash
# jupytext --to notebook analysis_notebook.py && jupyter lab analysis_notebook.ipynb
# # or just open analysis_notebook.py in VS Code and run the cells
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# %% [markdown]
# # Online RL vs offline RL for joint TWT + uplink OFDMA
#
# A walk through the project's main result: seventeen scheduling scenarios in
# one IEEE 802.11ax network (1 AP, 16 STA), compared on **energy efficiency,
# throughput, fairness and delay**.
#
# This notebook reads evaluation runs that are already on disk and runs **no
# simulation**, so it finishes in seconds. It calls the same modules the paper
# does rather than re-implementing anything, so a number here cannot disagree
# with the same number in the report.

# %%
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.abspath("comparison") if os.path.isdir("comparison") else "."
sys.path.insert(0, HERE)
import arms          # the 17 scenarios and the one loader
import palette as P  # the one colour scheme

print(f"{len(arms.SCENARIOS)} scenarios, "
      f"{arms.NUM_STA} stations, "
      f"{arms.N_ACTIONS}-way joint action, "
      f"{arms.N_WORLDS} evaluation worlds")

# %% [markdown]
# ## 1. Is this even a fair comparison?
#
# Everything downstream divides a number from one arm by a number from
# another, which is only meaningful if the arms are the same experiment. The
# gate checks that before anything else — and the check that matters is
# **WORLD_EQ**: the map from seed to world parameters must be *identical*
# across all seventeen arms.
#
# Two arms can each hold fifty perfectly well-formed worlds that are not the
# *same* fifty. Only equality of the mapping rules that out.

# %%
canon, disagree = None, []
for sc in arms.SCENARIOS:
    for k, recs in enumerate(arms.fits(sc)):
        m = {r["seed"]: r["world"][1:] for r in recs}
        if canon is None:
            canon = m
            continue
        bad = [s for s in m if s in canon and m[s] != canon[s]]
        if bad:
            disagree.append((sc["label"], k, len(bad)))

n_step = sum(1 for v in canon.values() if v[2])
print(f"arms disagreeing on any world : {len(disagree)}")
print(f"worlds with a load step       : {n_step}")
print(f"stationary worlds             : {len(canon) - n_step}")
assert not disagree, disagree

# %% [markdown]
# Note the 19 stationary worlds. A gate written as "assert the world steps"
# would have passed on the other 31 and silently ignored these — which is why
# the check is equality of the mapping, not a property of each world.

# %% [markdown]
# ## 2. The seventeen scenarios

# %%
D = json.load(open(os.path.join(HERE, "results", "comparison_17.json")))
df = pd.DataFrame([{
    "#": r["n"], "scenario": r["label"], "type": r["kind"], "n": r["n_fits"],
    "E (J)": round(r["energy_J"], 1),
    "Thr (Mb/s)": round(r["throughput_mbps"], 2),
    "J/Mb/s": round(r["J_per_Mbps"], 2),
    "fairness": round(r["fairness"], 3),
    "delay (ms)": round(r["delay_ms_mean"]),
    "OFDMA %": round(100 * r["ofdma_share"], 1),
} for r in D["rows"]]).set_index("#")
df

# %% [markdown]
# ## 3. Energy efficiency is a ratio of means
#
# `mean(E)/mean(Thr)`, not `mean(E/Thr)`. The two differ by Jensen's
# inequality, and the ratio of means is what answers "joules per delivered
# megabit over the whole evaluation".

# %%
for n in (16, 10, 9):
    r = next(x for x in D["rows"] if x["n"] == n)
    print(f"{r['label']:28} ratio of means {r['J_per_Mbps']:.3f}   "
          f"mean of ratios {r['J_per_Mbps_mean_of_ratios']:.3f}")

# %% [markdown]
# ## 4. Does A2C actually beat the hand-designed controller?
#
# A difference in means says nothing about reliability. Every arm saw the same
# fifty worlds (section 1 proved it), so the comparison can be **paired**, and
# the useful question is not "is the mean lower" but "in how many worlds".

# %%
from scipy.stats import wilcoxon

a2c = next(r for r in D["rows"] if r["n"] == 16)
for tag in ("hand_designed", "iql"):
    v = a2c["vs"][tag]
    print(f"A2C vs {v['ref']:28} {v['pct_change']:+7.1f}%   "
          f"better in {v['better_in_worlds']:2d}/{v['n_worlds']} worlds   "
          f"p = {v['p']:.3g}")

# %% [markdown]
# A2C is better than the controller in **50 of 50** worlds, and worse than IQL
# in **50 of 50**. Both conclusions are about as unambiguous as fifty paired
# samples can make them.

# %% [markdown]
# ## 5. Was the energy saved by breaking something else?
#
# The standard way to fake an energy result is to sleep more and let latency
# and fairness rot. Checking all four metrics together is the only way to see
# that it did not happen here.

# %%
cols = ["J/Mb/s", "Thr (Mb/s)", "fairness", "delay (ms)"]
focus = df.loc[[16, 10, 9, 2, 15, 1]][["scenario"] + cols]
print(focus.to_string())
print("\nA2C's rank among all 17 (1 = best):")
rank = {"J/Mb/s": df["J/Mb/s"].rank().loc[16],
        "Thr (Mb/s)": df["Thr (Mb/s)"].rank(ascending=False).loc[16],
        "fairness": df["fairness"].rank(ascending=False).loc[16],
        "delay (ms)": df["delay (ms)"].rank().loc[16]}
for k, v in rank.items():
    print(f"  {k:12} {int(v)}")

# %% [markdown]
# A2C is **first of seventeen on fairness** and second on efficiency. Its
# delay beats the controller's; only the two scenarios that never sleep beat
# it, as they must.
#
# **The honest caveat:** absolute mean delays run 2.6–3.2 s and even the
# never-sleeping baseline misses the delay budget on 24% of decisions. These
# are deliberately congested worlds. Every delay statement above is relative,
# and none of them is a latency guarantee.

# %% [markdown]
# ## 6. Why PPO failed — the most useful thing in the project
#
# Not a flaw in PPO. At a fixed budget of 3,328 decisions, how often an
# algorithm *updates* is set by its rollout length.

# %%
BUDGET = 3328
LEARNING_STARTS = 1000      # DQN collects this much before its first update


def rollouts(n):
    """Ceiling: SB3 runs a final, truncated rollout at the budget boundary,
    so 3328 steps at n_steps=5 is 666 updates and not 665."""
    return -(-BUDGET // n)


rows = [("PPO", "256 steps", rollouts(256)),
        ("A2C", "5 steps", rollouts(5)),
        ("DQN", "1 step, train every 4",
         (BUDGET - LEARNING_STARTS) // 4)]
print(f"{'algo':6} {'rollout':>21} {'policy updates':>15}")
for algo, roll, upd in rows:
    print(f"{algo:6} {roll:>21} {upd:>15}")
print(f"\nPPO gets {rows[0][2]} policy improvements in the entire budget; "
      f"A2C gets {rows[1][2]}.")

# %% [markdown]
# This was found *after* the experiment, not predicted. It also bounds the
# claim: the finding is about **this budget**, not a general statement that
# A2C dominates PPO.

# %% [markdown]
# ## 7. The figures
#
# Regenerate everything, including the paper's tables, with:
#
# ```bash
# ./comparison/run_comparison.sh
# ```

# %%
fig = os.path.join(HERE, "results", "figures",
                   "Fig3_scenario_comparison_preview.png")
print("exists:" if os.path.exists(fig) else "not generated yet:", fig)
print("\nPalette — grey = no learning, blue = offline RL, warm = online RL:")
for k, v in P.KIND.items():
    print(f"  {k:9} {v}")
