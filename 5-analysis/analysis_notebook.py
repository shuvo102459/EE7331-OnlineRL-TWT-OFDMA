# # analysis_notebook.py
#
# ## Purpose
# Walk through the seventeen-scenario comparison in executable review
# cells.
#
# ## Connections
# Uses the analysis loaders and palette with archived comparison data or
# evaluations available in the expected layout.
#
# ## Expected result
# Printed summaries and inline plots. It does not launch a simulator.
#
# ## Invocation notes
# Open the `# %%` cells in an editor or convert the file with Jupytext.
# The walkthrough needs the original comparison layout and evaluation files.
# For the packaged comparison tables, use `bash 5-analysis/run_comparison.sh`.

# %% [markdown]
# # Online and offline scheduling results
#
# The cells compare seventeen scenarios on energy efficiency, throughput,
# fairness, and delay. They read archived measurements and use the shared
# scenario definitions and palette. They do not launch ns-3.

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
# ## 1. Check the evaluation worlds
#
# A paired comparison uses the same world parameters for each seed.
# This cell compares matching seeds. The full identity gate also checks
# that every expected seed is present.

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
# The reserved worlds include 19 stationary worlds and 31 with a load
# step. Both kinds enter the comparisons.

# %% [markdown]
# ## 2. Read the archived comparison
#
# This table displays the frozen scenario summary. Its row numbers
# match the numbers in the comparison figures.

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
# ## 3. Check the energy metric
#
# The reported score divides mean station energy by mean throughput.
# This cell compares it with the mean of the individual episode ratios.

# %%
for n in (16, 10, 9):
    r = next(x for x in D["rows"] if x["n"] == n)
    print(f"{r['label']:28} ratio of means {r['J_per_Mbps']:.3f}   "
          f"mean of ratios {r['J_per_Mbps_mean_of_ratios']:.3f}")

# %% [markdown]
# ## 4. Compare policies on paired worlds
#
# The archived paired comparison reports how many worlds favor each
# policy and gives the Wilcoxon result.

# %%
from scipy.stats import wilcoxon

a2c = next(r for r in D["rows"] if r["n"] == 16)
for tag in ("hand_designed", "iql"):
    v = a2c["vs"][tag]
    print(f"A2C vs {v['ref']:28} {v['pct_change']:+7.1f}%   "
          f"better in {v['better_in_worlds']:2d}/{v['n_worlds']} worlds   "
          f"p = {v['p']:.3g}")

# %% [markdown]
# A2C improves energy per throughput over the controller in all 50
# worlds. IQL improves on A2C in all 50.

# %% [markdown]
# ## 5. Compare throughput, fairness, and delay
#
# Check the other metrics alongside energy before interpreting a lower ratio.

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
# A2C has the highest fairness and the second-lowest energy per throughput.
# Its mean delay is lower than the controller’s. Absolute delays remain
# high in this test, and even the always-on baseline misses the delay
# budget on about 24% of its decisions.

# %% [markdown]
# ## 6. Distinguish rollout cadence from optimizer work
#
# This cell estimates rollout cycles from the budget. The values printed
# as policy updates are cadence estimates. PPO performs several minibatch
# updates per rollout. See the report for optimizer steps from checkpoints.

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
# PPO and A2C collect new experience at different intervals. The experiment
# did not isolate rollout length as the cause of PPO’s results.

# %% [markdown]
# ## 7. Locate the figures
#
# This cell looks for a preview in the original analysis directory.
# For the submission, start with the built PDFs in `figures/`.
# From the repository root, `bash 5-analysis/run_comparison.sh` rebuilds
# the tables. Redrawing figures requires the original plotting helper.

# %%
fig = os.path.join(HERE, "results", "figures",
                   "Fig3_scenario_comparison_preview.png")
print("exists:" if os.path.exists(fig) else "not generated yet:", fig)
print("\nPalette — grey = no learning, blue = offline RL, warm = online RL:")
for k, v in P.KIND.items():
    print(f"  {k:9} {v}")
