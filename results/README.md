# Frozen results

**The report is built from these files, not from the raw runs.** Everything in
`report/report.pdf` — all 140 numeric claims, both tables, all three figures —
is derived from what is in this folder, which is why the whole study can be
verified in seconds without the simulator:

```bash
cd .. && ./5-analysis/run_comparison.sh    # rebuild every table and figure
cd .. && ./run_all.sh --analysis           # check all 140 claims
```

The per-run model weights and the DQN replay buffers are **not** in git — 194
checkpoints and 27 replay buffers come to about 11 GB, and they reproduce from
the code. These summaries are the reviewable artefact.

---

## The main comparison

| File | What it is |
|---|---|
| `comparison_17.json` | **the single source of truth.** All seventeen scenarios: per-world energy, throughput, fairness, delay and violation rate, plus bootstrap confidence intervals over the fifty evaluation worlds. The table script and both figure scripts read only this, so a number in the report's table cannot disagree with the same number in its figure. Built from 3,700 evaluation episodes. |
| `table_17_scenarios.md` | the same table, readable on GitHub — **start here** |
| `table_17_scenarios.tex` | the LaTeX the report `\input`s. Generated; the banner says so. |
| `table_17_scenarios.csv` | the same, for a spreadsheet |
| `table_online.tex` | the wide version: 41 rows, all four rewards. The report prints only the Equation (1) column. |

## Per-experiment summaries

| File | Experiment | What it holds |
|---|---|---|
| `budget_summary.json` | 2 | the 4× budget grid, with the **entropy traces** — the diagnostic behind Section IV-D. A2C's policy entropy falls to 0.002 of a possible 6.633; PPO's never leaves uniform. |
| `entropy_summary.json` | 2 | the same arm reduced to per-cell scores and entropy endpoints |
| `seeds5_summary.json` | 3 | the five-seed confirmation, per seed and pooled, with the paired test. This is where the headline `4.482 J/Mb/s, 5 of 5 seeds` comes from. |
| `extra_summary.json` | 3 | the intermediate budget points, scored from checkpoints already on disk |
| `control5_summary.json` | 6 | the five-seed control. Compare its `FINAL` row with `seeds5` — this is the file that falsified two claims a one-seed control had licensed. |
| `bandit_summary.json` | 5 | the exhaustive static-action search: 942 episodes, 129.9 kJ, its winner, and the fingerprint match proving that winner is the agent's own action |

## Frozen constants

| File | What it is |
|---|---|
| `reward_constants.json` | the **eight** numbers of Equation (1): three normalisation pairs and the affine rescaling. Fitted once on the offline training split and never recomputed — this is what makes both halves of the study optimise numerically the same objective. Regenerate with `1-environment/freeze_reward_constants.py`. |
| `baseline_map.json` | which stored evaluation directory belongs to which of the nine non-learning baselines |

---

## Reading the numbers

**Energy efficiency is a ratio of means** — mean energy divided by mean
throughput over the fifty worlds — and never a mean of per-episode ratios. The
two differ by Jensen's inequality (19.04 against 19.14 for one cell), and mixing
them would make the rows non-comparable.

**`n` is the number of independent training runs**, not the number of episodes.
A baseline has `n = 1` because it is deterministic given the world. Learned rows
are means over seeds; every row is scored on all fifty worlds.

**Prefer the per-seed values to the pooled mean** in the entropy and control
summaries. Those results are bimodal — a run either reaches the good schedule or
it does not, with a gap of three-quarters of a J/Mb/s and nothing in between —
so the mean describes a value no run actually achieved. The count of seeds that
beat the baseline is the quantity with a stable meaning.

**The evaluation worlds are seeds 90000–90049** and were never trained on.
Training draws from seeds 100–2505, the same worlds the offline dataset was
logged from.
