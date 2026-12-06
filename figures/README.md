# Figures

Generated from the stored evaluation data, never drawn by hand — re-running
`../5-analysis/run_comparison.sh` or
`../4-experiments/1-learning-curves/make_figures.py` rebuilds them.

`.pdf` is what the report embeds; `_preview.png` is for reading on GitHub.

| Figure | In the report | What it shows |
|---|---|---|
| `Fig3_scenario_comparison` | **Fig. 2** | all seventeen scenarios on energy efficiency, throughput and fairness at once, sharing one axis — so you can follow a single row across all three and see what a gain in one cost in another |
| `Fig1_learning_curves` | **Fig. 3** | energy efficiency against training interaction, six snapshots per algorithm, against the offline methods drawn as reference lines |
| `Fig2_exploration_cost` | extended version only | cumulative joules burnt while learning, against the 499 kJ spent logging the offline dataset. Cut from the 8-page report for space; its two numbers appear in the concept map and in the text. |
| `Fig4_energy_throughput_plane` | extended version only | the energy–throughput plane with hyperbolae of constant efficiency, which separates rows a single ratio cannot — two scenarios can burn the same 440 J for very different reasons |

## Colours

One scheme across every figure and table, from
[`../5-analysis/palette.py`](../5-analysis/palette.py), and it carries the
argument rather than decorating it:

- **grey** — no learning at all (the nine baselines)
- **blue** — learned **offline** (the five offline algorithms)
- **warm** — learned **online** (the three online algorithms)

A reader who takes in nothing but the colours still sees the three groups the
report compares. The palette is Okabe-Ito, so it stays distinguishable under the
common forms of colour blindness and in greyscale, and the report's LaTeX colour
definitions are generated from the same module — the text and the figures cannot
drift apart.

Bands and bars are 95% bootstrap confidence intervals over the fifty evaluation
worlds (2,000 resamples).
