# Follow-up experiments

These drivers start new runs and require the simulator and the original experiment layout. To inspect existing results, use the archived data or the [report](../report/extended-version/report-extended.pdf).

| Experiment | Question | Driver | Archived data |
|---|---|---|---|
| Learning curves | When did the algorithms improve and how much radio energy did training use? | [`run_curves.sh`](1-learning-curves/run_curves.sh) | [Results](../run-data/curves/) |
| Budget and entropy | How do the scores change with more interactions or a higher entropy coefficient? | [`run_budget.sh`](2-entropy-and-budget/run_budget.sh) | [Results](../run-data/budget/) |
| Five-seed confirmation | Does the result at the higher entropy coefficient repeat across seeds? | [`run_seeds5.sh`](3-five-seed-confirmation/run_seeds5.sh) | [Results](../run-data/seeds5/) |
| Control interval | How do longer action holds affect the comparison? | [`run_hold10.sh`](4-control-interval-ablation/run_hold10.sh) | See the ablation in the report |
| Static action search | What does it cost to find a good fixed schedule by direct evaluation? | [`run_bandit.sh`](5-static-action-search/run_bandit.sh) | [Results](../run-data/bandit/) |
| Five-seed entropy control | How does the original entropy coefficient behave when tested on the same number of seeds? | [`run_control5.sh`](6-entropy-control/run_control5.sh) | [Results](../run-data/control5/) |

See the [code guide](../CODE-GUIDE.md#follow-up-experiments) for the associated workers, checks, and analysis scripts.
