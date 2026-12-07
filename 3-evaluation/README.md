# Evaluation

The evaluator loads a frozen policy and measures it on a specified world. The evaluation driver repeats this process over the reserved seeds.

[`eval_online.py`](eval_online.py) adapts a saved policy for
[`offline_evaluate.py`](offline_evaluate.py), the shared scorer that is also
called by the training environment and the fixed-action experiment.
The scorer drives one world and returns energy, throughput, fairness,
delay, and action statistics. [`run_eval_stage.sh`](run_eval_stage.sh)
schedules a full evaluation sweep. The shared scorer keeps its existing
source and header for provenance.

See the [code guide](../CODE-GUIDE.md) for each file’s connections and expected result.
