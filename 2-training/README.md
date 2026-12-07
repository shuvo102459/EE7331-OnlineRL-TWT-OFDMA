# Training

The trainer runs one configuration at a time. The supervisors schedule the grid, record progress, and resume work from available checkpoints.

[`train_online.py`](train_online.py) is the starting point for one policy.
[`supervise_online.sh`](supervise_online.sh) schedules runs, and
[`run_rounds.sh`](run_rounds.sh) coordinates the training and evaluation phases.
A run produces a model checkpoint and records for its decision budget and
progress. The [evaluation stage](../3-evaluation/run_eval_stage.sh) reads the
model. Grid launchers and recovery scripts depend on the original run layout;
see [the reproduction guide](../README-reproduce.md).

See the [code guide](../CODE-GUIDE.md) for each file’s connections and expected result.
