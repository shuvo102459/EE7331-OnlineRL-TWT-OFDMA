# Reproducing this study

Three levels, depending on how much time you have and whether you have the
simulator built. Start at level 1 — it is the one that actually checks the
reported numbers, and it takes seconds.

---

## Level 1 — check the results from archived data

From the repository root, use Python with NumPy available. To use an isolated
Python environment:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install numpy
bash report/verify.sh
```

The checker compares predefined values against archived results and validates
the headline comparison in the abstract. Run `bash 5-analysis/run_comparison.sh`
to regenerate the comparison tables and run the checker again. Recomputing
the summary requires the original per-world evaluations. Redrawing plots
requires the plotting helper (`FIG_HELPERS_DIR`). The archived plot PDFs can be
used to rebuild the report with `latexmk` and a TeX distribution.

## Level 2 — verify the experimental setup (minutes, simulator needed)

The gates check imports, reward consistency, environment behavior and
termination at a non-aligned budget. Gates that lack input files or runtime
dependencies report themselves as skipped.

```bash
./run_all.sh --gates
```

| Gate | What it proves |
|---|---|
| 0 | the Python entry points can import their dependencies |
| 1 | the online reward reproduces the offline one, value for value, over the logged dataset |
| 1b | the same, for the three preset rewards |
| 2 | the environment is the published MDP: determinism, state encoding, episode length, action decoding |
| 3 | a budget that is not a whole number of episodes still terminates |

Each gate fails loudly and stops the pipeline. That ordering is the point: a
reward mismatch discovered after sixty training runs would waste all sixty.

A quick end-to-end smoke test of the whole stack — Python starts the simulator,
exchanges 42 decisions with it, and gets sensible numbers back:

```bash
./venv/bin/python 1-environment/one_episode.py --seed 100 --reward eq1
```

---

## Level 3 — reproduce from scratch (days)

### Before you start

Read [README.md section 9](README.md#9-stage-times-and-what-it-costs-to-run).
The simulator delivers about a quarter of a decision per second per worker and
does not speed up past four workers. One training cell is ~3.6 hours; the main
grid is days.

Nothing needs babysitting. Every stage keeps its state on disk and recomputes
what is left when it restarts, so it survives a reboot, a `kill -9` and a hung
simulator. But the machine has to stay on, and **if you are launching from a
terminal inside an editor, use `systemd-run --user`** — `setsid nohup` is not
enough, because it detaches the session but not the control group, and tearing
down the editor's scope kills everything in the group anyway. This cost one run
three-quarters of the way through.

### 1. Build the simulator

```bash
mkdir -p $NS3/scratch/scenario4-rl-agent
cp twt-ofdma-online-simulation.cc \
   $NS3/scratch/scenario4-rl-agent/scenario4_rl_twt_ofdma.cc
(cd "$NS3" && ./ns3 build scenario4_rl_twt_ofdma)
```

Build the Python binding as described in [the prerequisites](README.md#2-prerequisites).
Then run the build check from the repository root:

```bash
./4-experiments/3-five-seed-confirmation/build_gate.sh
```

This exists because of a five-hour failure that produced nothing: parallel
training cells each triggered a build against one shared build directory and
corrupted its dependency cache, after which every build segfaulted in two
seconds *and the launcher returned without reporting an error*.

### 2. Freeze the reward constants

Equation (1) needs normalisation statistics fitted on the offline training
split, so that both halves of the study optimise numerically the same objective.

```bash
./venv/bin/python 1-environment/freeze_reward_constants.py \
    --out results/reward_constants.json
```

These are written once and never recomputed. Fitting them from online
experience instead would give every arm a slightly different reward.

### 3. Train the grid

```bash
./2-training/supervise_online.sh          # or: WORKERS=4 ./2-training/supervise_online.sh
```

Three algorithms × four rewards × five seeds, four at a time, resumable. To
watch it without touching anything:

```bash
./2-training/pipeline_alive.sh            # is anything driving it?
```

After a reboot:

```bash
./2-training/relaunch.sh                  # safe to run twice
```

### 4. Score every policy

```bash
./3-evaluation/run_eval_stage.sh
```

Fifty reserved worlds (seeds 90000–90049) per policy, through the same
`run_episode` every offline row went through. Resumable per world.

### 5. Run the six experiments

Run these drivers in order from the repository root. Some runs use the
seed-42 outputs from the budget sweep.

```bash
bash 4-experiments/1-learning-curves/run_curves.sh
bash 4-experiments/2-entropy-and-budget/run_budget.sh
bash 4-experiments/3-five-seed-confirmation/run_seeds5.sh
bash 4-experiments/4-control-interval-ablation/run_hold10.sh
bash 4-experiments/5-static-action-search/run_bandit.sh
bash 4-experiments/6-entropy-control/run_control5.sh
```

### 6. Rebuild and verify

```bash
./run_all.sh --analysis
```

---

## Or just run everything

```bash
./run_all.sh
```

It does all of the above in dependency order, stops if a gate fails, and
finishes by rebuilding the available analysis artifacts and checking predefined values against the data.

---

## Troubleshooting

**`signal only works in main thread of the main interpreter`**
The ns-3 bridge installs a signal handler and cannot start on a worker thread.
This is why every episode runs in its own child *process*. If you see this, you
have moved the environment onto a thread.

**`boost::interprocess_exception::library_error`**
A second simulator was constructed in the same process. Only one per process —
the loop over worlds belongs in the shell script, not in Python.

**Every build segfaults in about two seconds**
The ninja dependency cache is corrupt, almost certainly from parallel builds
against one build directory. Run `build_gate.sh`, which deletes and rebuilds it.

**A run looks alive but nothing is advancing**
That is the hang this project lost three days to. Check the arm's
`results/progress.txt` — if its counter is not rising, the watchdog will kill
and relaunch the driver. Do not use process existence as a health check.

**A watchdog kills a healthy run**
Its progress signal is being written less often than the stall threshold. The
signal must be written more frequently than the watchdog's patience, and counted
in the unit the watchdog measures.

**`140/140` becomes `139/140`**
A number in the report no longer matches the data. The script names the claim
and both values. Fix the report, or re-run the analysis — do not edit the gate.
