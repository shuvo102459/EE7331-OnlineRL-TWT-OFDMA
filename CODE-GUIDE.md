# Code guide

The submission scripts in workflow order, with their purpose and entry points.

Each file also carries this description as a banner at the top of itself, followed by the original engineering note recording the measurements and the bugs behind its design. If you are reading the code, you do not need this page — but if you want the shape of the project before you open anything, start here.

### What every file's banner tells you

Each `.py` and `.sh` file opens with the same four headings, so you can answer the same questions about any of them without reading the code:

- **What it is** — the objective, in one or two sentences.
- **Why this file exists** — the problem it solves, and usually the bug or measurement that forced it. This is the part worth reading; most of these files exist because something went wrong once.
- **What it reads, and what it writes** — its inputs, its outputs, and which other files come before and after it in the chain. If you want to know what breaks when you change a file, this is the section to read.
- **How to run it** — the actual command. Files that are imported rather than run say so here instead.

Longer files add a **What happens when it runs, step by step** section between the second and third.

---

## The pipeline

**[`project_paths.py`](project_paths.py)** — the single answer to "where does everything live?". Every script that needs a module from a sibling folder asks this, so the layout is written down once. Two copies of that answer had already drifted apart and produced a false alarm from the very gate meant to prevent false confidence.

**[`run_all.sh`](run_all.sh)** — the whole study in one command, in dependency order: gates, training, evaluation, analysis, report. It is also the quickest way to find out what your machine can and cannot do, because every stage announces whether it ran or skipped and why. `--gates` runs just the verification gates; `--analysis` just rebuilds the tables and re-checks the report, which needs nothing but NumPy.

---

## The MDP — the simulator as a learning environment

These files define *the problem*. Together they turn the ns-3 simulator into
something Stable-Baselines3 can train against, and they guarantee it is the
same problem the offline agents were scored on.

**[`freeze_reward_constants.py`](1-environment/freeze_reward_constants.py)** — computes the eight frozen constants of Equation (1) from the offline training split and writes them to a JSON file.

**[`one_episode.py`](1-environment/one_episode.py)** — runs a single episode and prints one line of JSON -- the quickest way to check the whole stack works.

**[`online_reward.py`](1-environment/online_reward.py)** — Equation (1) of the report, rewritten so it can be computed from a single transition instead of a whole dataset.

**[`reward_presets.py`](1-environment/reward_presets.py)** — the three simpler reward functions inherited from the earlier project, behind one dispatcher shared with Equation (1).

**[`sb3_policy_adapter.py`](1-environment/sb3_policy_adapter.py)** — a thin wrapper that makes a trained Stable-Baselines3 model look like the policy object the published evaluator expects.

**[`twt_online_env.py`](1-environment/twt_online_env.py)** — the ns-3 Wi-Fi simulator presented to Stable-Baselines3 as an ordinary Gymnasium environment, so PPO, A2C and DQN can learn inside it.

**[`reward_functions.py`](1-environment/vendor/reward_functions.py)** — the per-station reward calculation, copied unchanged from the offline project.

**[`scenario4_collect.py`](1-environment/vendor/scenario4_collect.py)** — the bridge to the ns-3 simulator and the state encoder, copied unchanged from the offline project.

---

## Training — one run, and the unattended grid

One file trains a single (algorithm, reward, seed) combination; the rest keep
sixty of those running for days without supervision and bring them back after a
reboot.

**[`pipeline_alive.sh`](2-training/pipeline_alive.sh)** — answers one question -- is anything currently driving the pipeline? -- and exits 0 for yes, 1 for no.

**[`relaunch.sh`](2-training/relaunch.sh)** — the single command that brings the pipeline back up after a reboot, safe to run even if it is already running.

**[`run_ppo_first.sh`](2-training/run_ppo_first.sh)** — scores the already-trained PPO runs before continuing with the rest of the grid, so there is a complete result early.

**[`run_rounds.sh`](2-training/run_rounds.sh)** — drives the training grid in stages so that an interruption always leaves a complete, fair table rather than a half-filled one.

**[`supervise_online.sh`](2-training/supervise_online.sh)** — runs the whole training grid unattended, keeping a fixed number of jobs in flight and surviving reboots.

**[`train_online.py`](2-training/train_online.py)** — trains one combination of (algorithm, reward, seed) and can be stopped and resumed at any point.

---

## Evaluation — the one scorer both halves share

Every number in the results table comes through `offline_evaluate.py`. That is
not an accident of reuse; it is what makes the comparison legitimate.

**[`eval_online.py`](3-evaluation/eval_online.py)** — scores one trained policy on the fifty reserved evaluation worlds, using the published evaluation path.

**[`measure_throughput.sh`](3-evaluation/measure_throughput.sh)** — measures how many decisions per second the simulator can actually deliver, and how that scales with parallel workers.

**[`offline_evaluate.py`](3-evaluation/offline_evaluate.py)** — the published evaluation routine, copied unchanged -- the single scorer both halves of the study share.

**[`run_eval_stage.sh`](3-evaluation/run_eval_stage.sh)** — finds every trained model and scores it on all fifty evaluation worlds, unattended and resumably.

---

## Experiment 1 — learning curves and the cost of learning

**[`check_claims_curves.py`](4-experiments/1-learning-curves/check_claims_curves.py)** — re-derives every number this arm contributes to the report and fails loudly if any of them has drifted.

**[`emit_table_tex.py`](4-experiments/1-learning-curves/emit_table_tex.py)** — writes the LaTeX table of this arm's results straight from the JSON.

**[`finish_curves.sh`](4-experiments/1-learning-curves/finish_curves.sh)** — carries this arm across the finish line without a human present: waits for it to end, then builds the figures and rebuilds the report.

**[`make_figures.py`](4-experiments/1-learning-curves/make_figures.py)** — draws the learning-curve and exploration-cost figures from the stored JSON.

**[`run_curves.sh`](4-experiments/1-learning-curves/run_curves.sh)** — re-runs training with instrumentation turned on, to produce the learning curves and the energy-cost figure.

**[`train_curves.py`](4-experiments/1-learning-curves/train_curves.py)** — the training loop for this arm, with snapshots and per-episode energy logging added.

**[`watch_curves.sh`](4-experiments/1-learning-curves/watch_curves.sh)** — a watchdog that restarts this arm if it stalls, and stops when the arm reaches a terminal state.

---

## Experiment 2 — was it short of data, or short of curiosity?

**[`run_budget.sh`](4-experiments/2-entropy-and-budget/run_budget.sh)** — tests whether the winning agent stopped improving because it ran out of budget or because it ran out of curiosity.

**[`status.sh`](4-experiments/2-entropy-and-budget/status.sh)** — prints where this arm has got to. Read-only and safe to run at any time.

**[`summarize_budget.py`](4-experiments/2-entropy-and-budget/summarize_budget.py)** — collects this arm's runs into one JSON summary, including the entropy traces.

**[`train_budget.py`](4-experiments/2-entropy-and-budget/train_budget.py)** — the training entry point for this arm, which adds the entropy-bonus setting and records the entropy trace.

**[`watch_budget.sh`](4-experiments/2-entropy-and-budget/watch_budget.sh)** — keeps this arm running, and notices the difference between working slowly and not working at all.

---

## Experiment 3 — was the headline real, or one lucky seed?

**[`build_gate.sh`](4-experiments/3-five-seed-confirmation/build_gate.sh)** — proves the simulator still builds before an attempt is spent on it, and repairs the one kind of corruption that cannot repair itself.

**[`eval_extra.sh`](4-experiments/3-five-seed-confirmation/eval_extra.sh)** — scores two checkpoint sets the main run left unscored, using weights already on disk -- no retraining.

**[`run_seeds5.sh`](4-experiments/3-five-seed-confirmation/run_seeds5.sh)** — repeats the winning configuration on five independent seeds, to find out whether the headline result was real or lucky.

**[`sitecustomize.py`](4-experiments/3-five-seed-confirmation/sitecustomize.py)** — the fix for the most expensive bug in the project. Python imports this file by itself at interpreter start, which is the only hook that reaches a spawned child, so `--no-build` finally survives into the ns-3 subprocess. Before it, every episode ran a full build check, four parallel cells corrupted the shared build cache, and 5 h 21 min and 39 attempts produced zero decisions while the status script said "training".

**[`status.sh`](4-experiments/3-five-seed-confirmation/status.sh)** — prints what this arm is doing. Read-only; changes nothing.

**[`summarize_extra.py`](4-experiments/3-five-seed-confirmation/summarize_extra.py)** — summarises the extra checkpoint sets scored by `eval_extra.sh`.

**[`summarize_seeds5.py`](4-experiments/3-five-seed-confirmation/summarize_seeds5.py)** — summarises the five seeds, per seed and pooled, with a paired test against the best offline method.

**[`watch_seeds5.sh`](4-experiments/3-five-seed-confirmation/watch_seeds5.sh)** — keeps this arm alive unattended, restarting it if progress stops.

---

## Experiment 4 — was the win just a finer interface?

**[`alive_h10.sh`](4-experiments/4-control-interval-ablation/alive_h10.sh)** — reports whether this arm is currently being driven. Exits 0 for yes, 1 for no.

**[`check_claims_h10.py`](4-experiments/4-control-interval-ablation/check_claims_h10.py)** — re-derives this arm's numbers from its runs and compares them with the report.

**[`compare_h1_h10.py`](4-experiments/4-control-interval-ablation/compare_h1_h10.py)** — compares the two control intervals as paired per-world differences, and refuses to pool algorithms that disagree in sign.

**[`relaunch_h10.sh`](4-experiments/4-control-interval-ablation/relaunch_h10.sh)** — the one command to restart this arm after a reboot. Safe to run twice.

**[`run_eval_h10.sh`](4-experiments/4-control-interval-ablation/run_eval_h10.sh)** — scores every coarse-interval model on the fifty evaluation worlds.

**[`run_hold10.sh`](4-experiments/4-control-interval-ablation/run_hold10.sh)** — re-trains all three algorithms at the coarser control interval the offline data was logged at -- the fairness check on the whole comparison.

**[`supervise_h10.sh`](4-experiments/4-control-interval-ablation/supervise_h10.sh)** — the unattended work-queue driver for this arm, scoped to its own results directory.

---

## Experiment 5 — why learn at all, if the answer is one fixed action?

**[`bandit_rank.py`](4-experiments/5-static-action-search/bandit_rank.py)** — ranks the surviving actions after each round and prints the shortlist for the next one.

**[`eval_static.py`](4-experiments/5-static-action-search/eval_static.py)** — scores one fixed action on one world, through the same evaluator every other arm uses.

**[`finalize_followon.sh`](4-experiments/5-static-action-search/finalize_followon.sh)** — the unattended last step. It waits for the final duplicate-check cell, re-runs the three gates, and widens one sentence of the disclosures only if the new data agrees with it. If the data disagrees it writes nothing and says so, because rewording a claim whose truth value just changed is a judgement, not a substitution.

**[`followon_a329.sh`](4-experiments/5-static-action-search/followon_a329.sh)** — scores the two actions the search eliminated early on all fifty worlds, to confirm they were the best ones.

**[`progress_poker.sh`](4-experiments/5-static-action-search/progress_poker.sh)** — writes the progress file once per finished episode, so the watchdog can tell slow work from a hang.

**[`relaunch.sh`](4-experiments/5-static-action-search/relaunch.sh)** — brings the search back up after it is killed, using transient systemd units so an editor shutdown cannot take it down again.

**[`run_bandit.sh`](4-experiments/5-static-action-search/run_bandit.sh)** — searches the 380 static actions exhaustively with a successive-halving bandit, to answer 'why not just try them all?'

**[`summarize_bandit.py`](4-experiments/5-static-action-search/summarize_bandit.py)** — prices the search from its own episode files and compares its winner with the agent's policy.

**[`watch_bandit.sh`](4-experiments/5-static-action-search/watch_bandit.sh)** — a progress-based watchdog for the search.

---

## Experiment 6 — a control with as many seeds as the treatment

**[`auto_finalize.sh`](4-experiments/6-entropy-control/auto_finalize.sh)** — waits for the control arm to finish, then runs the finalizer -- so the report completes whether or not anyone is watching.

**[`finalize_control5.sh`](4-experiments/6-entropy-control/finalize_control5.sh)** — folds this arm's results into the report, rebuilds it, re-verifies it and re-collects the deliverables.

**[`run_control5.sh`](4-experiments/6-entropy-control/run_control5.sh)** — trains the control arm on five seeds, so the comparison isn't one seed against five.

**[`summarize_control5.py`](4-experiments/6-entropy-control/summarize_control5.py)** — summarises the control arm per seed and per budget, in the shape the report's entropy table needs.

**[`watch_control5.sh`](4-experiments/6-entropy-control/watch_control5.sh)** — keeps the control arm running, restarting it if progress stops.

---

## Analysis — every table and figure, generated from data

Nothing in the report is typed by hand. These scripts read the stored
evaluation files and emit the tables and figures, so a value in the text and
the same value in a figure have one origin.

**[`aggregate_all.py`](5-analysis/aggregate_all.py)** — builds the wide table: nine baselines plus five offline and three online methods across all four rewards.

**[`analysis_notebook.py`](5-analysis/analysis_notebook.py)** — a readable walkthrough of the main result, written as a cell-separated script that converts to a Jupyter notebook.

**[`analyze_online_grid.py`](5-analysis/analyze_online_grid.py)** — turns a finished grid into the readable summary, including the analysis of algorithm choice against reward choice.

**[`arms.py`](5-analysis/arms.py)** — the list of the seventeen scenarios in one place, plus the loader every analysis script uses to find their results.

**[`build_comparison.py`](5-analysis/build_comparison.py)** — builds the seventeen-scenario comparison into a single JSON file that every table and figure then reads.

**[`emit_table.py`](5-analysis/emit_table.py)** — renders the comparison as LaTeX, CSV and Markdown from the JSON.

**[`emit_ofdma_pairs.py`](5-analysis/emit_ofdma_pairs.py)** — pulls out the four controlled OFDMA pairs. Across the twelve online arms, efficiency and how often a policy enables uplink OFDMA are strongly correlated, but the points sit in three algorithm-shaped clusters, so that correlation cannot tell "OFDMA costs energy" apart from "DQN is bad". These four pairs can: each holds the controller fixed and moves only the OFDMA bit, and the script counts how many of the fifty worlds get worse. The answer is all fifty, in all four.

**[`make_comparison_figures.py`](5-analysis/make_comparison_figures.py)** — draws the figure that compares all seventeen scenarios on the three metrics at once.

**[`make_fig_compare_1col.py`](5-analysis/make_fig_compare_1col.py)** — the single-column version of that comparison, and the one the report actually prints. It draws two uncertainties that are easy to confuse: a filled dot with a bar is the mean over the fifty evaluation worlds and its bootstrap interval, which says how reliably *a trained policy* scores; the open rings behind it are the five individual training seeds, which say how reliably the *algorithm trains*. For A2C and DQN the two agree. For PPO the rings span more than ten J/Mb/s while the bar spans 0.65, which is the whole reason the rings are drawn.

**[`palette.py`](5-analysis/palette.py)** — one colour scheme for every figure and table in the report.

**[`run_comparison.sh`](5-analysis/run_comparison.sh)** — regenerates comparison tables from the frozen summary. Rebuilding the summary and redrawing plots require the original evaluations and plotting helper.

**[`verify_identity.py`](5-analysis/verify_identity.py)** — proves the seventeen scenarios really are comparable -- same network, same worlds, same scorer -- rather than assuming it.

---

**[`paths.py`](5-analysis/paths.py)** — works out where the comparison data is, once, so the analysis scripts cannot disagree about it. The data sits in a different place in a clone of this repository than it did in the live project.

**[`sync_to_report.sh`](5-analysis/sync_to_report.sh)** — copies the generated tables and figures into `report/`, so the report never holds a number anyone typed.

---

## Verification — the gates that can stop the project

These are the files that decide whether the study is a comparison or a
coincidence. Two of them changed what this project was able to claim.

**[`check_report_claims.py`](6-verification/check_report_claims.py)** — checks predefined values against the stored run data and validates the headline comparison in the abstract.

**[`check_claims_online.py`](6-verification/check_claims_online.py)** — refuses to publish a training-grid table unless the manifests, the saved models and the fifty evaluation files per cell actually back every row. Each of the four things it checks has happened here: a budget misreported as 3,066 when the real interaction was 5,336, a round-2 driver about to publish round-1 models, an evaluation stage about to score a half-trained checkpoint, and a queue that starved 7 of 36 cells for three and a half days. Every check is stated over the grid the run was asked for, never over whatever is on disk, which is what the last of those cost.

**[`gate0_imports.py`](6-verification/gate0_imports.py)** — imports every Python file in the repository and fails if any of them cannot find a module that is sitting right there in the tree. It exists because this repository was published with its own entry point unable to import: grouping the files by role broke 26 cross-folder imports, `train_online.py` died instantly on a fresh clone, and every check of the finished results stayed green throughout.

**[`_gate0_probe.py`](6-verification/_gate0_probe.py)** — the subprocess half of Gate 0. It truncates a file to its imports and runs only those, so the test is real without executing modules that write things. A gate must not modify the tree it is checking.

**[`gate_paths.py`](6-verification/gate_paths.py)** — tells the gates where the project's modules and the offline datasets are. The gates were written when every module lived in one folder; this repository groups them by role, and each gate used to work the path out for itself, which is how three end up right and one stays broken.

**[`gate1_reward_identity.py`](6-verification/gate1_reward_identity.py)** — proves the online reward function reproduces, exactly, the reward every offline policy was trained on. Nothing else runs until it passes.

**[`gate1b_preset_identity.py`](6-verification/gate1b_preset_identity.py)** — the same proof as Gate 1, for the other three reward variants.

**[`gate2_env_identity.py`](6-verification/gate2_env_identity.py)** — proves the training environment is the same problem that produced the published results, not a convincing lookalike.

**[`gate3_nonaligned_target.py`](6-verification/gate3_nonaligned_target.py)** — proves a budget that is not a whole number of episodes can still finish -- the livelock that cost 2.5 days.

**[`verify.sh`](report/verify.sh)** — the one command that fact-checks the report. It points the checker above at the frozen run data in `run-data/` and at either version of the report, so a fresh clone can run the archived-data checks without simulating.

---

## The simulator and its Python binding

**[`twt-ofdma-online-simulation.cc`](twt-ofdma-online-simulation.cc)** — the ns-3 scenario: the 802.11ax network, its TWT schedules and OFDMA allocation, and the shared-memory bridge the Python side drives it through.

**[`scenario4_py_binding.cc`](1-environment/vendor/scenario4_py_binding.cc)** — the pybind11 module that lets Python read and write the two shared-memory structs the scenario exposes. Training cannot start without it: `scenario4_collect.py` imports it by name, and an import error here looks like a missing Python package rather than a missing build target. `CMakeLists.txt` builds it into `1-environment/vendor/`, which is the first directory on the path that module searches.

Neither carries a plain-language banner in the project's usual style, on
purpose: their code is byte-identical to the copies the results were produced
with, and that identity is what makes the two halves of the comparison
legitimate, so they ship as they were compiled rather than improved in transit.

The scenario does now open with a short corrective comment — 53 lines, no code
touched — because its own original header describes the MDP of the earlier
paper it was first written for rather than this study's. The difference, and
the one-line command that proves the code underneath is unchanged, are in
[README](README.md) section 2. In short: the C++ side offers the same 380-way
(schedule, assignment) choice it always did; this study's 760 actions, 130
features and 42 decisions per episode are defined on the Python side in
[`twt_online_env.py`](1-environment/twt_online_env.py).

On provenance, since the header cites a paper: that is prior TWT scheduling
work by two of this report's own co-authors, and this scenario implements that
network, so the citation is correct. [README](README.md) section 12 has the
full account.

---

## How to read a file

Every code file opens with the same four-part banner:

```
# # filename
# **What it is:**            one sentence
# ## Why this file exists    the reasoning, in plain language
# ## What happens when it    numbered, for anything that runs as a stage
#    runs, step by step
# ## How to run it           a command you can paste
```

Two files, both C++ and both shipped byte-identical to the copies the results
were produced with, deliberately have no banner; the section above says why.

Below the banner is the file's original engineering note. Those notes are terser and more technical, and they are kept deliberately: they record what was measured, what broke, and why a decision went the way it did. Where a note contradicts the banner above it, the note is the older text and the banner is current.
