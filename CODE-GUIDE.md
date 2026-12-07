# Code guide

To follow one result, start with the [environment](1-environment/twt_online_env.py),
then open the [trainer](2-training/train_online.py),
[evaluator](3-evaluation/eval_online.py), and
[table generator](5-analysis/emit_table.py). Read the
[report](report/extended-version/report-extended.pdf) alongside the archived
[comparison table](results/table_17_scenarios.md).

Each entry below identifies the file's purpose, how its caller or artifacts
connect to the project, and the expected result. Source headers use the same
three headings. The shared scorer retains its original files and header;
this guide explains how it fits into the workflow.

For a first check, run `bash report/verify.sh` from the repository root with
Python and NumPy. Use [the reproduction guide](README-reproduce.md) for
simulator setup and the original data needed by the full workflow.

## Project entry points

| File | Purpose and connections | Expected result |
|---|---|---|
| [`CMakeLists.txt`](CMakeLists.txt) | Register the simulator scenario and Python binding with ns-3. The parent project includes this file. Its targets are used by the native scenario and `scenario4_collect.py`. | Build targets for the scenario and `ns3ai_scenario4_py`. |
| [`project_paths.py`](project_paths.py) | Resolve the project's module and dataset locations. Imported by drivers and gates that need modules outside their own folders. | Shared import paths and dataset lookups for the checkout layout. |
| [`check_report_claims.py`](report/check_report_claims.py) | Compare predefined report values with the stored evidence. Reads report LaTeX and the comparison and experiment results. report/`verify.sh` selects a checker copy. | A numeric-check tally and diagnostics for mismatches or uncovered claims. |
| [`verify.sh`](report/verify.sh) | Check the report using the archived results. Finds the report LaTeX and frozen data, then passes both paths to `check_report_claims.py`. | A numeric check tally and a nonzero exit status when the checker reports a failure. |
| [`run_all.sh`](run_all.sh) | Coordinate the project's build, verification, experiment, and analysis stages. Calls the shell drivers and report checker. The analysis mode works from the packaged results. | Stage results and a checked report when the available prerequisites allow it. |
| [`twt-ofdma-online-simulation.cc`](twt-ofdma-online-simulation.cc) | Simulate the IEEE 802.11ax network and apply TWT and OFDMA actions. Configured by CMake and driven by `scenario4_collect.py` through the ns3-ai binding. | An exchange of actions and observations and per-episode network measurement files. |

## Simulator environment

The environment turns one ns-3 episode into a sequence of observations, actions, and rewards that a learner can use. See the [section overview](1-environment/README.md).

| File | Purpose and connections | Expected result |
|---|---|---|
| [`freeze_reward_constants.py`](1-environment/freeze_reward_constants.py) | Freeze the reward scale used by the offline training split. Reads the offline dataset and writes the constants loaded by `online_reward.py` and checked by `gate1_reward_identity.py`. | A JSON file with the normalization statistics, affine scale, and source fingerprint. |
| [`one_episode.py`](1-environment/one_episode.py) | Smoke test the Python to ns-3 connection with one episode. Uses `twt_online_env.py` and the selected reward to drive the simulator. | A terminal JSON result with the step count, elapsed time, and energy when the episode completes. |
| [`online_reward.py`](1-environment/online_reward.py) | Compute the shared Eq. (1) reward from a transition or an array of components. Loads the frozen constants from `freeze_reward_constants.py`. `reward_presets.py` and the reward gates use this module. | A scalar or array on the offline reward scale. |
| [`reward_presets.py`](1-environment/reward_presets.py) | Select which reward an online experiment optimizes. Combines `online_reward.py` with the raw reward components supplied by `twt_online_env.py`. `gate1b_preset_identity.py` checks the preset paths. | A callable for Eq. (1) or one of the balanced, energy, and throughput presets. |
| [`sb3_policy_adapter.py`](1-environment/sb3_policy_adapter.py) | Give a trained Stable-Baselines3 policy the interface expected by the shared evaluator. `eval_online.py` loads the model and passes this adapter to `offline_evaluate.py`. | An action for each observation using the configured prediction mode. |
| [`twt_online_env.py`](1-environment/twt_online_env.py) | Expose an ns-3 scheduling episode as a Gymnasium environment. Drives `offline_evaluate.py` in a child process. `train_online.py` and the experiment trainers use its reset and step methods. | Observations, rewards, and decision counts. The final step also exposes the episode metrics. |
| [`reward_functions.py`](1-environment/vendor/reward_functions.py) | Compute each station's reward and the network reward components. Called by `scenario4_collect.py`, `offline_evaluate.py`, and the environment wrapper before it selects its training reward. | The weighted reward or the separate sum, fairness, and network components when requested. |
| [`scenario4_collect.py`](1-environment/vendor/scenario4_collect.py) | Translate between ns-3 observations and the Python scheduling state. Loads `scenario4_py_binding.cc`'s compiled module and supplies the action table and state encoder used by `offline_evaluate.py`. | Encoded observations and scheduling actions for callers, plus dataset output when invoked as a collector. |
| [`scenario4_py_binding.cc`](1-environment/vendor/scenario4_py_binding.cc) | Expose the native shared memory structures to Python. CMake builds it as `ns3ai_scenario4_py`. `scenario4_collect.py` imports the module and the C++ scenario shares the corresponding structures. | A Python extension that reads observations and sends actions to the simulator. |

## Training

The trainer runs one configuration at a time. The supervisors schedule the grid, record progress, and resume work from available checkpoints. See the [section overview](2-training/README.md).

| File | Purpose and connections | Expected result |
|---|---|---|
| [`pipeline_alive.sh`](2-training/pipeline_alive.sh) | Check whether the main experiment pipeline is running. Used when inspecting or relaunching the jobs started by `run_rounds.sh` and its supervisors. | A short status report and an exit status that indicates whether the pipeline is active. |
| [`relaunch.sh`](2-training/relaunch.sh) | Restart the main pipeline and continue from existing records. Checks `pipeline_alive.sh` and starts `run_rounds.sh` in the live training setup. | A resumed background job with a log, or a message that a driver is already running. |
| [`run_ppo_first.sh`](2-training/run_ppo_first.sh) | Evaluate the existing PPO models before the broader grid finishes. Uses the evaluation stage for the PPO cells and passes their results to the grid analysis. | PPO evaluation records and an early table for those cells. |
| [`run_rounds.sh`](2-training/run_rounds.sh) | Train and evaluate the main grid in budget and seed phases. Coordinates `supervise_online.sh`, `run_eval_stage.sh`, and aggregation. It uses saved run records to resume phases. | Verified phase outputs and completion markers for the grid. |
| [`supervise_online.sh`](2-training/supervise_online.sh) | Keep the training queue moving and restart stalled runs. Starts `train_online.py` for the requested algorithm, reward, and seed combinations and watches their progress files. | Per-run checkpoints and logs, with status markers for completed or blocked runs. |
| [`train_online.py`](2-training/train_online.py) | Train or resume one online policy for a specified decision budget. Uses `twt_online_env.py` and `reward_presets.py`. The training supervisor launches it and `eval_online.py` reads its model. | A saved policy and run records for the seed, decisions, and episode energy. |

## Evaluation

The evaluator loads a frozen policy and measures it on a specified world. The evaluation driver repeats this process over the reserved seeds. See the [section overview](3-evaluation/README.md).

| File | Purpose and connections | Expected result |
|---|---|---|
| [`eval_online.py`](3-evaluation/eval_online.py) | Evaluate a saved online policy on a requested world. Adapts a Stable-Baselines3 checkpoint through `sb3_policy_adapter.py` and calls `offline_evaluate.py`. Evaluation drivers call it once per world. | An evaluation JSON file with energy, throughput, fairness, delay, and action statistics. |
| [`measure_throughput.sh`](3-evaluation/measure_throughput.sh) | Measure the simulator throughput available for training. Runs representative simulator work at different worker counts to inform the training supervisor's parallelism. | Timing and decision-rate measurements for the tested worker counts. |
| [`offline_evaluate.py`](3-evaluation/offline_evaluate.py) | Score baselines and trained policies with the shared ns-3 evaluation loop. Uses `scenario4_collect.py` and the reward component code. `twt_online_env.py`, `eval_online.py`, and `eval_static.py` call `run_episode`. | A per-world result with the decisions completed and the measured network metrics. |
| [`run_eval_stage.sh`](3-evaluation/run_eval_stage.sh) | Score the trained main-grid models on the reserved evaluation seeds. Reads checkpoints from the training grid, calls `eval_online.py`, and supplies files to aggregation and verification. | Per-world JSON for completed model and seed pairs, with existing evaluations reused where applicable. |

## Follow-up experiments

Each experiment answers a specific question about the main comparison. Its driver produces records that its analysis tools can check or combine. See the [experiment index](4-experiments/README.md) for the drivers.

### Learning curves

When did the algorithms improve and how much radio energy did training use?

| File | Purpose and connections | Expected result |
|---|---|---|
| [`check_claims_curves.py`](4-experiments/1-learning-curves/check_claims_curves.py) | Check the numbers reported from the learning curves and acquisition-energy runs. Reads snapshots and episode records written by `train_curves.py` and used by `make_figures.py`. | A pass or failure report for the predefined learning-curve claims. |
| [`emit_table_tex.py`](4-experiments/1-learning-curves/emit_table_tex.py) | Prepare the LaTeX table associated with the learning-curve results. Reads stored experiment and comparison results and feeds the report assembly scripts. | Generated LaTeX table rows based on the archived measurements. |
| [`finish_curves.sh`](4-experiments/1-learning-curves/finish_curves.sh) | Finish the learning-curve analysis once training and evaluation end. Waits for `run_curves.sh` output and calls the adjacent figure, table, and verification tools. | Figures, tables, and a completion log for the original run layout. |
| [`make_figures.py`](4-experiments/1-learning-curves/make_figures.py) | Draw the learning curves and cumulative acquisition-energy plots. Reads the checkpoint scores and episode energy logged by `train_curves.py`. The report uses the exported figures. | Plots and their source data for the learning-curve and energy panels. |
| [`run_curves.sh`](4-experiments/1-learning-curves/run_curves.sh) | Run the instrumented training and checkpoint evaluation for the three online methods. Starts `train_curves.py` and schedules evaluation jobs. `watch_curves.sh` monitors its progress. | Per-algorithm snapshots, episode records, and scores over the reserved worlds. |
| [`train_curves.py`](4-experiments/1-learning-curves/train_curves.py) | Train one instrumented policy and record intermediate checkpoints. Uses the shared environment and trainer settings. `run_curves.sh` launches it and `make_figures.py` reads the records. | Checkpoints at specified budgets and an episode log with the energy spent during training. |
| [`watch_curves.sh`](4-experiments/1-learning-curves/watch_curves.sh) | Monitor and recover the learning-curve driver after a stall. Checks progress and completion markers from `run_curves.sh`. | A watchdog log recording progress, relaunches, and completion. |

### Budget and entropy

How do the scores change with more interactions or a higher entropy coefficient?

| File | Purpose and connections | Expected result |
|---|---|---|
| [`run_budget.sh`](4-experiments/2-entropy-and-budget/run_budget.sh) | Run the larger-budget experiment for the selected algorithms and entropy settings. Launches `train_budget.py` and checkpoint evaluations. `summarize_budget.py` reduces the resulting scores. | Training logs, intermediate checkpoints, and evaluation JSON for the budget experiment. |
| [`status.sh`](4-experiments/2-entropy-and-budget/status.sh) | Show progress for the budget and entropy experiment. Reads the manifests, process state, and evaluation files produced by `run_budget.sh`. | A terminal summary of the state of each experiment cell. |
| [`summarize_budget.py`](4-experiments/2-entropy-and-budget/summarize_budget.py) | Compare the budget experiment across checkpoints and configurations. Reads outputs from `run_budget.sh` and supplies summary values for later confirmation and the report checks. | A summary with scores and available entropy data for each budget and configuration. |
| [`train_budget.py`](4-experiments/2-entropy-and-budget/train_budget.py) | Train one policy at an extended budget with the requested entropy coefficient. Reuses the shared environment and trainer code. `run_budget.sh` and follow-up stages use its checkpoints. | A final model, intermediate checkpoints, and logs for the specified run. |
| [`watch_budget.sh`](4-experiments/2-entropy-and-budget/watch_budget.sh) | Watch the extended-budget run for stalled progress. Reads the state produced by `run_budget.sh` and starts the driver again when its recovery criteria are met. | A watchdog log and a resumed run when a recoverable stall occurs. |

### Five-seed confirmation

Does the result at the higher entropy coefficient repeat across seeds?

| File | Purpose and connections | Expected result |
|---|---|---|
| [`build_gate.sh`](4-experiments/3-five-seed-confirmation/build_gate.sh) | Verify that the ns-3 scenario can be built before parallel jobs start. Works with the no-build startup hook in `sitecustomize.py` and is called before training. | A successful build check or a failure that prevents training from starting. |
| [`eval_extra.sh`](4-experiments/3-five-seed-confirmation/eval_extra.sh) | Score the intermediate checkpoints needed for the five-seed comparison. Reads models from the budget and five-seed runs and uses the shared evaluation path. | Evaluation JSON at additional checkpoints for `summarize_extra.py`. |
| [`run_seeds5.sh`](4-experiments/3-five-seed-confirmation/run_seeds5.sh) | Extend the higher-entropy A2C experiment to five training seeds. Uses the extended-budget trainer, the build check, and the evaluator. Its data feeds `summarize_seeds5.py`. | Models, training records, and reserved-world scores for the confirmation arm. |
| [`sitecustomize.py`](4-experiments/3-five-seed-confirmation/sitecustomize.py) | Carry the decision to skip per-episode builds into spawned Python workers. Python loads it at startup when this directory is on `PYTHONPATH`. The five-seed driver sets the opt-in flag after the build check. | With the flag enabled, child processes use the prebuilt ns-3 scenario. |
| [`status.sh`](4-experiments/3-five-seed-confirmation/status.sh) | Show progress for the five-seed confirmation. Reads the status and evaluation outputs from `run_seeds5.sh` and `eval_extra.sh`. | A terminal summary of completed and pending work. |
| [`summarize_extra.py`](4-experiments/3-five-seed-confirmation/summarize_extra.py) | Reduce the extra evaluation checkpoints used in the budget comparison. Reads the per-world JSON written by `eval_extra.sh` and groups it by seed and budget. | A summary of intermediate checkpoint scores. |
| [`summarize_seeds5.py`](4-experiments/3-five-seed-confirmation/summarize_seeds5.py) | Measure whether the higher-entropy result repeats across seeds. Pools the seed 42 budget run with the additional runs from `run_seeds5.sh` and compares their scores with IQL. | Per-seed scores, pooled results, and the count of seeds that beat IQL. |
| [`watch_seeds5.sh`](4-experiments/3-five-seed-confirmation/watch_seeds5.sh) | Watch the five-seed driver and recover from a stall. Reads progress and completion markers from `run_seeds5.sh` and can restart its driver. | A record of progress, relaunches, and completion. |

### Control interval

How do longer action holds affect the comparison?

| File | Purpose and connections | Expected result |
|---|---|---|
| [`alive_h10.sh`](4-experiments/4-control-interval-ablation/alive_h10.sh) | Check whether the coarse-control experiment is running. Used by the hold-10 supervisor and relaunch scripts to inspect the driver. | A status and exit code indicating whether the coarse-control driver is active. |
| [`check_claims_h10.py`](4-experiments/4-control-interval-ablation/check_claims_h10.py) | Check the decision counts and comparison claims for the coarse-control runs. Reads hold-10 manifests and per-world scores and compares them with the matching hold-1 results. | Pass or failure diagnostics for the reported ablation. |
| [`compare_h1_h10.py`](4-experiments/4-control-interval-ablation/compare_h1_h10.py) | Compare fine and coarse control for the same algorithm, training seed, and evaluation world. Pairs results from the main grid with `run_eval_h10.sh` output. | A per-algorithm comparison and paired statistics for the report. |
| [`relaunch_h10.sh`](4-experiments/4-control-interval-ablation/relaunch_h10.sh) | Restart the coarse-control experiment using its existing progress. Consults `alive_h10.sh` and relaunches the original hold-10 supervisor or driver. | A background run that can resume, or a message that it is already active. |
| [`run_eval_h10.sh`](4-experiments/4-control-interval-ablation/run_eval_h10.sh) | Evaluate the held-action policies after coarse-control training. Loads models from `run_hold10.sh` and calls the shared evaluator with the specified hold setting. | Per-world scores tagged by control interval for the paired comparison. |
| [`run_hold10.sh`](4-experiments/4-control-interval-ablation/run_hold10.sh) | Train and evaluate the ten-decision hold ablation. Uses the shared trainer, `run_eval_h10.sh`, and the ablation checks. | Models, reserved-world scores, and a report comparing the two control intervals. |
| [`supervise_h10.sh`](4-experiments/4-control-interval-ablation/supervise_h10.sh) | Monitor the coarse-control driver and relaunch it when needed. Watches `run_hold10.sh` output and uses the hold-10 status checks. | A supervisor transcript and the final ablation status. |

### Static action search

What does it cost to find a good fixed schedule by direct evaluation?

| File | Purpose and connections | Expected result |
|---|---|---|
| [`bandit_rank.py`](4-experiments/5-static-action-search/bandit_rank.py) | Rank the fixed actions that remain after a static search round. Reads evaluation JSON from `eval_static.py` and is called by `run_bandit.sh` between rounds. | A ranking used to select the actions evaluated in the next round. |
| [`eval_static.py`](4-experiments/5-static-action-search/eval_static.py) | Measure one fixed scheduling action on one reserved world. Calls `offline_evaluate.py` for `run_bandit.sh` and `followon_a329.sh`. | A JSON episode result for that action and world. |
| [`finalize_followon.sh`](4-experiments/5-static-action-search/finalize_followon.sh) | Finish the follow-up check on fixed actions after its evaluations are available. Waits for the follow-up results, verifies the comparison, and invokes packaging in the original run layout. | Verification logs and, when the check agrees, updated historical disclosure and deliverable files. |
| [`followon_a329.sh`](4-experiments/5-static-action-search/followon_a329.sh) | Evaluate selected actions that the early static search rounds eliminated. Uses `eval_static.py` on the full set of reserved worlds for the follow-up comparison. | Complete per-world scores for the selected fixed actions. |
| [`progress_poker.sh`](4-experiments/5-static-action-search/progress_poker.sh) | Keep the static search progress marker current when new episodes finish. Reads the growing output from `run_bandit.sh` so `watch_bandit.sh` can distinguish work from a stall. | An updated progress marker and a monitoring log. |
| [`relaunch.sh`](4-experiments/5-static-action-search/relaunch.sh) | Restart the static search's driver and monitors. Uses the existing bandit episode results and launches the original search infrastructure. | A resumed search or a status indicating its components are already active. |
| [`run_bandit.sh`](4-experiments/5-static-action-search/run_bandit.sh) | Run the successive-halving search over the OFDMA-off fixed actions. Calls `eval_static.py` and `bandit_rank.py` in successive rounds. `summarize_bandit.py` reads the episode files. | Per-action evaluations and the finalists retained by the search. |
| [`summarize_bandit.py`](4-experiments/5-static-action-search/summarize_bandit.py) | Measure the energy cost and result of the static action search. Reads the bandit and follow-up evaluation files and compares them with the learned A2C results. | A summary of finalists, search cost, and per-world policy matches. |
| [`watch_bandit.sh`](4-experiments/5-static-action-search/watch_bandit.sh) | Watch the fixed-action search for a lack of progress. Uses the marker maintained by `progress_poker.sh` and can restart `run_bandit.sh`. | A log of observed progress and recovery attempts. |

### Five-seed entropy control

How does the original entropy coefficient behave when tested on the same number of seeds?

| File | Purpose and connections | Expected result |
|---|---|---|
| [`auto_finalize.sh`](4-experiments/6-entropy-control/auto_finalize.sh) | Wait for the five-seed entropy control and trigger its final analysis. Monitors `run_control5.sh` and invokes `finalize_control5.sh` when its requirements are met. | A log and the finalization attempt for the control experiment. |
| [`finalize_control5.sh`](4-experiments/6-entropy-control/finalize_control5.sh) | Check and report the five-seed control once its evaluations finish. Runs `summarize_control5.py` and verification against the historical report layout. | A checked control summary and an explicit status when the results require a manual prose revision. |
| [`run_control5.sh`](4-experiments/6-entropy-control/run_control5.sh) | Repeat the original A2C entropy setting with five seeds. Uses the budget trainer and shared evaluator. `summarize_control5.py` combines the additional seeds with the existing seed 42 run. | Training and evaluation records for a control matched to the higher-entropy treatment. |
| [`summarize_control5.py`](4-experiments/6-entropy-control/summarize_control5.py) | Compare the original entropy setting across budgets and seeds. Combines budget-run seed 42 with the control data from `run_control5.sh`. | Per-seed and pooled control scores with counts below the IQL reference. |
| [`watch_control5.sh`](4-experiments/6-entropy-control/watch_control5.sh) | Watch the original-entropy control for stalled execution. Reads progress and status from `run_control5.sh` and can restart its driver. | A status log recording progress, recovery, and completion. |

## Analysis

Analysis reduces saved episode measurements to tables and figures. The packaged results are enough for the archived-data checks and comparison tables. See the [section overview](5-analysis/README.md).

| File | Purpose and connections | Expected result |
|---|---|---|
| [`aggregate_all.py`](5-analysis/aggregate_all.py) | Summarize the full baseline and learned-policy comparison, including reward variants. Reads stored evaluation JSON for the selected seeds and feeds the phase reports and grid checker. | Aggregate metrics and intervals for the requested table rows. |
| [`analysis_notebook.py`](5-analysis/analysis_notebook.py) | Walk through the seventeen-scenario comparison in executable review cells. Uses the analysis loaders and palette with archived comparison data or evaluations available in the expected layout. | Printed summaries and inline plots. It does not launch a simulator. |
| [`analyze_online_grid.py`](5-analysis/analyze_online_grid.py) | Summarize how algorithm and reward settings affect the online grid. Reads the completed grid tables and evaluation data produced by training and evaluation. | A readable summary of the score and energy patterns across configurations. |
| [`arms.py`](5-analysis/arms.py) | Define the seventeen comparison scenarios and their evaluation inputs. Used by the comparison builder, identity check, and walkthrough to load the expected fitted models and worlds. | A consistent scenario list and evaluation records for callers. |
| [`build_comparison.py`](5-analysis/build_comparison.py) | Combine per-world scores into the seventeen-scenario comparison. Loads scenarios through `arms.py` and writes the data used by `emit_table.py` and the plot scripts. | `comparison_17.json` with scenario metrics, intervals, and comparisons. |
| [`emit_ofdma_pairs.py`](5-analysis/emit_ofdma_pairs.py) | Quantify the score difference in baseline pairs that differ by the OFDMA switch. Reads the frozen comparison through `paths.py` and is called by `run_comparison.sh`. | A LaTeX table and terminal summary for the four paired comparisons. |
| [`emit_table.py`](5-analysis/emit_table.py) | Render the seventeen-scenario comparison in formats a reviewer can read. Reads `comparison_17.json` and supplies files to `run_comparison.sh` and report assembly. | Matching Markdown, CSV, and LaTeX comparison tables. |
| [`make_comparison_figures.py`](5-analysis/make_comparison_figures.py) | Draw the multi-panel scenario comparison and energy-throughput plot. Reads the frozen comparison and uses `palette.py` and the plotting helper. `run_comparison.sh` can invoke it. | Figure files when the plotting helper is available. |
| [`make_fig_compare_1col.py`](5-analysis/make_fig_compare_1col.py) | Draw the compact energy-efficiency comparison with seed-level markers. Reads the frozen scenario summary and the available per-seed results. The analysis runner can invoke it. | A one-column comparison plot with world-level intervals and training-seed spread. |
| [`palette.py`](5-analysis/palette.py) | Keep colors and plot styles consistent between experiment figures. Imported by the learning-curve and comparison plotters. It also prints the LaTeX color definitions when run directly. | Shared color and marker settings for the same model or scenario across plots. |
| [`paths.py`](5-analysis/paths.py) | Locate the stored analysis inputs and the output directory. Imported by the comparison plot and table scripts so they can find the live or packaged data. | Resolved paths to the appropriate results and output directories. |
| [`run_comparison.sh`](5-analysis/run_comparison.sh) | Regenerate the available comparison artifacts and check the report. Calls loaders, table and plot scripts, `sync_to_report.sh`, and report/`verify.sh`. Raw reduction and plotting depend on extra inputs. | Rebuilt tables and a verification result, with diagnostics for stages that were skipped. |
| [`sync_to_report.sh`](5-analysis/sync_to_report.sh) | Copy available generated figures and tables into the report input directory. Called by `run_comparison.sh` after the analysis stages produce their outputs. | A list of synchronized report inputs. The extended report's formatted source table is maintained separately. |
| [`verify_identity.py`](5-analysis/verify_identity.py) | Check the raw comparison's scenario coverage, world mapping, and shared scorer. Uses `arms.py` and the original evaluation inputs. `run_comparison.sh` calls it when those inputs are present. | An identity check report and a success marker when all checks pass. |

## Verification

These checks cover imports, training and evaluation consistency, and the values reported in the paper. Some gates require the original datasets or a working simulator. See the [section overview](6-verification/README.md).

| File | Purpose and connections | Expected result |
|---|---|---|
| [`_gate0_probe.py`](6-verification/_gate0_probe.py) | Check a file's imports in isolation without running its experiment. Called by `gate0_imports.py` with a candidate Python file. | An import diagnostic and exit status for that file. |
| [`check_claims_online.py`](6-verification/check_claims_online.py) | Verify that a published online grid table agrees with the recorded runs. Reads the expected grid, checkpoints, manifests, and evaluation records produced by training and aggregation. | A pass or specific failures for missing, incomplete, stale, or incorrectly attributed evidence. |
| [`check_report_claims.py`](6-verification/check_report_claims.py) | Compare predefined report values with the stored evidence. Reads report LaTeX and the comparison and experiment results. report/`verify.sh` selects a checker copy. | A numeric-check tally and diagnostics for mismatches or uncovered claims. |
| [`gate0_imports.py`](6-verification/gate0_imports.py) | Find broken Python imports caused by repository layout or missing dependencies. Scans the project scripts and delegates individual checks to `_gate0_probe.py`. | A summary of successful, failed, and skipped import checks. |
| [`gate1_reward_identity.py`](6-verification/gate1_reward_identity.py) | Check the reconstructed Eq. (1) reward against the offline data. Uses `online_reward.py`, the frozen constants, and the original training and holdout datasets. | A pass or mismatch report for the reward on both splits. |
| [`gate1b_preset_identity.py`](6-verification/gate1b_preset_identity.py) | Check that the three reward presets reproduce the offline reward values. Uses `reward_presets.py` and the corresponding offline datasets. The main runner invokes it with the other gates. | A pass or mismatch report for each preset, or a skip when its inputs are absent. |
| [`gate2_env_identity.py`](6-verification/gate2_env_identity.py) | Check that the training wrapper reproduces the shared evaluator for a fixed action sequence. Runs `twt_online_env.py` and `offline_evaluate.py` against ns-3 and checks timing, reward components, and held actions. | A pass or mismatch report for observations, rewards, and episode results. |
| [`gate3_nonaligned_target.py`](6-verification/gate3_nonaligned_target.py) | Test that training finishes when its budget ends inside an episode. Launches `train_online.py` on a small non-aligned decision budget and inspects its manifest and progress files. | A pass or failure report identifying whether the final partial episode was counted. |
| [`gate_paths.py`](6-verification/gate_paths.py) | Locate the original datasets and simulator prerequisites for the gates. Used by the verification scripts to find offline data and report missing inputs consistently. | Resolved paths, or the gate's documented skip status when required inputs are unavailable. |
