# Learning Online or Learning from Logs?

Comparing **PPO, A2C and DQN** against **offline RL** for joint Target Wake Time
and uplink OFDMA scheduling in IEEE 802.11ax.

## Start here

1. Read the [final report](report/extended-version/report-extended.pdf).
   [The PDF at the original path](report/report.pdf) is the same final report.
   The editable final source is in `report/extended-version/`.
2. From this repository, run `bash report/verify.sh` with Python and NumPy.
   The checker compares predefined values with stored results and verifies the
   headline A2C/controller/IQL figures in the abstract.
3. Follow the result through the four files below. The [code guide](CODE-GUIDE.md)
   links to the experiments, verification gates and support scripts.

| Read in order | What it does |
|---|---|
| [`twt_online_env.py`](1-environment/twt_online_env.py) | Wraps the ns-3 simulator as a Gymnasium environment. |
| [`train_online.py`](2-training/train_online.py) | Trains one algorithm, reward configuration and seed. |
| [`eval_online.py`](3-evaluation/eval_online.py) | Evaluates a frozen policy with the shared scorer. |
| [`emit_table.py`](5-analysis/emit_table.py) | Builds the comparison table from the frozen summary. |

Each code entry in the [code guide](CODE-GUIDE.md) explains its purpose,
connections, and expected result. Section overviews are available for
[environment](1-environment/README.md), [training](2-training/README.md),
[evaluation](3-evaluation/README.md), [experiments](4-experiments/README.md),
[analysis](5-analysis/README.md), and [verification](6-verification/README.md).

The three online algorithms share a target of 3,328 decisions. The offline
reference used 85,890 training transitions, stationary logging traffic and
longer action holds. All methods were scored on the same fifty held-out
worlds. A2C achieved **5.64 J/Mb/s**, compared with 8.66 for the hand-designed
controller and 4.91 for IQL. Each fit settled on one fixed action with OFDMA
disabled, and the schedule varied by seed. At four times the budget, two of
five fits beat IQL at the original entropy setting and five of five did so
at the higher setting.

**Author** Ahmed Selim Anwar · **Course** EE 7331 Reinforcement Learning · Texas State University

## Table of contents

1. [What this repository contains](#1-what-this-repository-contains)
2. [Prerequisites](#2-prerequisites)
3. [Quick start](#3-quick-start)
4. [The control problem](#4-the-control-problem)
5. [How the two halves are kept comparable](#5-how-the-two-halves-are-kept-comparable)
6. [The six experiments](#6-the-six-experiments)
7. [Results](#7-results)
8. [The verification gates](#8-the-verification-gates)
9. [Stage times, and what it costs to run](#9-stage-times-and-what-it-costs-to-run)
10. [What went wrong](#10-what-went-wrong)
11. [Repository map](#11-repository-map)
12. [Credits and licence](#12-credits-and-licence)

---

## 1. What this repository contains

The repository includes the simulator scenario, online training and
evaluation code, six experiments, archived results, analysis scripts, and
the report. See [Start here](#start-here) for the grader walkthrough.

## 2. Prerequisites

### The simulator

This builds on an **ns-3.44 + ns3-ai** installation and expects the standard
layout:

```
NS3-project/
└── ns-allinone-3.44/
    └── ns-3.44/
        ├── contrib/ai/                      <- ns3-ai
        ├── scratch/scenario4-rl-agent/      <- the scenario goes here
        └── contrib/ai/examples/MobiCom/twt/
            └── <this repository>
```

The ns-3 scenario is included as
[`twt-ofdma-online-simulation.cc`](twt-ofdma-online-simulation.cc). Its code is
byte-identical to the one the offline half of the study used — which is not a
convenience, it is the point: one simulator, both halves. Prove it without
taking anyone's word:

```bash
tail -n +54 twt-ofdma-online-simulation.cc | md5sum
# 3b00b54879cccfad85eb5776c471d92d
```

Lines 1–53 are a comment block added here, and nothing else differs. It is
there because the file's own original header describes the MDP of the earlier
paper this scenario was first written for — 380 actions over a 208-dimensional
state — and this study drives the same simulator through a wider interface:
760 actions over 130 features, 42 decisions an episode. Those come from the
Python side, in
[`1-environment/twt_online_env.py`](1-environment/twt_online_env.py), which is
where `N_ACTIONS`, `STATE_DIM` and `DECISIONS_PER_EPISODE` are actually
defined.

```bash
# register and build the scenario
mkdir -p $NS3/scratch/scenario4-rl-agent
cp twt-ofdma-online-simulation.cc \
   $NS3/scratch/scenario4-rl-agent/scenario4_rl_twt_ofdma.cc
cd $NS3 && ./ns3 build scenario4_rl_twt_ofdma
```

#### You also need the Python binding

This is the step that is easy to miss, because skipping it produces an error
that looks like a missing Python package rather than a missing build target:

```
ModuleNotFoundError: No module named 'ns3ai_scenario4_py'
```

The agent does not talk to the simulator over a socket. It shares memory with
it, through two C++ structs, and `ns3ai_scenario4_py` is the pybind11 module
that maps those structs into Python. Its source is
[`1-environment/vendor/scenario4_py_binding.cc`](1-environment/vendor/scenario4_py_binding.cc)
and [`CMakeLists.txt`](CMakeLists.txt) builds it:

```bash
# add one line to the CMakeLists.txt in the twt examples directory:
#     add_subdirectory(EE7331-OnlineRL-TWT-OFDMA)
cd $NS3 && ./ns3 build ns3ai_scenario4_py
```

The `.so` is written into `1-environment/vendor/`, which is the first directory
the loader searches, so nothing needs to be installed or put on a path
afterwards.

One warning that is worth repeating from the code: the binding and the scenario
each declare their shared struct from their own compile-time station count.
Nothing checks at runtime that the two agree. If they disagree the shared
segment is read at the wrong stride, every observation is quietly wrong, and the
run still reports success. Rebuild both together, never one alone.

### Python

Python 3.11, in a virtual environment:

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
```

The CPU build of PyTorch is deliberate. The networks are two hidden layers of
128 units; the simulator is the bottleneck by a wide margin and a GPU buys
nothing.

---

## 3. Quick start

From the repository root, with Python and NumPy available:

```bash
bash report/verify.sh
bash 5-analysis/run_comparison.sh
```

The first command reads the archived data. The second regenerates the
comparison tables from the frozen summary and runs the checker again.
It skips raw-data reduction and identity checks when the original
evaluation files are unavailable. Plots can be redrawn when
`FIG_HELPERS_DIR` points to the plotting helper. The built figure PDFs
are included and can be used to rebuild the report with LaTeX.

For a simulator smoke test, complete the [simulator and Python setup](#2-prerequisites),
return to the repository root, and run:

```bash
./venv/bin/python 1-environment/one_episode.py --seed 100
```

The [reproduction guide](README-reproduce.md) lists the original inputs
required by the full pipeline.

## 4. The control problem

One access point, **16 stations**, 20 MHz, nine resource units, four device
classes (IoT sensor, camera, voice assistant, video streamer). An episode is
**42 decisions**, one every 2.048 s of simulated time.

| | |
|---|---|
| **State** | 130 numbers: aggregate throughput and Jain fairness, then 8 features per station (throughput, demand deficit, three buffer-status quantiles, an efficiency ratio, drops, energy) |
| **Action** | **760 discrete** = 2 (OFDMA on/off) × 20 (TWT schedules) × 19 (station-to-group assignments) |
| **Reward** | a weighted sum of a normalised energy term, the per-station reward sum, and Jain fairness over that sum |
| **Metric** | energy per unit delivered throughput, **J/Mb/s** — a ratio of means, never a mean of ratios |

**60% of worlds contain an unannounced load step**, at a random time, with a
random multiplier. A controller tuned for the quiet period is wrong after the
step, and the step is not observable in advance. That is why this is a
reinforcement-learning problem and not an optimisation problem: the dynamics are
unknown and non-stationary.

A tabular representation is impractical for the 130-dimensional state. The
three online learners use neural function approximation.

---

## 5. How the two halves are kept comparable

All methods use the same evaluation worlds (90000–90049), scorer and
simulator. Online and offline models share the reward definition, network
width and discount. The online environment wraps the shared evaluation
loop as a Gymnasium environment. Its policy adapter exchanges observations
and actions with the simulator through a pipe.

Training uses different amounts of data, load conditions and action-hold
intervals. The coarse-interval ablation also changes optimizer-update
counts. The report gives the actual decision budgets and limitations.

## 6. The six experiments

Each lives in its own folder under [`4-experiments/`](4-experiments/) with its
own driver, watchdog and summariser, and writes into its own results directory
so no two arms can overwrite each other.

| # | Experiment | The question it answers |
|---|---|---|
| **1** | [Learning curves](4-experiments/1-learning-curves/) | How does each algorithm improve with interaction, and what does learning cost in joules? |
| **2** | [Entropy and budget](4-experiments/2-entropy-and-budget/) | Did the winner stop improving because it ran out of data, or out of curiosity? |
| **3** | [Five-seed confirmation](4-experiments/3-five-seed-confirmation/) | Was the headline result real, or one lucky seed? |
| **4** | [Control-interval ablation](4-experiments/4-control-interval-ablation/) | Is the win an artefact of the online agent having a finer interface than the logged data? |
| **5** | [Static-action search](4-experiments/5-static-action-search/) | If the winner is one fixed action, why learn at all — why not just try all 380? |
| **6** | [Entropy control](4-experiments/6-entropy-control/) | With the control arm given as many seeds as the treatment, which knob actually matters? |

Experiments 4, 5 and 6 all returned answers that were *unfavourable* to the
headline, and all three are in the report for that reason.

---

## 7. Results

The full table is [`results/table_17_scenarios.md`](results/table_17_scenarios.md)
— seventeen scenarios, 3,700 evaluation episodes, one configuration. The
headline rows:

| Scenario | Type | n | E (J) | Thr. (Mb/s) | **J/Mb/s** |
|---|---|--:|--:|--:|--:|
| IQL | offline | 10 | 103.8 | 21.13 | **4.91** |
| **A2C** | **online** | 5 | 120.3 | 21.33 | **5.64** |
| Dueling+CQL | offline | 10 | 145.5 | 20.07 | 7.25 |
| Static TWT | baseline | 1 | 173.3 | 21.03 | 8.24 |
| Hand-designed | baseline | 1 | 166.5 | 19.22 | 8.66 |
| PPO | online | 5 | 177.7 | 13.15 | 13.51 |
| No TWT, no OFDMA | baseline | 1 | 441.1 | 24.95 | 17.68 |
| DQN | online | 5 | 442.1 | 21.53 | 20.53 |

Four findings worth stating plainly:

- **The efficiency gain is not paid for elsewhere.** A2C delivers *more*
  throughput than the hand-designed controller (21.33 vs 19.22 Mb/s), has the
  **best fairness of all seventeen scenarios**, and a *lower* mean delay. It
  simply spends 120 J instead of 167 J to do it.
- **Algorithm choice explains more of the grid's energy variance than reward
  choice** (η² = 0.873 versus 0.006). The main Eq. (1) checkpoints recorded
  480–520 PPO optimizer steps and 666 for A2C. Rollout length was not
  isolated experimentally.
- **Energy efficiency tracks one variable almost perfectly:** how often a policy
  *enables* uplink OFDMA (Pearson r = **+0.963** across all 32 learned arms).
  IQL turns it off and wins; DQN enables it three-quarters of the time and loses
  by a factor of four. A2C, with no access to the offline dataset, independently
  arrives at the same answer.
- **A budgeted static search reached the same performance tier at 2.85× the cost.** A
  successive-halving bandit over all 380 static actions cost 942 episodes and
  129.9 kJ and found 4.4201 J/Mb/s — statistically indistinguishable from the
  agent's own 4.4093 (*t* = 0.22, *p* = 0.82). It also *eliminated* the best
  action in the whole space at its eight-world stage, because eight worlds
  cannot separate scores that close.

---

## 8. The verification gates

Five gates and a claim checker. They are not decoration — two of them changed
what this project was able to claim, and one of them caught a bug that would
have invalidated everything.

```bash
./run_all.sh --gates     # all five; no full training run, but see the timing note
```

| Gate | What it proves | Why it blocks the pipeline |
|---|---|---|
| **0** | every file can import what it needs | this repository was published with `train_online.py` unable to import at all, while every check of the finished results stayed green |
| **1** | the online reward reproduces the offline one, value for value | if it does not, the two halves optimise different objectives and no amount of careful evaluation repairs it |
| **1b** | the same, for the three preset rewards | a preset that does not reproduce is a column that must not be reported |
| **2** | the environment *is* the published MDP — determinism, state encoding, episode length, action decoding | an action-index mismatch leaves every number plausible and every conclusion wrong |
| **3** | a budget that is not a whole number of episodes still terminates | this exact case livelocked the grid for 2.5 days |

Gate 0 reads every file and takes about a second. Gates 1 and 1b are
arithmetic on stored arrays and also finish in seconds. Gates 2
and 3 drive the real simulator -- Gate 2 replays episodes to prove the
environment is the published MDP, Gate 3 runs a short training job to prove a
non-episode-aligned budget terminates -- so allow tens of minutes for the pair,
not minutes. On a clone without the simulator both skip immediately.

#### What each gate needs, and what a skip means

The gates compare this study against the offline one, so some of them need
inputs that are not in this repository. They say so and exit with status 3,
which `run_all.sh` treats as a skip rather than a failure — a real identity
failure exits 1 and stops the run.

| Gate | Needs | Without it |
|---|---|---|
| 0 | nothing; it reads files rather than running them | always runs. Skips the handful of files needing gymnasium or stable-baselines3 and says which |
| 1, 1b | the offline study's `.npz` datasets (several hundred MB) | exits 3 and names the path it searched; set `OFFLINE_DATASETS` to point at them |
| 2 | the Python environment and the built ns-3 scenario | reports what is missing and how to install it |
| 3 | the same, and it runs a short training job | as above |

Gate 3's training job writes to `results/gate3_nonaligned/`, which is in
`.gitignore` — running the gates does not leave your clone looking modified.

None of them is needed to check the report. `bash report/verify.sh` reads only
the frozen data committed here.

Run the archived-data checker for the submission report:

```bash
bash report/verify.sh
```

It compares predefined numeric values against stored evidence, checks the
headline figures in context in the abstract, and emits notes when an
expected number is absent from the source.

## 9. Stage times, and what it costs to run

Measured on this machine by
[`measure_throughput.sh`](3-evaluation/measure_throughput.sh): **≈0.26 decisions
per second per worker**, with no useful gain past **four** workers. That
measurement is why the budget is 3,328 decisions and not 10⁶ — the experiment is
bounded by simulated wall-clock, not by compute.

| Stage | Wall time | Notes |
|---|---|---|
| One episode (smoke test) | ~2 min | start here |
| One training cell, 3,328 decisions | ~3.6 h | resumable |
| Main grid, 60 cells | days | 4 at a time |
| Evaluation, one policy × 50 worlds | ~35 min | resumable per world |
| Experiment 2 (4× budget) | ~10 h per cell | |
| Experiment 5 (static search) | ~8 h | 942 episodes, 129.9 kJ |
| **Analysis only** | **seconds** | no simulator |

Every stage keeps its state on disk and recomputes what is left when it
restarts, so all of this survives a reboot, a `kill -9` or a hung simulator.
Each arm ships a progress-based watchdog; see section 10 for why they are
progress-based and not process-based.

---

## 10. What went wrong

The report includes its failures as results, and so does this README, because
they are the part most likely to be useful to someone else.

- **A budget livelock cost 2.5 days and 16 of 36 cells.** Progress was credited
  only when an episode finished. An episode is 42 decisions and the target was
  not a multiple of 42, so the last few decisions could never be credited: the
  learner stopped mid-episode, the boundary never came, and the supervisor
  relaunched forever. Gate 3 is the regression test.
- **A watchdog that checks "is the process alive" cannot see a hang.** A driver
  blocked on a dead simulator passes that test indefinitely. Three days went
  this way before every watchdog in the repository was rewritten to require a
  *number to keep rising*.
- **A progress signal has to be written more often than its consumer's
  patience.** One driver wrote progress once per three-hour round against a
  ninety-minute stall threshold, so it was *guaranteed* to be killed while
  healthy — and it was, with 290 episodes completed in the window it was
  declared stalled.
- **A build check inside the inner loop cost 5 h 21 min and produced zero
  decisions.** Four parallel cells each ran `ninja` against one build directory
  and corrupted its dependency cache; after that every build segfaulted in two
  seconds and the launcher returned *without starting the simulator*, so the
  environment just waited out its four-minute timeout, 198 times.
- **Pooling arms whose effects disagree in sign reverses the conclusion.** Our
  own analysis script averaged the control-interval change over three algorithms
  and printed that the coarser interval was *better*. That average was produced
  entirely by DQN climbing off a broken policy; the arm the result rests on got
  worse.
- **A one-seed control licensed two false claims.** Giving the control arm the
  same five seeds as the treatment falsified both, and changed the report's
  conclusion: neither the budget nor the entropy bonus is sufficient alone.
- **`setsid` detaches the session, not the control group.** A run launched with
  `setsid nohup` was still killed when the editor's scope was torn down. Use
  `systemd-run --user` for anything that must outlive its terminal.
- **PPO does not reproduce at its own seed.** Retrained from scratch with the
  same hyperparameters and the same budget, seed 42 gave 6.15 J/Mb/s against the
  19.04 originally recorded — wider than PPO's entire five-seed spread. A2C
  reproduced *exactly* and DQN to within 0.3%, so the defect is PPO's
  sensitivity, not the harness.

---

## 11. Repository map

```
.
├── README.md                       this file
├── README-reproduce.md             step-by-step reproduction
├── CODE-GUIDE.md                   script descriptions, in pipeline order
├── run_all.sh                      the one-stop pipeline
├── requirements.txt                pinned Python dependencies
├── twt-ofdma-online-simulation.cc  the ns-3 scenario (shared with the offline study)
├── CMakeLists.txt
│
├── 1-environment/                  the MDP: env, reward, action table, adapter
│   └── vendor/                     files copied unchanged from the offline project
├── 2-training/                     one run, and the unattended grid driver
├── 3-evaluation/                   the shared scorer and the evaluation stage
├── 4-experiments/                  the six experiments of section 6
├── 5-analysis/                     tables, figures, palette, identity gate
├── 6-verification/                 the verification gates and claim checker
│
├── results/                        frozen summaries -- the report is built from these
├── run-data/                       every run's raw output, frozen (38 MB, no weights)
├── figures/                        the report's figures (PDF and PNG)
└── report/                         extended-version/report-extended.tex and .pdf,
                                    and verify.sh -- the 140-claim fact-checker
```

[`run-data/`](run-data/) holds the archived outputs used by the checker
and describes which original inputs are external to this repository.

Numbered folders are in pipeline order: environment → training → evaluation →
experiments → analysis → verification.

---

## 12. Credits and licence

The offline half of this comparison — the dataset, the five offline policies and
the hand-designed controller — comes from our group's earlier study,
[802.11ax-OfflineRL-TWT-OFDMA](https://github.com/shuvo102459/802.11ax-OfflineRL-TWT-OFDMA).
This repository reuses its simulator and its evaluation routine unchanged, which
is what makes the two halves comparable.

The environment-wrapper structure and the Stable-Baselines3 hyperparameter shape
follow a labmate's related work on 802.11ax TWT scheduling, reused with
permission. No files were copied from it, and none of its data: its MDP is
incompatible with this one.

Course project for **EE 7331 Reinforcement Learning**, Ingram School of
Engineering, Texas State University.

### Licence

Two licences, because there are two kinds of thing in here:

- **the code** is **GPL-2.0-only** — the full text is in [LICENSE](LICENSE).
  This is not an arbitrary pick: the simulator includes ns-3 headers and links
  ns-3 libraries, and ns-3 is GPL-2.0, so a combined work has to be
  distributable on those terms. `LICENSE` is ns-3's own copy of the text,
  byte-for-byte, so there is no ambiguity about which version is meant.
- **the report, the figures and the data** are **CC BY 4.0**. A copyleft code
  licence on a PDF and a pile of measurement JSON would not mean much; what
  those need is attribution.

Which files fall under which, the copyright holders, and the third-party
components are all set out in [NOTICE.md](NOTICE.md).

If you use this work, please cite the report in [`report/`](report/).
