# `run-data/` — the frozen output of every experiment

This folder is why you can check the report without running anything.

It holds **4,843 files, 38 MB**: the evaluation JSON for every run in the
study, the per-episode logs, and the summary files the report's numbers are
computed from. What it does *not* hold is the two things that made the original
project 11 GB — the 194 trained policy files (about 300 MB) and the 27 DQN
replay buffers (about 400 MB each). Both rebuild from what is here, and neither
is read by anything that produces a number in the report.

## Why freeze it into the repository at all

A report whose claims can only be checked by re-running days of simulation is a
report nobody will check. The alternative — numbers typed into LaTeX and
trusted — is how four invented energy values reached a built PDF earlier in
this project.

So the data comes with the report. From a fresh clone, with nothing installed
but Python and NumPy:

```bash
bash report/verify.sh
```

That re-derives all 140 numbers the report states and compares each one against
the text. It takes a few seconds.

## What is in each folder

| Folder | What it holds |
|---|---|
| `comparison/` | `comparison_17.json` — the master table: all 17 scenarios, 50 worlds each. Every headline number comes from here. |
| `curves/` | The learning-curve runs: PPO, A2C and DQN at seed 42, evaluated at six checkpoints, plus the per-episode energy logs that give the exploration cost. |
| `budget/` | The budget-and-entropy grid: A2C at entropy 0.01 and 0.10, PPO, and stock DQN, all at seed 42. |
| `seeds5/` | The five-seed confirmation of A2C at entropy 0.10. Also holds `summarize_seeds5.py`, which the fact-checker imports so the paper and the check cannot drift apart. |
| `control5/` | The matched five-seed control at entropy 0.01 — the arm that showed the single-seed control had been lying. |
| `bandit/` | The successive-halving search over all 380 static actions: 942 episodes, the per-round evaluations, and the finalists. |
| `results/` | The 50 per-world evaluations of the headline A2C policy, used to count how many evaluation worlds carry a load step. |
| `offline-reference/` | The small slice of the *offline* study this report compares against (see below). |

### A counting trap worth knowing about

`seeds5/results/runs/` contains four run folders, not five, and so does
`control5/`. The fifth seed of each arm is seed 42, which was already trained
in `budget/` and is not duplicated. The summary JSON in each folder pools all
five. If you count folders and get four, nothing is missing.

## `offline-reference/`

Two things in the report are claims about the *offline* half of the comparison,
so their source is the earlier study rather than this one. Rather than make you
clone that project too, the two arrays involved are copied here:

- `logging-energy/` — the `energy_mj` array from each of the two offline
  datasets, lifted out verbatim: same float32 values, same length, with the
  40 MB of states and actions that nothing here reads left behind. These sum to
  the **499,176 J** the report gives as the cost of logging the offline
  dataset, which is the comparison's largest single number.
- `seeds10_matched/` — the 500 per-world evaluations of the offline IQL policy,
  which give the **12.72 distinct actions per episode** that A2C's single
  action is measured against.

If you also have the offline project checked out beside this one, the checker
finds the originals there instead and gets the same answers.

## Can I trust that this is the real output?

Check it against the report rather than taking anyone's word. Two runs matter:

```bash
bash report/verify.sh                               # the 8-page report
REPORT=report/extended-version bash report/verify.sh  # the longer version
```

Both print `140/140 numeric claims match the data`. The short one also prints
18 lines marked NOTE, each naming a claim the checker knows how to test that is
no longer in the text — those are the passages cut to meet the eight-page
limit. The longer version prints **no** NOTEs at all, which is the evidence
that the cuts removed whole claims cleanly rather than leaving reworded or
broken ones behind.
