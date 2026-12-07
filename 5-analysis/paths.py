#!/usr/bin/env python3
# # paths.py
#
# **What it is:** the one place that answers "where is the comparison data?",
# so the analysis scripts give the same answer and cannot drift apart.
#
# ## Why this file exists
#
# These scripts were written inside the live project, where the data sat in a
# folder next to them. In a fresh clone of this repository it does not: the
# frozen results live in `results/` at the top level, and the raw per-run
# output lives in `run-data/`.
#
# Each script used to compute its own path. Two of them had already started
# disagreeing about which copy of a file was canonical elsewhere in this
# project, and that class of bug is invisible until a number changes in one
# place and not the other. So the path is worked out once, here.
#
# ## What happens when it runs, step by step
#
# 1. `results_dir()` tries, in order: whatever `COMPARISON_RESULTS` is set to,
#    a `results/` folder beside the calling script (the original layout), the
#    repository's own top-level `results/`, and finally the frozen copy under
#    `run-data/comparison/results/`.
# 2. It returns the first one that actually contains `comparison_17.json`.
# 3. If none does, it stops with a message naming every place it looked,
#    rather than failing later with a bare file-not-found.
#
# ## What it reads, and what it writes
#
# - **Reads** nothing itself. It only answers the question "which directory
#   holds `comparison_17.json`?" and hands back the path.
# - **Writes** nothing, except that `write_dir()` creates the output directory
#   if it is missing.
# - **Used by** `emit_table.py`, `emit_ofdma_pairs.py`,
#   `make_comparison_figures.py` and `make_fig_compare_1col.py`. They all import
#   it instead of working the path out themselves, which is the whole point:
#   two scripts that compute a path separately will eventually disagree about
#   it, and the disagreement is invisible until a number changes in one place
#   and not the other.
#
# ## How to run it
#
# It is imported, not run. To force a particular directory:
#
# ```bash
# COMPARISON_RESULTS=/path/to/results python3 5-analysis/emit_table.py
# ```

import os

MARKER = "comparison_17.json"


def candidates(script_file):
    """Every directory that might hold the comparison results, in priority
    order. `script_file` is the calling script's __file__."""
    here = os.path.dirname(os.path.abspath(script_file))
    repo = os.path.abspath(os.path.join(here, ".."))
    out = []
    env = os.environ.get("COMPARISON_RESULTS")
    if env:
        out.append(env)
    out += [
        os.path.join(here, "results"),                        # live project
        os.path.join(repo, "results"),                        # this repo
        os.path.join(repo, "run-data", "comparison", "results"),
    ]
    return out


def results_dir(script_file):
    """The first candidate directory that really holds comparison_17.json."""
    tried = candidates(script_file)
    for d in tried:
        if os.path.exists(os.path.join(d, MARKER)):
            return d
    raise SystemExit(
        "Cannot find %s. Looked in:\n  %s\n\n"
        "Set COMPARISON_RESULTS to the directory that holds it."
        % (MARKER, "\n  ".join(tried)))


def write_dir(script_file):
    """Where generated artefacts go: the results directory that was found,
    unless COMPARISON_OUT overrides it. Kept separate from results_dir so a
    read-only checkout can still regenerate into a scratch folder."""
    d = os.environ.get("COMPARISON_OUT") or results_dir(script_file)
    os.makedirs(d, exist_ok=True)
    return d
