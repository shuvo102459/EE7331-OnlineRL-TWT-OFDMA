#!/usr/bin/env python3
# # paths.py
#
# ## Purpose
# Locate the stored analysis inputs and the output directory.
#
# ## Connections
# Imported by the comparison plot and table scripts so they can find the
# live or packaged data.
#
# ## Expected result
# Resolved paths to the appropriate results and output directories.
#
# ## Invocation notes
# It is imported, not run. To force a particular directory:
#
# ```bash
# COMPARISON_RESULTS=/path/to/results python3 5-analysis/emit_table.py
# ```
#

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
