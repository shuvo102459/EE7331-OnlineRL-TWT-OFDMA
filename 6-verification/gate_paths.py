#!/usr/bin/env python3
# # gate_paths.py
#
# **What it is:** the one place that tells the gates where the project's Python
# modules live, so all four agree.
#
# ## Why this file exists
#
# The gates were written inside the live project, where every module sat in a
# single `code/` folder. This repository groups the same files by role instead
# -- the MDP in `1-environment/`, the scorer in `3-evaluation/` -- which is far
# easier to read and completely breaks `sys.path.insert(0, "../code")`.
#
# Each gate used to compute that path itself, four times. Fixing it four times
# is how three of them end up right and one stays broken, so the lookup lives
# here and the gates call it.
#
# ## What happens when it runs, step by step
#
# 1. `add_code_paths()` builds the list of directories that might hold the
#    modules: the live project's single `code/` folder, then this repository's
#    `1-environment/`, its `vendor/` subfolder, `2-training/` and
#    `3-evaluation/`.
# 2. Every one that exists goes on `sys.path`.
# 3. It returns the list it added, so a gate can report it when an import still
#    fails.
#
# ## How to run it
#
# It is imported, not run:
#
# ```python
# import gate_paths; gate_paths.add_code_paths()
# ```

import os
import sys

# Relative to the repository root. Order matters only in that the live
# project's layout is tried first, so running inside that tree behaves exactly
# as it always did.
CODE_DIRS = (
    "code",
    "1-environment",
    os.path.join("1-environment", "vendor"),
    "2-training",
    "3-evaluation",
)


def repo_root():
    """The directory holding this file's parent -- the repository root."""
    return os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def add_code_paths():
    """Put every code directory that exists on sys.path; return what was added."""
    root = repo_root()
    added = []
    for d in CODE_DIRS:
        p = os.path.join(root, d)
        if os.path.isdir(p):
            if p not in sys.path:
                sys.path.insert(0, p)
            added.append(p)
    return added


def explain_import_failure(module):
    """A message that names where we looked, instead of a bare ImportError."""
    return (
        "Cannot import %r.\n\nLooked in:\n  %s\n\n"
        "If you moved the code, set PYTHONPATH to the directory holding it."
        % (module, "\n  ".join(add_code_paths() or ["(nothing found)"])))


# ---------------------------------------------------------------------------
# Finding the offline datasets.
#
# Gates 1 and 1b prove the online reward reproduces the offline one, so they
# have to read the offline study's own .npz datasets. Those are hundreds of
# megabytes and belong to the earlier project, so they are not shipped here.
#
# The path used to be hard-coded two directories up, which was right in the
# live project and wrong here -- this repository sits one level deeper, so the
# gates looked for the datasets in a folder that could never contain them and
# reported a missing file even on the machine that had them. So: walk up from
# here until a release-20261115/data/datasets turns up, and let
# OFFLINE_DATASETS override it outright.
# ---------------------------------------------------------------------------

DATASET_SUBPATH = os.path.join("release-20261115", "data", "datasets")


def offline_datasets():
    """The offline datasets directory, or None if it is not on this machine."""
    env = os.environ.get("OFFLINE_DATASETS")
    if env:
        return env if os.path.isdir(env) else None
    d = repo_root()
    for _ in range(6):            # six levels is plenty; stops at the root
        cand = os.path.join(d, DATASET_SUBPATH)
        if os.path.isdir(cand):
            return cand
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None


# Exit code for "the inputs this gate needs are not on this machine", as
# distinct from 1, which means the gate ran and the identity does NOT hold.
# run_all.sh relies on the difference: one is a skip, the other stops the run.
EXIT_INPUTS_ABSENT = 3


def require_offline_datasets(gate_name):
    """Return the datasets directory, or exit 3 with an explanation."""
    d = offline_datasets()
    if d:
        return d
    sys.stderr.write(
        "\n%s needs the offline study's datasets, which are not in this\n"
        "repository: they are several hundred megabytes and belong to the\n"
        "earlier offline project.\n\n"
        "Searched upward from %s for %s\n\n"
        "If you have that project, point this at it:\n"
        "    OFFLINE_DATASETS=/path/to/release-20261115/data/datasets \\\n"
        "        python3 6-verification/%s\n\n"
        "This gate is the only part of the pipeline that needs them. Every\n"
        "number in the report can still be checked without it:\n"
        "    bash report/verify.sh\n"
        % (gate_name, repo_root(), DATASET_SUBPATH, gate_name))
    sys.exit(EXIT_INPUTS_ABSENT)
