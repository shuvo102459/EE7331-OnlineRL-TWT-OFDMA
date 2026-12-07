#!/usr/bin/env python3
# # gate_paths.py
#
# **What it is:** what the gates import to find the code and the offline
# datasets. It is a thin forwarder to `project_paths.py` at the repository
# root, and holds no knowledge of its own.
#
# ## Why this file exists
#
# It used to hold its own copy of the directory list. That copy then fell
# behind the one in project_paths.py -- it was missing `5-analysis/` and the
# experiment folders -- and the consequence was a gate reporting three modules
# "not findable" that import perfectly well in practice. A false alarm from the
# very check written to stop false confidence.
#
# Two lists, one of them stale, in a project whose entire subject is whether
# two things are really the same. So this file keeps the name the gates already
# import and forwards every question to the single list.
#
# ## What happens when it runs, step by step
#
# 1. It walks up from here until it finds `project_paths.py`.
# 2. It imports it and re-exports the four things the gates use:
#    `repo_root`, `add_code_paths`, `offline_datasets`,
#    `require_offline_datasets`, and the `EXIT_INPUTS_ABSENT` code.
#
# ## What it reads, and what it writes
#
# - **Reads** and **writes** nothing. It is `project_paths.py` seen from the
#   gates' folder, so a gate can import the environment and the reward without
#   knowing where they live.
# - **Used by** every `gate*.py` beside it.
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

_d = os.path.dirname(os.path.abspath(__file__))
while _d != os.path.dirname(_d) and not os.path.exists(
        os.path.join(_d, "project_paths.py")):
    _d = os.path.dirname(_d)
if _d not in sys.path:
    sys.path.insert(0, _d)

import project_paths as _pp  # noqa: E402

# One definition, re-exported. Nothing is redefined here on purpose.
CODE_DIRS = _pp.CODE_DIRS
DATASET_SUBPATH = _pp.DATASET_SUBPATH
EXIT_INPUTS_ABSENT = _pp.EXIT_INPUTS_ABSENT
repo_root = _pp.repo_root
add_code_paths = _pp.add_code_paths
offline_datasets = _pp.offline_datasets
require_offline_datasets = _pp.require_offline_datasets
