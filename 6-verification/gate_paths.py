#!/usr/bin/env python3
# # gate_paths.py
#
# ## Purpose
# Locate the original datasets and simulator prerequisites for the gates.
#
# ## Connections
# Used by the verification scripts to find offline data and report missing
# inputs consistently.
#
# ## Expected result
# Resolved paths, or the gate's documented skip status when required
# inputs are unavailable.
#
# ## Invocation notes
# It is imported, not run:
#
# ```python
# import gate_paths; gate_paths.add_code_paths()
# ```
#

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
