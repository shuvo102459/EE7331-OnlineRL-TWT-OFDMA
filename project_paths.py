#!/usr/bin/env python3
# # project_paths.py
#
# ## Purpose
# Resolve the project's module and dataset locations.
#
# ## Connections
# Imported by drivers and gates that need modules outside their own
# folders.
#
# ## Expected result
# Shared import paths and dataset lookups for the checkout layout.
#
# ## Invocation notes
# It is imported, never run. Any script that needs a sibling folder's module
# starts with the small bootstrap below, which finds this file by walking up
# and then calls it:
#
# ```python
# import os, sys
# _d = os.path.dirname(os.path.abspath(__file__))
# while _d != os.path.dirname(_d) and not os.path.exists(
#         os.path.join(_d, "project_paths.py")):
#     _d = os.path.dirname(_d)
# sys.path.insert(0, _d)
# import project_paths; project_paths.add_code_paths()
# ```
#

import os
import sys

# Directories holding importable modules, relative to the repository root. The
# live project's `code/` comes first so that tree keeps its original behaviour.
CODE_DIRS = (
    "code",
    "1-environment",
    os.path.join("1-environment", "vendor"),
    "2-training",
    "3-evaluation",
    "5-analysis",
    os.path.join("4-experiments", "1-learning-curves"),
    os.path.join("4-experiments", "3-five-seed-confirmation"),
)

# "The inputs this script needs are not on this machine", as distinct from 1,
# which means something was checked and found wrong. run_all.sh skips on 3 and
# stops on 1.
EXIT_INPUTS_ABSENT = 3

DATASET_SUBPATH = os.path.join("release-20261115", "data", "datasets")


def repo_root():
    """The directory this file sits in -- the repository root."""
    return os.path.dirname(os.path.abspath(__file__))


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


def offline_datasets():
    """The offline study's datasets directory, or None if it is not here.

    The path used to be hard-coded a fixed number of directories up, which was
    right in the live project and wrong in this repository -- it looked in a
    folder that could never hold them and reported a missing file even on the
    machine that had them.
    """
    env = os.environ.get("OFFLINE_DATASETS")
    if env:
        return env if os.path.isdir(env) else None
    d = repo_root()
    for _ in range(6):
        cand = os.path.join(d, DATASET_SUBPATH)
        if os.path.isdir(cand):
            return cand
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None


def require_offline_datasets(who):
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
        "        python3 %s\n\n"
        "Every number in the report can still be checked without them:\n"
        "    bash report/verify.sh\n"
        % (who, repo_root(), DATASET_SUBPATH, who))
    sys.exit(EXIT_INPUTS_ABSENT)
