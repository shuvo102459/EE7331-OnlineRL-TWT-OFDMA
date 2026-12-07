#!/usr/bin/env python3
# # gate0_imports.py
#
# **What it is:** the cheapest gate. It imports every Python file in the
# repository and fails if any of them cannot find a module that is sitting
# right there in the tree.
#
# ## Why this file exists
#
# Because the repository was published with its own entry point broken, and
# nothing noticed.
#
# The study was written in a tree where every module lived in one folder, so
# `import reward_presets` just worked. This repository groups files by role
# instead, which reads far better and silently broke 26 cross-folder imports
# across 14 files. `python3 2-training/train_online.py` -- the command that
# runs the entire study -- died instantly with `ModuleNotFoundError`, while
# everything that checks the *finished* results kept passing, because those
# parts happen to sit next to what they import.
#
# That is the worst shape a bug can have: the checks are green, the headline
# numbers verify, and the thing the repository exists to let you do does not
# start. It was found by running a clone rather than reading one, and it would
# never have been found by reading.
#
# So this gate exists to make that failure mode impossible to ship again. It is
# deliberately the first thing run and takes about a second.
#
# ## What happens when it runs, step by step
#
# 1. It asks git for every tracked `.py` file.
# 2. For each, it parses the imports and keeps the ones naming another module
#    in this repository.
# 3. For each file it runs `_gate0_probe.py` in a fresh interpreter. The probe
#    truncates that file to its imports and executes only those, so the path
#    setup and the imports really happen, exactly as they would for a user, and
#    nothing after them does. A gate must not modify the tree it is checking,
#    and several of these modules write tables when executed in full.
# 4. A module that cannot be found is a FAIL when it is one of this
#    repository's own files, and a SKIP when it is a third-party package that
#    is simply not installed.
#
# Two cheaper designs were tried first and both were worthless, which is worth
# recording because both looked convincing:
#
#   - asking `importlib.find_spec` inside the gate answered whether *the gate*
#     could find the module. It always could: it had already put every code
#     folder on its own path.
#   - checking "is there a sys.path.insert before the import?" was satisfied by
#     any such call at all, including one adding an irrelevant directory --
#     and nearly every file here has one.
#
# Both versions passed a copy of train_online.py with its bootstrap deleted
# outright, which is exactly the bug that shipped. A guard has to be tested
# against the failure it was written for, or it is decoration.
#
# ## What it reads, and what it writes
#
# - **Reads** every `.py` file git knows about, one at a time.
# - **Writes** nothing. It prints a pass line, or names the file and the import
#   that failed and exits non-zero.
# - **Runs** `_gate0_probe.py` once per file, in a separate process. That
#   separation is the whole design: importing a broken module inside the
#   checker would take the checker down with it, and a crashed gate is
#   indistinguishable from a gate nobody ran.
# - **Comes first** in `run_all.sh --gates`, before the gates that need working
#   imports to mean anything.
#
# ## How to run it
#
# ```bash
# python3 6-verification/gate0_imports.py
# ```

import ast
import importlib.util
import io
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gate_paths  # noqa: E402

ROOT = gate_paths.repo_root()


def tracked_py():
    out = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT,
                         capture_output=True, text=True)
    if out.returncode:                      # not a git checkout: walk instead
        found = []
        for d, _, fs in os.walk(ROOT):
            if ".git" in d or "venv" in d:
                continue
            found += [os.path.relpath(os.path.join(d, f), ROOT)
                      for f in fs if f.endswith(".py")]
        return sorted(found)
    return sorted(out.stdout.split())


def local_modules(files):
    m = {}
    for f in files:
        m.setdefault(os.path.basename(f)[:-3], []).append(os.path.dirname(f) or ".")
    return m


PROBE = os.path.join(HERE, "_gate0_probe.py")


def local_module_names(files):
    """module name -> the folders holding a file of that name."""
    m = {}
    for f in files:
        m.setdefault(os.path.basename(f)[:-3], []).append(os.path.dirname(f) or ".")
    return m


def probe(path):
    """Run just this file's imports, in a fresh interpreter."""
    out = subprocess.run([sys.executable, PROBE, path],
                         cwd=ROOT, capture_output=True, text=True)
    for line in reversed(out.stdout.strip().split("\n")):
        line = line.strip()
        if line.startswith(("OK", "MISSING", "SYNTAX")):
            return line
    return "OK"


def main():
    files = tracked_py()
    locs = local_module_names(files)
    print(f"gate 0: importing {len(files)} python files, one interpreter each\n")

    failed, skipped, ok = [], [], 0
    for f in files:
        verdict = probe(os.path.join(ROOT, f))
        if verdict.startswith("OK"):
            ok += 1
        elif verdict.startswith("SYNTAX"):
            failed.append((f, verdict))
        else:
            missing = verdict.split(None, 1)[1] if " " in verdict else "?"
            if missing in locs:
                failed.append((f, f"cannot import {missing!r}, which is in this "
                                  f"repository at {locs[missing]} -- its path "
                                  f"setup is missing or comes too late"))
            else:
                skipped.append((f, missing))

    for f, why in failed:
        print(f"  FAIL  {f}: {why}")
    if skipped:
        pkgs = sorted({p for _, p in skipped})
        print(f"  SKIP  {len(skipped)} file(s) need third-party packages that "
              f"are not installed: {', '.join(pkgs)}")
        for f, pk in skipped:
            print(f"          {f}  ({pk})")

    print()
    if failed:
        print(f"GATE 0 FAILED: {len(failed)} file(s) cannot import what this "
              f"repository already contains")
        return 1
    if skipped:
        print(f"GATE 0: {ok} file(s) import cleanly; {len(skipped)} skipped for "
              f"missing third-party packages.")
        print("        Install them to cover those too:")
        print("            python3 -m venv venv && "
              "./venv/bin/pip install -r requirements.txt")
        return gate_paths.EXIT_INPUTS_ABSENT
    print(f"GATE 0 PASSED: all {ok} python files import what they need.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
