#!/usr/bin/env python3
# # gate0_imports.py
#
# ## Purpose
# Find broken Python imports caused by repository layout or missing
# dependencies.
#
# ## Connections
# Scans the project scripts and delegates individual checks to
# `_gate0_probe.py`.
#
# ## Expected result
# A summary of successful, failed, and skipped import checks.
#
# ## Invocation notes
# ```bash
# python3 6-verification/gate0_imports.py
# ```
#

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
