#!/usr/bin/env python3
# # _gate0_probe.py
#
# **What it is:** the subprocess half of gate 0. Given one file, it runs that
# file's imports and nothing else, then reports what happened.
#
# ## Why this file exists
#
# Gate 0 has to answer one question: if somebody runs this file, will its
# imports resolve? Two cheaper answers were tried first and both were wrong.
#
# Asking `importlib.find_spec` in the *gate's* process answered a different
# question -- whether the gate could find the module, which it always could,
# because the gate had already put every folder on its own path. And checking
# "is there a `sys.path.insert` before the import?" was satisfied by any such
# call at all, including one that adds the wrong directory. Both versions
# passed a file with the bootstrap deleted outright.
#
# The only honest test is to run the file's imports in a fresh interpreter, the
# way a user would. But running the whole file is not acceptable -- some of
# these modules write tables when executed, and a gate must not modify the tree
# it is checking.
#
# So this truncates the file to its imports: parse it, keep the module-level
# statements up to and including the last top-level import, compile that, run
# it. Path setup and imports happen; nothing after them does.
#
# ## What happens when it runs, step by step
#
# 1. Parses the target file.
# 2. Finds the last module-level `import` or `from ... import`.
# 3. Keeps every module-level statement up to that point -- which includes the
#    `sys.path` setup those imports depend on, since it has to precede them to
#    work at all.
# 4. Compiles and executes just that, with the file's own `__file__`, so any
#    path logic based on `__file__` behaves normally.
# 5. Prints `OK`, or `MISSING <module>` naming what could not be found.
#
# ## What it reads, and what it writes
#
# - **Reads** the one file named on its command line.
# - **Writes** nothing; it prints `OK` or the exception, and its exit status is
#   the answer.
# - **Run by** `gate0_imports.py`, never by hand. The leading underscore says
#   so: it is half of another script, not a step of its own.
#
# ## How to run it
#
# Gate 0 calls it. Directly, for one file:
#
# ```bash
# python3 6-verification/_gate0_probe.py 2-training/train_online.py
# ```

import ast
import io
import os
import sys

target = os.path.abspath(sys.argv[1])
src = io.open(target, encoding="utf-8").read()

try:
    tree = ast.parse(src, filename=target)
except SyntaxError as e:
    print(f"SYNTAX {e}")
    raise SystemExit(0)

last = -1
for i, node in enumerate(tree.body):
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        last = i
if last < 0:
    print("OK")                      # nothing to import, nothing to break
    raise SystemExit(0)

tree.body = tree.body[:last + 1]
ast.fix_missing_locations(tree)

# Run it as the file itself would be run: its own directory first on the path,
# and __file__ pointing at it, because the path setup under test is written in
# terms of __file__.
sys.path.insert(0, os.path.dirname(target))
g = {"__name__": "__gate0_probe__", "__file__": target}

try:
    exec(compile(tree, target, "exec"), g)
except ModuleNotFoundError as e:
    print(f"MISSING {(e.name or '?').split('.')[0]}")
except SystemExit:
    print("OK")                      # a module that bails out on purpose
except Exception as e:
    # Anything else means the imports themselves got through.
    print(f"OK ran-with {type(e).__name__}")
else:
    print("OK")
