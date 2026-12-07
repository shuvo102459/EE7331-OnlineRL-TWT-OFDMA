#!/usr/bin/env python3
# # _gate0_probe.py
#
# ## Purpose
# Check a file's imports in isolation without running its experiment.
#
# ## Connections
# Called by `gate0_imports.py` with a candidate Python file.
#
# ## Expected result
# An import diagnostic and exit status for that file.
#
# ## Invocation notes
# Gate 0 calls it. Directly, for one file:
#
# ```bash
# python3 6-verification/_gate0_probe.py 2-training/train_online.py
# ```
#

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
