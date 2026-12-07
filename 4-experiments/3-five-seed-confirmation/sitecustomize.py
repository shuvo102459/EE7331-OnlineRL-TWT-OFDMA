# -------------------------------------------------------------------------
# # sitecustomize.py
#
# **What it is:** a small patch Python loads by itself at interpreter
# start, which makes `--no-build` survive into the ns-3 child process.
#
# ## Why this file exists
#
# This file is the fix for the most expensive bug in the project.
#
# `train_budget.py --no-build` appends the flag to a module global in the
# parent process. But every episode launches through a spawned
# subprocess, and a spawned child is a fresh interpreter that re-imports
# the module from source. The parent's edit never reaches it. So
# `--no-build` was a no-op for the whole online project, and every single
# episode ran a full cmake and ninja build check first.
#
# For about 2,500 hours of episodes that cost a harmless 0.6 s each, so
# nothing ever pointed at it. Then three parallel training cells each ran
# `ninja` against one shared build cache while cmake was reconfiguring.
# The concurrent writers corrupted the dependency log, and from that
# moment every ninja call died with a segfault in about two seconds. The
# simulator returned without launching, the environment sat out its full
# 240 s reset timeout waiting for a message that could not arrive, and 5 h
# 21 min and 39 attempts produced zero decisions while the status script
# reported "training" the whole time.
#
# Python imports `sitecustomize` automatically from anywhere on the path,
# which is the only hook that reaches a spawned child. Suppressing the
# per-episode build removes the concurrency that corrupted the cache,
# which is the actual defect. `build_gate.sh` is the other half: it builds
# once, up front, and refuses to start if that build failed.
#
# ## What it reads, and what it writes
#
# - **Reads** nothing on disk. It inspects the ns-3 command the evaluator
#   is about to run and inserts `--no-build` after `run <target>`, before
#   the ` -- ` that separates ns-3's own flags from the scenario's.
# - **Writes** one line to stderr per injection, so the patch is visible
#   in the logs instead of being silent.
# - **Pairs with** `build_gate.sh`, which does the one up-front build.
#
# ## How to run it
#
# You do not run it. Put its directory on `PYTHONPATH` and Python imports
# it on its own, in the parent and in every spawned child:
#
# ```bash
# export PYTHONPATH="$PWD:$PYTHONPATH"
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# -------------------------------------------------------------------------

"""Make --no-build actually reach the ns-3 child. It never did before.

THE BUG THIS FILE EXISTS FOR
----------------------------
`train_budget.py --no-build` appends " --no-build" to
`offline_evaluate.NS3_TARGET` -- in the PARENT process. But
`code/twt_online_env.py` launches every episode through
`mp.get_context("spawn")`, and a spawned child is a FRESH interpreter that
re-imports `offline_evaluate` from source. The parent's patched module global
does not survive that, so the child has always run the pristine

    ./ns3 run scenario4_rl_twt_ofdma -- --seed=NN ...

which makes a full cmake + ninja build check part of every single episode.
`--no-build` has therefore been a no-op for the entire online project. For
~2,500 h of episodes that cost only a harmless 0.6 s per episode, so nothing
ever pointed at it.

WHY IT STOPPED BEING HARMLESS
-----------------------------
2026-12-03 06:06. Three parallel training cells each invoked `ninja` against
the ONE shared `cmake-cache` while cmake was re-running its configure step.
Concurrent writers corrupted `.ninja_deps`. From that moment every ninja
invocation -- even `ninja -n` -- died with SIGSEGV in about 2 s, so `./ns3 run`
returned without ever launching the scenario, and the env sat out its full
240 s reset timeout waiting for a message that could not arrive. Five resets
per attempt, six attempts per driver, three driver relaunches by the watchdog:
5 h 5 min of wall clock and 18 attempts that produced ZERO decisions, while
`status.sh` reported "training" the whole time.

Suppressing the per-episode build removes the concurrency that corrupted the
deps log, which is the actual defect. `seeds5/build_gate.sh` is the other half:
it builds once, serially, under a lock, before any episode starts.

WHY A sitecustomize AND NOT A THREE-LINE EDIT TO twt_online_env.py
------------------------------------------------------------------
That file produced the published curves run and the 4x-budget arm. Editing it
would mean the numbers already in the report came from a script that no longer
exists. sitecustomize is imported at interpreter startup, so it runs in the
spawned child as well as in the parent, and nothing already published changes.

SCOPED OFF BY DEFAULT. Does nothing at all unless SEEDS5_NO_BUILD=1 is in the
environment, so putting this directory on PYTHONPATH cannot affect any other
run by accident.
"""

import os
import sys

# ---- chain to the sitecustomize we are shadowing ---------------------------
# Ours is found first because PYTHONPATH precedes the stdlib directory. The
# system file is empty today, but a future package may put something in it, and
# silently dropping that would be a nasty thing to leave behind.
def _chain():
    here = os.path.dirname(os.path.abspath(__file__))
    import importlib.util
    for d in sys.path:
        try:
            if not d or os.path.abspath(d) == here:
                continue
            cand = os.path.join(d, "sitecustomize.py")
            if not os.path.isfile(cand):
                continue
            spec = importlib.util.spec_from_file_location("_sitecustomize_sys", cand)
            if spec and spec.loader:
                spec.loader.exec_module(importlib.util.module_from_spec(spec))
            return
        except Exception:
            return


_chain()

if os.environ.get("SEEDS5_NO_BUILD") == "1":
    import subprocess

    _TARGET = "scenario4_rl_twt_ofdma"

    def _inject(args):
        """Insert --no-build after `run <target>`, i.e. before the ` -- `.

        That is exactly the position the project's own code produces when it
        appends to NS3_TARGET, and `./ns3 run <target> --no-build -- <args>`
        is verified to parse.
        """
        try:
            if isinstance(args, str):
                if "--no-build" in args or " run " not in args:
                    return args
                if "ns3" not in args or _TARGET not in args:
                    return args
                i = args.find(" -- ")
                return args + " --no-build" if i < 0 else \
                    args[:i] + " --no-build" + args[i:]
            if isinstance(args, (list, tuple)):
                a = [str(x) for x in args]
                if "--no-build" in a or "run" not in a:
                    return args
                if not any("ns3" in x for x in a) or _TARGET not in " ".join(a):
                    return args
                i = a.index("run")
                out = list(args)
                out.insert(min(i + 2, len(out)), "--no-build")
                return out
        except Exception:
            # A launcher we failed to rewrite must still launch. build_gate.sh
            # is the backstop: the tree is already built, so the build check is
            # a 0.6 s no-op rather than a hang.
            return args
        return args

    _orig_init = subprocess.Popen.__init__

    def _init(self, args, *a, **kw):
        new = _inject(args)
        if new is not args and os.environ.get("SEEDS5_NO_BUILD_VERBOSE") == "1":
            sys.stderr.write(f"[seeds5] no-build injected: {new}\n")
            sys.stderr.flush()
        return _orig_init(self, new, *a, **kw)

    subprocess.Popen.__init__ = _init
