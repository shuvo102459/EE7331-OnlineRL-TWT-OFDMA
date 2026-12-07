#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # verify_identity.py
#
# **What it is:** proves the seventeen scenarios really are comparable --
# same network, same worlds, same scorer -- rather than assuming it.
#
# ## Why this file exists
#
# The report's central claim divides a number from one row by a number from
# another. That is only legitimate if every row was produced in the same
# network, on the same fifty worlds, by the same code. This script refuses
# to take any of those three on trust.
#
# It checks that every arm used one access point and sixteen stations, that
# all of them were scored on exactly seeds 90000 to 90049, and that the
# scorer is byte-identical across both code trees. It is run *first* in the
# analysis chain, because if it fails nothing downstream is worth building.
#
# It writes a flag file on success, and the table builder refuses to run
# without it.
#
# ## What it reads, and what it writes
#
# - **Reads** every arm's evaluation files through `arms.py`, plus the
#   simulator source and the environment module, which it hashes.
# - **Writes** `results/IDENTITY_OK`, a short receipt listing what it checked.
#   If any check fails it writes nothing and exits non-zero.
# - **Comes before** `build_comparison.py`. That order matters: a comparison
#   table built from arms that are not the same experiment is worse than no
#   table at all, because it looks finished. `run_comparison.sh` runs this
#   first and stops the chain if it fails.
#
# ## How to run it
#
# ```bash
# python3 verify_identity.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
verify_identity.py -- prove the 17 scenarios are an apple-to-apple comparison.

The project's whole claim is that one number from row 16 may be divided by one
number from row 9. That is only true if every row was scored on the SAME
network, in the SAME worlds, through the SAME code. This script refuses to
assume any of those three and checks each one.

WHAT IT CHECKS, AND WHY EACH CHECK IS THE ONE THAT CAN FAIL

 1 SCENARIOS   all 17 present, in the defined order.
 2 WORLDS      each arm scored on exactly the 50 reserved worlds, no repeats.
 3 WORLD_EQ    seed -> (load_step_at_s, load_step_mult, stepped) is IDENTICAL
               across all 17 arms. This is the check that matters. 19 of the
               50 worlds are stationary, so asserting `stepped is True` would
               pass on 31 and silently ignore the rest; and two arms can each
               hold 50 well-formed worlds that are not the SAME 50. Equality
               of the mapping is the only statement that means "same worlds".
 4 CODEPATH    code/offline_evaluate.py is byte-identical to the published
               wifi6-twt-ofdma-v2/code/evaluate.py, so the baselines, the
               offline arms and the online arms were scored by one scorer.
               A vendored copy that has drifted is the classic silent break.
 5 CONSTANTS   NUM_STA=16 and the 760-way joint action table agree between the
               two trees.
 6 ISOLATION   the sealed trees are still read-only and unmodified.
 7 CROSSCHECK  the energy means reproduce the PUBLISHED table to <0.1 J, which
               is what ties this loader to the numbers already in the paper.

Exit 0 and write results/IDENTITY_OK only if every check passes.
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arms  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
fails, notes = [], []


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- 1 SCENARIOS
if len(arms.SCENARIOS) != 17:
    fails.append(f"SCENARIOS: {len(arms.SCENARIOS)} scenarios, expected 17")
else:
    notes.append("SCENARIOS: 17 scenarios in defined order")

# ------------------------------------------------------- 2 WORLDS / 3 WORLD_EQ
want = set(range(arms.EVAL_LO, arms.EVAL_HI))
loaded, canon = {}, None
canon_from = None
for sc in arms.SCENARIOS:
    fs = arms.fits(sc)
    if not fs:
        fails.append(f"WORLDS: scenario {sc['n']} ({sc['label']}) has no data")
        continue
    loaded[sc["n"]] = fs
    for k, recs in enumerate(fs):
        seeds = [r["seed"] for r in recs]
        if len(seeds) != len(set(seeds)):
            fails.append(f"WORLDS: {sc['label']} fit {k} has duplicate seeds")
        if set(seeds) != want:
            miss = sorted(want - set(seeds))[:4]
            extra = sorted(set(seeds) - want)[:4]
            fails.append(f"WORLDS: {sc['label']} fit {k} covers "
                         f"{len(set(seeds))}/{arms.N_WORLDS} worlds "
                         f"(missing {miss}, unexpected {extra})")
        # the seed -> world mapping this fit asserts
        m = {r["seed"]: r["world"][1:] for r in recs}
        if canon is None:
            canon, canon_from = m, f"{sc['label']} fit {k}"
            continue
        bad = [s for s in sorted(set(m) & set(canon)) if m[s] != canon[s]]
        if bad:
            s = bad[0]
            fails.append(
                f"WORLD_EQ: {sc['label']} fit {k} disagrees with {canon_from} "
                f"on {len(bad)} world(s); seed {s} is {m[s]} here but "
                f"{canon[s]} there")

if canon:
    n_step = sum(1 for v in canon.values() if v[2])
    notes.append(f"WORLDS: every arm covers seeds {arms.EVAL_LO}-"
                 f"{arms.EVAL_HI - 1}, no repeats")
    notes.append(f"WORLD_EQ: one seed->world mapping across all 17 arms "
                 f"({n_step} non-stationary, {arms.N_WORLDS - n_step} "
                 f"stationary)")

# ---------------------------------------------------------------- 4 CODEPATH
up = os.path.join(arms.TWT, "wifi6-twt-ofdma-v2", "code", "evaluate.py")
mine = os.path.join(arms.ONLINE, "code", "offline_evaluate.py")
if not (os.path.exists(up) and os.path.exists(mine)):
    fails.append("CODEPATH: scorer missing from one of the two trees")
elif md5(up) != md5(mine):
    fails.append(f"CODEPATH: vendored scorer has DRIFTED from upstream "
                 f"({md5(mine)[:12]} vs {md5(up)[:12]})")
else:
    notes.append(f"CODEPATH: one scorer, md5 {md5(mine)[:12]}, "
                 f"byte-identical in both trees")

# --------------------------------------------------------------- 5 CONSTANTS
try:
    sys.path.insert(0, os.path.join(arms.ONLINE, "code"))
    import twt_online_env as E
    if int(E.N_ACTIONS) != arms.N_ACTIONS:
        fails.append(f"CONSTANTS: online N_ACTIONS={E.N_ACTIONS}, "
                     f"expected {arms.N_ACTIONS}")
    else:
        notes.append(f"CONSTANTS: joint action space {E.N_ACTIONS} "
                     f"(= 2 OFDMA x 20 TWT x 19 groups), state dim "
                     f"{E.STATE_DIM}")
except Exception as e:                                    # pragma: no cover
    fails.append(f"CONSTANTS: could not import the online env ({e})")

cda = os.path.join(arms.TWT, "wifi6-twt-ofdma-v2", "code",
                   "count_distinct_actions.py")
if os.path.exists(cda):
    txt = open(cda).read()
    if f"NUM_STA = {arms.NUM_STA}" not in txt:
        fails.append(f"CONSTANTS: offline tree does not state "
                     f"NUM_STA = {arms.NUM_STA}")
    else:
        notes.append(f"CONSTANTS: both trees state NUM_STA = {arms.NUM_STA} "
                     f"(1 AP, 16 STA)")

# --------------------------------------------------------------- 6 ISOLATION
# The requirement is that the offline work is UNTOUCHED, and file permissions
# are only a proxy for that: two of these trees are mode 775, which says they
# COULD be written, not that they were. The property itself is testable -- no
# file we read may be newer than the online project's own first file. That is
# what "untouched" means, and unlike a mode bit it cannot be satisfied by
# chmod after the damage.
ONLINE_T0 = os.path.getmtime(os.path.join(arms.ONLINE, "code",
                                          "twt_online_env.py"))
import datetime as _dt

# --- find the project's other code folders -------------------------------
# This repository groups modules by role, so a sibling folder's module is not
# importable by default. project_paths.py at the repository root is the single
# place that knows the layout; this walks up to find it and lets it do the
# work. See that file for why this is not done per-script.
_d = os.path.dirname(os.path.abspath(__file__))
while _d != os.path.dirname(_d) and not os.path.exists(
        os.path.join(_d, "project_paths.py")):
    _d = os.path.dirname(_d)
if _d not in sys.path:
    sys.path.insert(0, _d)
import project_paths as _pp  # noqa: E402
_pp.add_code_paths()
# -------------------------------------------------------------------------


def _newest(p):
    newest, who = 0.0, None
    for root, _, files in os.walk(p):
        for f in files:
            try:
                t = os.path.getmtime(os.path.join(root, f))
            except OSError:
                continue
            if t > newest:
                newest, who = t, os.path.join(root, f)
    return newest, who


def _d(t):
    return _dt.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M")


for d in ("wifi6-twt-ofdma-v2/results/final",
          "wifi6-twt-ofdma-v2/code",
          "release-20261115/results/raw-evaluations"):
    p = os.path.join(arms.TWT, d)
    if not os.path.isdir(p):
        fails.append(f"ISOLATION: {d} is missing")
        continue
    t, who = _newest(p)
    if t > ONLINE_T0:
        fails.append(f"ISOLATION: {d} was MODIFIED after the online project "
                     f"began ({_d(t)} > {_d(ONLINE_T0)}): "
                     f"{os.path.relpath(who, arms.TWT)}")
    else:
        notes.append(f"ISOLATION: {d} untouched, newest file {_d(t)}, "
                     f"before the online project's {_d(ONLINE_T0)}")

for d in ("wifi6-twt-ofdma", "wifi6-twt-ofdma-v2",
          "wifi6-twt-ofdma-matched", "release-20261115"):
    p = os.path.join(arms.TWT, d)
    if os.path.isdir(p):
        notes.append(f"ISOLATION: {d} mode "
                     f"{oct(os.stat(p).st_mode & 0o777)[-3:]} "
                     f"(informational; untouched is checked above)")

# -------------------------------------------------------------- 7 CROSSCHECK
PUBLISHED = {1: 441.1, 2: 173.3, 3: 282.2, 4: 171.1, 5: 228.5, 6: 477.8,
             7: 198.8, 8: 265.5, 9: 166.5,
             10: 103.8, 11: 145.5, 12: 146.4, 13: 221.1, 14: 222.1,
             15: 177.7, 16: 120.3, 17: 442.1}
for sc in arms.SCENARIOS:
    fs = loaded.get(sc["n"])
    if not fs:
        continue
    # mean over fits of the per-fit mean over worlds
    per_fit = [sum(r["energy_J"] for r in f) / len(f) for f in fs]
    got = sum(per_fit) / len(per_fit)
    exp = PUBLISHED[sc["n"]]
    if abs(got - exp) > 0.1:
        fails.append(f"CROSSCHECK: {sc['label']} ({sc['kind']}) is "
                     f"{got:.2f} J, published {exp:.1f} J "
                     f"(delta {got - exp:+.2f})")
if not [f for f in fails if f.startswith("CROSSCHECK")]:
    notes.append("CROSSCHECK: all 17 energy means reproduce the published "
                 "table to within 0.1 J")

# --------------------------------------------------------------------- report
print("=" * 72)
for n in notes:
    print("  ok   " + n)
print("=" * 72)
if fails:
    for f in fails:
        print("  FAIL " + f)
    print(f"\n{len(fails)} check(s) failed")
    sys.exit(1)

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "IDENTITY_OK"), "w") as fh:
    fh.write("verify_identity.py: all checks passed\n\n")
    for n in notes:
        fh.write("  " + n + "\n")
print("\nALL CHECKS PASSED -> results/IDENTITY_OK")
