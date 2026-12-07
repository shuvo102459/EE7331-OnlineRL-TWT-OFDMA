#!/usr/bin/env python3
# -------------------------------------------------------------------------
# # check_claims_online.py
#
# **What it is:** the gate that refuses to let a training-grid table be
# published unless the files on disk actually back every row of it.
#
# ## Why this file exists
#
# A results table is a claim. The per-cell manifests, the saved model
# archives and the fifty evaluation files per cell are the evidence. The
# four things this script checks are not hypothetical. Each one happened
# here and each one would have put a wrong number in the report.
#
# A ledger once credited decisions only at episode boundaries, so a cell
# reported a budget of 3,066 while its real interaction was 5,336. A
# second-round driver would have published first-round models under a
# second-round label, because nothing cleared the done marker. An
# evaluation stage would have scored a half-trained checkpoint, because
# `model.zip` exists from 256 agent steps onward. And a queue starved 7 of
# 36 cells for three and a half days with no component objecting, because
# the checks walked the directories that happened to exist instead of the
# grid that was promised.
#
# That last one is why every check here is stated over the grid the run
# was asked for, built from `--algos`, `--rewards` and `--seeds`, and never
# over whatever is lying on disk.
#
# ## What it reads, and what it writes
#
# - **Reads** the table JSON named by `--table`, each cell's
#   `manifest.json`, the `num_timesteps` recorded inside each `model.zip`,
#   and the `eval_h*_s*.json` scores for every cell in the expected grid.
# - **Writes** nothing. It reports to the terminal and sets its exit
#   status, so a caller can stop before publishing.
# - **Called by** `2-training/run_rounds.sh` after a round finishes.
# - **Not reusable** for the control-interval ablation or the learning
#   curves. Those have their own gates, `check_claims_h10.py` and
#   `check_claims_curves.py`, and the reasons are written at the top of
#   each.
#
# ## How to run it
#
# ```bash
# python3 check_claims_online.py \
#     --table results/tables/table_all_s3_round_3328.json --target 3328
# ```
#
# Exit 0 means every check passed. Exit 1 means at least one failed, and
# nothing should be reported from a table that fails.
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# -------------------------------------------------------------------------

"""
check_claims_online.py -- verify a published online table against the evidence.

A table is a CLAIM. The manifests, the model files and the 50 evaluation json
per cell are the EVIDENCE. This script refuses the claim unless the evidence
supports it, and it exists because every failure it checks for has actually
happened in this project:

  * a ledger that credited decisions only at episode boundaries, so a run's
    reported budget was 3,066 while its true interaction was 5,336 (check
    BUDGET + HOLD_IDENTITY);
  * a round-2 driver that would have published round-1 models under a round-2
    label, because nothing cleared RUN_DONE (check FRESHNESS);
  * an evaluation stage that would have scored a half-trained checkpoint,
    because model.zip exists after 256 agent steps (check BUDGET);
  * a queue that starved 7 of 36 cells for 3.5 days without any component
    objecting, because the checks walked the directories that existed instead
    of the grid that was promised (check GRID).

Every check is therefore stated over the EXPECTED GRID, enumerated from
--algos/--rewards/--seeds, never over whatever happens to be on disk.

    python code/check_claims_online.py --table results/tables/table_all_s3_round_3328.json \
                                       --target 3328

Exit 0 = every check passed. Exit 1 = at least one failed; nothing is reported
from a table that fails.
"""
import argparse
import glob
import json
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TWT = os.path.abspath(os.path.join(ROOT, ".."))
RUNS = os.path.join(ROOT, "results", "runs")

# The reserved evaluation worlds, and the worlds training is allowed to draw
# from. These two ranges must never intersect: an evaluation seed that was
# trained on turns a generalisation claim into a memorisation claim.
EVAL_LO, EVAL_HI = 90000, 90050
TRAIN_LO, TRAIN_HI = 100, 2506
EPISODE_STEPS = 42


class Report:
    def __init__(self):
        self.checks = []

    def add(self, name, ok, detail=""):
        self.checks.append((name, bool(ok), detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""),
              flush=True)

    @property
    def failed(self):
        return [c for c in self.checks if not c[1]]


def cells(algos, rewards, seeds):
    for a in algos:
        for r in rewards:
            for s in seeds:
                yield a, r, s, f"{a}_{r}_s{s}"


def canonical_worlds():
    """The seed -> world map the SEALED offline arm and the 9 baselines were
    scored on.

    The 50 reserved evaluation seeds are NOT uniform: the load step is a
    deterministic function of the seed, and 19 of the 50 draw no step at all
    (`load_step_at_s == -1.0`). Measured across the sealed release, the same 19
    seeds are stationary in every baseline directory and every offline fit --
    so "stepped" is a property of the WORLD, not of the arm being scored.

    That makes this the env-identity gate of the whole comparison. If the
    online arm's worlds differed from the sealed arm's by one seed, the online
    rows would not be comparable with the offline rows no matter how carefully
    everything else was matched, and no other check in this file would notice.
    Requiring `stepped is True` everywhere -- the obvious check, and the one
    written here first -- would have been WRONG: it fails 19 of every 50
    correct episodes and says nothing about comparability.
    """
    cfg = json.load(open(os.path.join(ROOT, "data", "baseline_map.json")))
    bs = cfg["baselines"]
    ref = next((b for b in bs if b.get("reference")), bs[0])
    out = {}
    for f in glob.glob(os.path.join(TWT, ref["dir"], "*.json")):
        try:
            j = json.load(open(f))
        except Exception:
            continue
        s = j.get("seed")
        if s is None:
            continue
        out[s] = world_key(j)
    return ref["label"], out


def world_key(j):
    at = j.get("load_step_at_s")
    return (j.get("stepped"),
            round(at, 2) if isinstance(at, (int, float)) else at,
            j.get("load_step_mult"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--target", type=int, required=True,
                    help="the decision budget this table claims on its x-axis")
    ap.add_argument("--algos", default=os.environ.get("ALGOS", "ppo a2c dqn"))
    ap.add_argument("--rewards", default=os.environ.get(
        "REWARDS", "eq1 balanced energy throughput"))
    ap.add_argument("--seeds", default=os.environ.get("SEEDS", "42 43 44"))
    ap.add_argument("--hold", type=int, default=1)
    a = ap.parse_args()

    algos = a.algos.split()
    rewards = a.rewards.split()
    seeds = a.seeds.split()
    grid = list(cells(algos, rewards, seeds))
    rep = Report()

    print(f"verifying {a.table}")
    print(f"  grid   ({' '.join(algos)}) x ({' '.join(rewards)}) x ({' '.join(seeds)})"
          f" = {len(grid)} cells")
    print(f"  target {a.target} decisions/run, hold={a.hold}")
    print()

    # ── 1. GRID: every promised cell exists ─────────────────────────────────
    missing = [n for _, _, _, n in grid
               if not os.path.exists(os.path.join(RUNS, n, "manifest.json"))]
    rep.add("GRID every promised cell has a manifest",
            not missing,
            f"{len(missing)} missing: {' '.join(missing[:6])}" if missing else
            f"{len(grid)}/{len(grid)} present")

    mans = {}
    for _, _, _, n in grid:
        p = os.path.join(RUNS, n, "manifest.json")
        if os.path.exists(p):
            try:
                mans[n] = json.load(open(p))
            except Exception as e:
                rep.add(f"MANIFEST {n} parses", False, repr(e))

    # ── 2. BUDGET: the ledger reaches the claimed x-axis ────────────────────
    short = [f"{n}={mans[n].get('decisions_done', 0)}" for n in mans
             if mans[n].get("decisions_done", 0) < a.target]
    rep.add(f"BUDGET every cell credited >= {a.target} decisions",
            not short,
            f"{len(short)} short: {' '.join(short[:6])}" if short else
            f"min={min((mans[n]['decisions_done'] for n in mans), default=0)}")

    # ── 3. HOLD_IDENTITY: at hold=1, one agent step is one decision ─────────
    # The livelock bug made these two diverge silently: 5,336 true agent steps
    # against 3,066 credited decisions. Equality is the whole guarantee that
    # the budget is the real interaction count.
    bad = [f"{n}: {mans[n].get('agent_steps_done')}!={mans[n].get('decisions_done')}"
           for n in mans
           if mans[n].get("hold", 1) == 1
           and mans[n].get("agent_steps_done") != mans[n].get("decisions_done")]
    rep.add("HOLD_IDENTITY agent_steps_done == decisions_done at hold=1",
            not bad, f"{len(bad)} mismatched: {' '.join(bad[:4])}" if bad else
            f"{len(mans)} cells agree")

    badhold = [n for n in mans if mans[n].get("hold") != a.hold]
    rep.add(f"HOLD every manifest records hold={a.hold}",
            not badhold, f"{len(badhold)}: {' '.join(badhold[:6])}" if badhold else "")

    # ── 3b. CKPT_DRIFT: the ledger and the weights agree on how far it got ──
    # THE REBOOT WINDOW. LiveProgress._on_step checkpoints in the order
    # progress.txt -> model.zip (-> replay_buffer.pkl) -> manifest.json, each by
    # atomic os.replace. A crash between the weights and the manifest therefore
    # leaves them disagreeing, and the resume believes the MANIFEST: it rotates
    # the seed pool by manifest["episodes_done"], so the run re-draws the very
    # worlds the saved weights already trained on, and still stops at the
    # claimed budget. The result is a cell that silently experienced MORE than
    # the budget on its x-axis, with some worlds seen twice -- an overclaim on
    # exactly the sample-budget axis this comparison is built on.
    #
    # The window is ~1.2s (DQN, which also writes a 200k replay buffer) out of a
    # ~15min checkpoint interval, i.e. ~0.14% per in-flight cell per hard stop.
    # Measured 2026-11-24 over all 33 cells then on disk, including the ones
    # that survived the 2026-11-17 and 2026-11-19 reboots: zero drift. So this
    # is a gate, not a known defect -- and it is a gate rather than a reordering
    # of the live checkpoint path because it catches BOTH directions and costs
    # a run in flight nothing.
    #
    # SB3 keeps its own step counter in model.zip's "data" member, so the
    # weights' view is readable with zipfile+json, needing neither torch nor an
    # SB3 import.
    drift, unread = [], []
    for _, _, _, n in grid:
        mz = os.path.join(RUNS, n, "model.zip")
        if n not in mans or not os.path.exists(mz):
            continue
        try:
            with zipfile.ZipFile(mz) as z:
                nt = int(json.loads(z.read("data").decode())["num_timesteps"])
        except Exception as e:
            unread.append(f"{n}:{e.__class__.__name__}")
            continue
        got = mans[n].get("agent_steps_done")
        if got != nt:
            drift.append(f"{n}: manifest={got} model.zip={nt} "
                         f"({nt - (got or 0):+d})")
    rep.add("CKPT_DRIFT manifest agent_steps_done == num_timesteps in model.zip",
            not drift and not unread,
            "; ".join(drift[:4]) + (f"  unreadable: {' '.join(unread[:4])}"
                                    if unread else "")
            if (drift or unread) else f"{len(grid)} cells agree")

    # ── 4. IDENTITY: a manifest describes the cell it sits in ───────────────
    wrong = []
    for al, rw, sd, n in grid:
        m = mans.get(n)
        if not m:
            continue
        if (m.get("algo"), m.get("reward"), str(m.get("seed"))) != (al, rw, str(sd)):
            wrong.append(f"{n}->{m.get('algo')}/{m.get('reward')}/s{m.get('seed')}")
    rep.add("IDENTITY manifest algo/reward/seed match the directory name",
            not wrong, f"{len(wrong)}: {' '.join(wrong[:4])}" if wrong else "")

    # ── 5-10. the evaluation evidence, per cell ─────────────────────────────
    try:
        ref_label, CANON = canonical_worlds()
    except Exception as e:
        rep.add("WORLD_MAP sealed baseline world map loads", False, repr(e))
        ref_label, CANON = "?", {}
    else:
        rep.add("WORLD_MAP sealed baseline world map loads",
                len(CANON) == (EVAL_HI - EVAL_LO),
                f"{len(CANON)} seeds from '{ref_label}'; "
                f"{sum(1 for v in CANON.values() if v[0] is not True)} of them stationary")

    n_json = 0
    wrong_count, dup_seed, out_of_range, stale = [], [], [], []
    bad_tag, bad_model, bad_steps, wrong_world = [], [], [], []
    for _, _, _, n in grid:
        d = os.path.join(RUNS, n)
        fs = sorted(glob.glob(os.path.join(d, f"eval_h{a.hold}_s*.json")))
        n_json += len(fs)
        if len(fs) != (EVAL_HI - EVAL_LO):
            wrong_count.append(f"{n}={len(fs)}")
        mz = os.path.join(d, "model.zip")
        mz_mtime = os.path.getmtime(mz) if os.path.exists(mz) else None
        seen = set()
        for f in fs:
            try:
                j = json.load(open(f))
            except Exception:
                bad_tag.append(f"{n}:{os.path.basename(f)}=unparseable")
                continue
            s = j.get("seed")
            if s in seen:
                dup_seed.append(f"{n}:s{s}")
            seen.add(s)
            if not (isinstance(s, int) and EVAL_LO <= s < EVAL_HI):
                out_of_range.append(f"{n}:s{s}")
            elif TRAIN_LO <= s < TRAIN_HI:
                out_of_range.append(f"{n}:s{s}=TRAINING_WORLD")
            if j.get("hold_steps") != a.hold:
                bad_tag.append(f"{n}:s{s}=hold{j.get('hold_steps')}")
            if j.get("steps") != EPISODE_STEPS:
                bad_steps.append(f"{n}:s{s}={j.get('steps')}")
            if CANON and s in CANON and world_key(j) != CANON[s]:
                wrong_world.append(f"{n}:s{s}{world_key(j)}!={CANON[s]}")
            mp = str(j.get("model", ""))
            if os.path.basename(os.path.dirname(mp.rstrip("/"))) != n:
                bad_model.append(f"{n}:s{s}->{mp[-40:]}")
            # FRESHNESS. A score written before its model.zip was last written
            # belongs to an EARLIER policy. This is the one check that catches
            # a table publishing a previous round's models under this round's
            # label, which no amount of manifest arithmetic can see.
            if mz_mtime is not None and os.path.getmtime(f) < mz_mtime - 1:
                stale.append(f"{n}:s{s}")

    rep.add(f"EVAL_COUNT every cell has {EVAL_HI - EVAL_LO} episodes",
            not wrong_count,
            f"{len(wrong_count)} wrong: {' '.join(wrong_count[:6])}" if wrong_count
            else f"{n_json} json over {len(grid)} cells")
    rep.add("EVAL_SEEDS distinct within each cell", not dup_seed,
            f"{len(dup_seed)} duplicates: {' '.join(dup_seed[:4])}" if dup_seed else "")
    rep.add(f"EVAL_RESERVED every seed in [{EVAL_LO},{EVAL_HI - 1}], none a training world",
            not out_of_range,
            f"{len(out_of_range)}: {' '.join(out_of_range[:4])}" if out_of_range else "")
    rep.add("FRESHNESS every score newer than its model.zip", not stale,
            f"{len(stale)} stale: {' '.join(stale[:6])}" if stale else "")
    rep.add(f"EVAL_HOLD every episode scored at hold={a.hold}", not bad_tag,
            f"{len(bad_tag)}: {' '.join(bad_tag[:4])}" if bad_tag else "")
    rep.add("EVAL_MODEL every episode scored its own cell's weights", not bad_model,
            f"{len(bad_model)}: {' '.join(bad_model[:4])}" if bad_model else "")
    rep.add(f"EVAL_STEPS every episode ran {EPISODE_STEPS} decisions", not bad_steps,
            f"{len(bad_steps)}: {' '.join(bad_steps[:4])}" if bad_steps else "")
    rep.add("WORLD_IDENTITY every online episode ran the sealed arm's world "
            "for its seed",
            bool(CANON) and not wrong_world,
            f"{len(wrong_world)} differ: {' '.join(wrong_world[:3])}" if wrong_world
            else (f"{n_json} episodes match the sealed seed->world map"
                  if CANON else "no world map"))

    # ── 11-12. the table's own rows ─────────────────────────────────────────
    try:
        tbl = json.load(open(a.table))
    except Exception as e:
        rep.add("TABLE parses", False, repr(e))
        tbl = None

    if tbl is not None:
        rows = tbl.get("rows", [])
        rows = list(rows.values()) if isinstance(rows, dict) else rows
        rep.add("TABLE has rows", bool(rows), f"{len(rows)} rows")

        # ANCHORS. The 9 baselines and the offline arms are measured, published
        # numbers from the sealed offline release. If the aggregator's view of
        # them has drifted, the comparison the online rows are being judged
        # against has drifted too, and nothing in the table can be trusted.
        anchored = [r for r in rows if r.get("matches_published") is not None]
        drifted = [f"{r.get('label')}/{r.get('reward')}" for r in anchored
                   if r.get("matches_published") is not True]
        rep.add("ANCHORS published baseline/offline values unchanged",
                not drifted,
                f"{len(drifted)} drifted: {' '.join(drifted[:4])}" if drifted
                else f"{len(anchored)} anchored rows match")

        # ATTRIBUTION. An online row must average exactly the seeds in the grid
        # and exactly 50 episodes per seed. A row built from fewer fits than the
        # grid promises is reporting a different experiment under this label.
        online = [r for r in rows if r.get("kind") == "online"]
        badn = [f"{r.get('label')}/{r.get('reward')}:"
                f"fits={r.get('n_fits')},seeds={r.get('n_seeds')}"
                for r in online
                if r.get("n_fits") != len(seeds)
                or r.get("n_seeds") != (EVAL_HI - EVAL_LO)]
        rep.add(f"ATTRIBUTION every online row averages {len(seeds)} fits x "
                f"{EVAL_HI - EVAL_LO} episodes",
                not badn and bool(online),
                (f"{len(badn)}: {' '.join(badn[:4])}" if badn
                 else f"{len(online)} online rows") if online else "no online rows")

        expect_online = len(algos) * len(rewards)
        rep.add("COVERAGE one online row per (algo, reward)",
                len(online) == expect_online,
                f"{len(online)} rows, expected {expect_online}")

    print()
    if rep.failed:
        print(f"RESULT: FAILED {len(rep.failed)} of {len(rep.checks)} checks")
        for name, _, detail in rep.failed:
            print(f"  FAIL {name}: {detail}")
        return 1
    print(f"RESULT: ALL {len(rep.checks)} CHECKS PASSED -- {a.table} is reportable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
