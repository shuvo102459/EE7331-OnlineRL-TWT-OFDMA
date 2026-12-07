#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # summarize_budget.py
#
# **What it is:** collects this arm's runs into one JSON summary, including
# the entropy traces.
#
# ## Why this file exists
#
# Reads every cell's snapshots and evaluation files and writes a single
# summary, which is what the report's table and the claim checker both
# read.
#
# It reports each seed separately as well as the pooled mean, because the
# result here is bimodal -- runs either reach the good schedule or they do
# not -- and a pooled mean of a bimodal distribution hides exactly the
# thing worth seeing.
#
# ## What it reads, and what it writes
#
# - **Reads** each cell's `eval_ck*_s*.json`, `episodes.jsonl` and TensorBoard
#   event files -- the last of these is where the policy-entropy trace comes
#   from.
# - **Writes** the summary JSON named by `--out`.
# - **Feeds** `results/budget_summary.json`, which
#   `report/check_report_claims.py` re-derives the entropy and budget numbers
#   from.
#
# ## How to run it
#
# ```bash
# python3 summarize_budget.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""summarize_budget.py -- turn the 4x-budget run into the two numbers that
decide the question, and say honestly how much of it has finished.

THE QUESTION. Does A2C's policy collapse because the budget ran out, or
because the entropy bonus is too small to keep any probability mass alive?
The answer is the policy entropy, which SB3 writes to TensorBoard every
update. Converted to "how much probability sits on the single most likely
action", 0.086 nats of a possible ln(760)=6.633 means 99.3% on one action.

WHY IT PARSES THE EVENT FILES BY HAND. The project venv has no tensorboard,
and installing one would change the environment these results were produced
in. The TFRecord framing and the handful of protobuf fields needed for scalar
summaries are about sixty lines, and they are read-only.

PARTIAL IS NOT FAILURE. A cell still training is reported with what it has.
The script fails (exit 1) only when it can find nothing at all, so a driver
that checks its exit status cannot mistake an empty run for a finished one.
"""
import argparse
import collections
import glob
import json
import math
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RUNS = os.path.join(HERE, "results", "runs")
PUBLISHED = os.path.join(BASE, "curves", "results", "runs")
N_ACTIONS = 760
MAX_H = math.log(N_ACTIONS)


# ---------------------------------------------------------------- tfrecord --
def _varint(b, i):
    r = s = 0
    while True:
        x = b[i]; i += 1
        r |= (x & 0x7F) << s
        if not x & 0x80:
            return r, i
        s += 7


def _fields(b):
    i = 0
    while i < len(b):
        try:
            key, i = _varint(b, i)
        except IndexError:
            return
        fn, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 1:
            v = b[i:i + 8]; i += 8
        elif wt == 2:
            n, i = _varint(b, i); v = b[i:i + n]; i += n
        elif wt == 5:
            v = b[i:i + 4]; i += 4
        else:
            return
        yield fn, wt, v


def scalars(path):
    """{tag: [(step, value), ...]} from one events file."""
    out = collections.defaultdict(list)
    with open(path, "rb") as fh:
        d = fh.read()
    i = 0
    while i + 12 <= len(d):
        (n,) = struct.unpack_from("<Q", d, i)
        i += 12
        if i + n + 4 > len(d):
            break
        rec, i = d[i:i + n], i + n + 4
        step = summ = None
        for fn, wt, v in _fields(rec):
            if fn == 2 and wt == 0:
                step = v
            elif fn == 5 and wt == 2:
                summ = v
        if summ is None:
            continue
        for fn, wt, v in _fields(summ):
            if fn != 1:
                continue
            tag = val = None
            for f2, w2, v2 in _fields(v):
                if f2 == 1 and w2 == 2:
                    tag = v2.decode("utf8", "replace")
                elif f2 == 2 and w2 == 5:
                    val = struct.unpack("<f", v2)[0]
            if tag is not None and val is not None:
                out[tag].append((step, val))
    return out


def top_action_prob(entropy):
    """Invert H for 'p on one action, the rest uniform over the other 759'.

    Monotone in p, so a bisection is exact to machine precision and needs no
    solver. Reported because 0.086 nats means nothing to a reader and '99.3%
    of the probability on one action' means everything.
    """
    if entropy is None or entropy <= 0:
        return 1.0
    if entropy >= MAX_H:
        return 1.0 / N_ACTIONS

    def H(p):
        if p >= 1.0:
            return 0.0
        q = (1.0 - p) / (N_ACTIONS - 1)
        return -(p * math.log(p) + (N_ACTIONS - 1) * q * math.log(q))

    lo, hi = 1.0 / N_ACTIONS, 1.0 - 1e-15
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if H(mid) > entropy:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


# ------------------------------------------------------------------- cells --
def cell_entropy(d):
    """Entropy at the start and end of training, from the event files."""
    evs = sorted(glob.glob(os.path.join(d, "tb", "*", "events.*")))
    if not evs:
        return {}
    merged = collections.defaultdict(list)
    for f in evs:
        for tag, pts in scalars(f).items():
            merged[tag].extend(pts)
    out = {}
    for tag in ("train/entropy_loss", "train/explained_variance",
                "rollout/ep_rew_mean", "train/value_loss",
                "train/clip_fraction", "rollout/exploration_rate"):
        pts = sorted(merged.get(tag, []))
        if not pts:
            continue
        out[tag] = dict(first=round(pts[0][1], 4), last=round(pts[-1][1], 4),
                        n=len(pts), last_step=int(pts[-1][0]))
    if "train/entropy_loss" in out:
        # SB3 logs entropy_loss = -entropy, so negate to get entropy in nats.
        h0 = -out["train/entropy_loss"]["first"]
        h1 = -out["train/entropy_loss"]["last"]
        out["entropy_nats"] = dict(first=round(h0, 4), last=round(h1, 4),
                                   max_possible=round(MAX_H, 4))
        out["top_action_prob"] = dict(
            first=round(top_action_prob(h0), 5),
            last=round(top_action_prob(h1), 5))
    return out


def cell_training(d):
    rows = []
    p = os.path.join(d, "episodes.jsonl")
    if os.path.exists(p):
        with open(p) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    ok = [r for r in rows if not r.get("failed")]
    out = dict(episodes=len(rows), episodes_ok=len(ok),
               energy_J=round(sum(r.get("energy_j", 0.0) for r in ok), 1),
               done=os.path.exists(os.path.join(d, "RUN_DONE")))
    prog = os.path.join(d, "progress.txt")
    if os.path.exists(prog):
        try:
            with open(prog) as fh:
                out["decisions"] = int(fh.read().strip() or 0)
        except ValueError:
            pass
    if ok:
        out["wall_h"] = round(ok[-1].get("wall_s", 0) / 3600.0, 2)
        tail = ok[-10:]
        out["ep_reward_last10"] = round(
            sum(r.get("ep_reward", 0.0) for r in tail) / len(tail), 2)
    return out


def cell_scores(d):
    """Per-snapshot J/Mb/s, distinct actions and OFDMA share over the worlds."""
    byt = collections.defaultdict(list)
    for f in glob.glob(os.path.join(d, "eval_ck*_s*.json")):
        m = re.search(r"eval_(ck\d+)_s(\d+)\.json$", os.path.basename(f))
        if not m:
            continue
        try:
            with open(f) as fh:
                byt[m.group(1)].append(json.load(fh))
        except json.JSONDecodeError:
            pass
    out = {}
    for tag in sorted(byt):
        rs = byt[tag]
        n = len(rs)
        e = sum(r["energy_mj_total"] for r in rs) / n / 1000.0
        t = sum(r["throughput_mbps"] for r in rs) / n
        out[tag] = dict(
            n_worlds=n,
            # A ratio of MEANS, as everywhere else in this study: the mean of
            # per-world ratios is a different and larger quantity (Jensen).
            J_per_Mbps=round(e / t, 3) if t else None,
            distinct_actions=round(
                sum(r["distinct_actions"] for r in rs) / n, 2),
            ofdma_share=round(sum(r["ofdma_on_share"] for r in rs) / n, 3),
            fairness=round(sum(r["fairness"] for r in rs) / n, 3))
    return out


def published_reference():
    """The finished 3,328-decision run, so 'did anything change' is one look."""
    ref = {}
    for d in sorted(glob.glob(os.path.join(PUBLISHED, "*_eq1_s42"))):
        name = os.path.basename(d).split("_")[0]
        sc = cell_scores(d)
        ent = cell_entropy(d)
        if not sc and not ent:
            continue
        final = sorted(sc)[-1] if sc else None
        ref[name] = dict(final_tag=final,
                         final=sc.get(final) if final else None,
                         entropy_nats=ent.get("entropy_nats"),
                         top_action_prob=ent.get("top_action_prob"))
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scores", action="store_true",
                    help="also aggregate the evaluation json (slower)")
    a = ap.parse_args()

    dirs = sorted(glob.glob(os.path.join(RUNS, "*_s*")))
    if not dirs:
        print("no cells under results/runs -- nothing to summarize",
              file=sys.stderr)
        return 1

    cells = {}
    for d in dirs:
        name = os.path.basename(d)
        c = dict(training=cell_training(d), tb=cell_entropy(d))
        if a.scores:
            c["scores"] = cell_scores(d)
        cells[name] = c

    doc = dict(generated=__import__("time").strftime("%F %T"),
               target_decisions=13312,
               n_actions=N_ACTIONS,
               max_entropy_nats=round(MAX_H, 4),
               published_3328=published_reference(),
               cells=cells)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(doc, fh, indent=2)

    print("=" * 74)
    print(f"{'cell':18s} {'dec':>6s} {'eps':>5s} {'H end':>7s} "
          f"{'top-p':>7s} {'J/Mb/s':>8s} {'distinct':>9s}")
    print("-" * 74)
    for name, c in cells.items():
        tr, tb = c["training"], c["tb"]
        h = tb.get("entropy_nats", {}).get("last")
        tp = tb.get("top_action_prob", {}).get("last")
        sc = c.get("scores") or {}
        last = sorted(sc)[-1] if sc else None
        j = sc[last]["J_per_Mbps"] if last else None
        da = sc[last]["distinct_actions"] if last else None
        print(f"{name:18s} {tr.get('decisions', 0):6d} "
              f"{tr.get('episodes', 0):5d} "
              f"{(f'{h:.3f}' if h is not None else '-'):>7s} "
              f"{(f'{100*tp:.1f}%' if tp is not None else '-'):>7s} "
              f"{(f'{j:.3f}' if j is not None else '-'):>8s} "
              f"{(f'{da:.2f}' if da is not None else '-'):>9s}")
    print("=" * 74)
    print(f"max entropy for {N_ACTIONS} actions = {MAX_H:.3f} nats "
          f"(uniform = {100.0/N_ACTIONS:.2f}% on the top action)")
    done = sum(1 for c in cells.values() if c["training"].get("done"))
    print(f"{done}/{len(cells)} cells finished training")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
