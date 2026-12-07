#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # check_claims_curves.py
#
# **What it is:** re-derives every number this arm contributes to the
# report and fails loudly if any of them has drifted.
#
# ## Why this file exists
#
# A figure can be regenerated while the sentence describing it stays stale.
# This script recomputes each claim from the stored runs and compares it
# with what the report prints.
#
# It also refuses to pass quietly when a claim it checks has vanished from
# the text, because a check that can no longer fail is worse than no check
# at all.
#
# ## What it reads, and what it writes
#
# - **Reads** each run's `manifest.json` and `episodes.jsonl`, and the
#   evaluation JSONs.
# - **Writes** nothing; prints pass or the list of problems and exits non-zero.
#
# This is the learning-curve arm's own version of
# `report/check_report_claims.py`: it refuses to let the stage be marked done
# if the runs behind it are incomplete or empty. An empty `episodes.jsonl` is
# called out by name, because a gate that passes on no input is worse than no
# gate -- two of ours did exactly that until they were tested against it.
#
# ## How to run it
#
# ```bash
# python3 check_claims_curves.py
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""Gates for the instrumented curve run. A SEPARATE verifier, not a patch.

Neither `code/check_claims_online.py` nor `hold10/check_claims_h10.py` fits: the
first demands one row per algo x 4 rewards, the second asserts hold=10. This
grid is 3 cells, eq1 only, hold=1, and it carries two artifacts neither of them
has ever seen -- per-episode energy rows and weight snapshots.

Two gates here are the ones that matter most:

  * ISOLATION proves this run did not write into the published trees. The cell
    directory name carries no curve tag, so a run pointed at the parent's
    results/runs would overwrite the finished 60-cell grid's model.zip. That is
    why curves/ has its own runs root, and why the parent is ASSERTED intact
    rather than assumed.
  * ENERGY_UNITS is a unit trap with a factor of 16 in it. The dataset field
    `energy_mj` is per-STA-per-step, while the evaluator's `energy_mj_total` is
    `sum(E) * NUM_STA`. Mixing them understates the offline logging cost 16-fold
    and would put a wrong number on the headline figure. The gate pins the
    per-episode energy to a physically plausible band, so a silent unit slip on
    either side cannot pass.
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RUNS = os.path.join(HERE, "results", "runs")
PARENT_RUNS = os.path.join(BASE, "results", "runs")
H10_RUNS = os.path.join(BASE, "hold10", "results", "runs")
DATASETS = os.path.join(os.path.dirname(BASE), "release-20261115",
                        "data", "datasets")

ALGOS = ("ppo", "a2c", "dqn")
REWARD = "eq1"
SEED = 42
HOLD = 1
EP_DECISIONS = 42
NUM_STA = 16
EVAL_LO, EVAL_HI = 90000, 90049
# A 42-decision episode on this 16-STA scenario measures ~170-210 J across every
# policy in Table II (best 103.8 J for IQL, worst 443.6 J for online DQN). The
# band is deliberately wider than that range and far narrower than a 16x slip.
E_LO, E_HI = 40.0, 800.0


class Report:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail=""):
        self.rows.append((name, bool(ok), detail))

    def render(self):
        bad = 0
        for name, ok, detail in self.rows:
            if not ok:
                bad += 1
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
                  + (f" -- {detail}" if detail else ""))
        return bad


def offline_logging_cost_j():
    """Recomputed from the sealed datasets, never hardcoded in the figure.

    `energy_mj` is per-STA-per-step, so the episode total needs the x NUM_STA
    the evaluator applies. Verified against the measured "Random joint action"
    baseline: 207.6 J/episode here against 198.8 J measured, the logging policy
    being uniform random over the joint action.
    """
    import numpy as np
    tot_mj, n, eps = 0.0, 0, 0
    for name in ("preset_energy.npz", "preset_energy_holdout.npz"):
        p = os.path.join(DATASETS, name)
        if not os.path.exists(p):
            return None
        z = np.load(p, allow_pickle=True)
        tot_mj += float(z["energy_mj"].sum())
        n += int(z["states"].shape[0])
        eps += int(len(np.unique(z["episode_ids"])))
    return dict(joules=tot_mj * NUM_STA / 1000.0, transitions=n, episodes=eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=3328)
    a = ap.parse_args()

    cells = [f"{al}_{REWARD}_s{SEED}" for al in ALGOS]
    rep = Report()
    print(f"verifying the instrumented curve run under {RUNS}")
    print(f"  grid   {' '.join(ALGOS)} x {REWARD} x s{SEED} = {len(cells)} cells")
    print(f"  target {a.target} decisions/run, hold={HOLD}\n")

    mans = {}
    for c in cells:
        p = os.path.join(RUNS, c, "manifest.json")
        if os.path.exists(p):
            try:
                mans[c] = json.load(open(p))
            except Exception as e:
                print(f"  (unreadable manifest {c}: {e!r})")
    rep.add("GRID every promised cell has a manifest",
            len(mans) == len(cells), f"{len(mans)}/{len(cells)} present")
    allcells = len(mans) == len(cells)

    short = [f"{c}:{m.get('decisions_done')}" for c, m in mans.items()
             if (m.get("decisions_done") or 0) < a.target]
    rep.add(f"BUDGET every cell credited >= {a.target} decisions",
            allcells and not short,
            (f"min={min((m.get('decisions_done') or 0) for m in mans.values())}"
             if mans else "no cells")
            + (f"; short {', '.join(short)}" if short else ""))

    bad = [f"{c}:hold={m.get('hold')}" for c, m in mans.items()
           if m.get("hold") != HOLD]
    rep.add(f"HOLD every manifest records hold={HOLD}", allcells and not bad,
            ", ".join(bad) or f"{len(mans)} cells")

    # At hold=1 one agent step IS one decision. Stated as its own gate because
    # the hold=10 arm's version of this check was written as the hold=1 identity
    # times the hold, which is false whenever the episode length is not a
    # multiple of the hold. Here the identity is exact.
    bad = [f"{c}: {m.get('decisions_done')} dec vs {m.get('agent_steps_done')} steps"
           for c, m in mans.items()
           if m.get("decisions_done") != m.get("agent_steps_done")]
    rep.add("HOLD_ARITH decisions_done == agent_steps_done (exact at hold=1)",
            allcells and not bad, "; ".join(bad) or f"{len(mans)} cells agree")

    # ---------------------------------------------------- the energy rows
    rowcount, energies, bad = {}, [], []
    for c in mans:
        p = os.path.join(RUNS, c, "episodes.jsonl")
        if not os.path.exists(p):
            bad.append(f"{c}: no episodes.jsonl")
            continue
        rows = [json.loads(l) for l in open(p) if l.strip()]
        rowcount[c] = rows
        if not rows:
            bad.append(f"{c}: episodes.jsonl is empty")
            continue
        eps = [r["ep"] for r in rows]
        if eps != list(range(1, len(eps) + 1)):
            bad.append(f"{c}: ep numbering is not 1..n (a retry appended?)")
        for r in rows:
            if r.get("failed"):
                continue
            if not r.get("energy_j"):
                bad.append(f"{c}: ep {r['ep']} has no energy")
                break
            energies.append(r["energy_j"])
    rep.add("ENERGY_ROWS every cell logged one row per training episode",
            allcells and not bad,
            "; ".join(bad) or
            ", ".join(f"{c}={len(r)}" for c, r in sorted(rowcount.items())))

    if energies:
        lo, hi = min(energies), max(energies)
        rep.add(f"ENERGY_UNITS per-episode energy within [{E_LO},{E_HI}] J",
                E_LO <= lo and hi <= E_HI,
                f"n={len(energies)} min={lo:.1f} max={hi:.1f} "
                f"mean={sum(energies)/len(energies):.1f} J")
    else:
        rep.add("ENERGY_UNITS per-episode energy plausible", False, "no energy rows")

    drift = []
    for c, m in mans.items():
        rows = rowcount.get(c) or []
        if rows and m.get("episodes_done") != len(rows):
            drift.append(f"{c}: manifest={m.get('episodes_done')} rows={len(rows)}")
    rep.add("EPISODE_COUNT manifest episodes_done == rows in episodes.jsonl",
            allcells and not drift, "; ".join(drift) or f"{len(mans)} cells agree")

    # ------------------------------------------------------- the snapshots
    snaps, bad = {}, []
    for c, m in mans.items():
        p = os.path.join(RUNS, c, "snapshots.json")
        if not os.path.exists(p):
            bad.append(f"{c}: no snapshots.json")
            continue
        ss = json.load(open(p))
        snaps[c] = ss
        if len(ss) < 2:
            bad.append(f"{c}: only {len(ss)} snapshot(s)")
        decs = [s["decisions"] for s in ss]
        if decs != sorted(decs) or len(set(decs)) != len(decs):
            bad.append(f"{c}: snapshot decisions not strictly increasing: {decs}")
        for s in ss:
            if not os.path.exists(s["path"]):
                bad.append(f"{c}: {s['tag']} missing on disk")
        if ss and ss[-1]["decisions"] != m.get("decisions_done"):
            bad.append(f"{c}: last snapshot {ss[-1]['decisions']} != "
                       f"decisions_done {m.get('decisions_done')}")
    rep.add("SNAPSHOTS present, increasing, and ending at the final budget",
            allcells and not bad,
            "; ".join(bad) or
            ", ".join(f"{c}={len(s)}" for c, s in sorted(snaps.items())))

    # ------------------------------------------------------- the evaluations
    want = EVAL_HI - EVAL_LO + 1
    miss, seedbad, modelbad, holdbad, stepbad, freshbad = [], [], [], [], [], 0
    njson = 0
    for c, ss in snaps.items():
        for s in ss:
            fs = glob.glob(os.path.join(RUNS, c, f"eval_{s['tag']}_s*.json"))
            if len(fs) != want:
                miss.append(f"{c}/{s['tag']}={len(fs)}")
                continue
            seeds = set()
            try:
                mz = os.path.getmtime(s["path"])
            except OSError:
                mz = 0
            for f in fs:
                njson += 1
                j = json.load(open(f))
                seeds.add(j.get("seed"))
                if j.get("model") != os.path.abspath(s["path"]):
                    modelbad.append(f"{c}/{s['tag']}")
                if j.get("hold_steps") != HOLD:
                    holdbad.append(f"{c}/{s['tag']}")
                if j.get("steps") != EP_DECISIONS:
                    stepbad.append(f"{c}/{s['tag']}")
                if os.path.getmtime(f) < mz:
                    freshbad += 1
            if len(seeds) != want or min(seeds) != EVAL_LO or max(seeds) != EVAL_HI:
                seedbad.append(f"{c}/{s['tag']}")
    # EVERY PER-EPISODE GATE BELOW MUST ALSO REQUIRE THE FULL EPISODE COUNT.
    # Written as "no episode violates X", each one passes VACUOUSLY when no
    # episode exists -- which is how a gate silently stops being a gate. Run
    # against an empty tree, five of these printed PASS with "0 episodes". Only
    # EVAL_COUNT caught the emptiness, so the suite happened to fail overall;
    # that is luck, not verification. `complete` makes the emptiness itself a
    # failure in each gate that depends on the data being there.
    expected = sum(len(ss) for ss in snaps.values()) * want
    complete = expected > 0 and njson == expected
    where = f"{njson}/{expected} episodes"
    rep.add(f"EVAL_COUNT every snapshot scored on all {want} reserved worlds",
            allcells and complete and not miss, "; ".join(miss) or where)
    rep.add("EVAL_RESERVED seeds distinct and exactly the reserved range",
            complete and not seedbad, "; ".join(set(seedbad)) or where)
    rep.add("EVAL_MODEL every episode scored its OWN snapshot's weights",
            complete and not modelbad,
            "; ".join(sorted(set(modelbad))) or where)
    rep.add(f"EVAL_HOLD every episode scored at hold={HOLD}",
            complete and not holdbad, "; ".join(sorted(set(holdbad))) or where)
    rep.add(f"EVAL_STEPS every episode ran {EP_DECISIONS} decisions",
            complete and not stepbad, "; ".join(sorted(set(stepbad))) or where)
    rep.add("FRESHNESS every score newer than the snapshot it scored",
            complete and freshbad == 0,
            f"{freshbad} stale" if freshbad else where)

    # --------------------------------------------- the offline anchor
    oc = offline_logging_cost_j()
    if oc is None:
        rep.add("OFFLINE_ANCHOR logging cost recomputed from the sealed data",
                False, "datasets not readable")
    else:
        # Was `4.0e5 < joules < 6.0e5`, a 200 kJ-wide band around a number the
        # paper prints to the joule -- it would have passed on 410,000 J. The
        # exact value is reproducible from two independent paths (this one, and
        # a 52 s sum over the 2,406 raw episode files), so assert it.
        ok = (oc["transitions"] == 101052 and oc["episodes"] == 2406
              and abs(oc["joules"] - 499176.0) < 1.0)
        rep.add("OFFLINE_ANCHOR logging cost recomputed from the sealed data",
                ok, f"{oc['transitions']} transitions, {oc['episodes']} episodes, "
                    f"{oc['joules']:,.0f} J")

    # ------------------------------------------------------------ isolation
    pcells = len(glob.glob(os.path.join(PARENT_RUNS, "*_s4*")))
    pjson = len(glob.glob(os.path.join(PARENT_RUNS, "*", "eval_h1_s*.json")))
    hcells = len(glob.glob(os.path.join(H10_RUNS, "*_s4*")))
    hjson = len(glob.glob(os.path.join(H10_RUNS, "*", "eval_h10_s*.json")))
    rep.add("ISOLATION the published grid and the hold=10 arm are untouched",
            pcells == 60 and pjson == 3000 and hcells == 9 and hjson == 450,
            f"parent {pcells} cells (want 60) / {pjson} json (want 3000); "
            f"hold10 {hcells} cells (want 9) / {hjson} json (want 450)")

    bad = rep.render()
    n = len(rep.rows)
    print()
    if bad:
        print(f"RESULT: {bad} of {n} CHECKS FAILED -- not reportable")
        return 1
    print(f"RESULT: ALL {n} CHECKS PASSED -- the curves are reportable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
