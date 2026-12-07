#!/usr/bin/env python3

# # check_report_claims.py
#
# **What it is:** checks predefined report values against archived results
# and validates the headline comparison where it appears in the abstract.
#
# ## Why this file exists
#
# Because a hand-typed table in the first draft was wrong and nobody saw it.
# Four energy values sat in a column where they had come from nowhere -- no
# data file in the project contained them -- while the efficiency column right
# beside them was correct. Two columns of one table disagreed, in a built PDF,
# and three rounds of proof-reading went past it.
#
# A human reading a table cannot tell a plausible number from a true one. So
# the numbers stopped being a thing anyone reads and became a thing a program
# recomputes. If the report says 4.482, this script loads the five seeds,
# computes mean(energy) / mean(throughput), rounds to three places, and
# compares. No tolerances: a number that is merely close is still wrong.
#
# ## What happens when it runs, step by step
#
# 1. It loads `comparison_17.json`, the frozen table of all 17 scenarios, plus
#    the per-arm summaries for the budget, five-seed, control and bandit runs.
# 2. It reads the report's LaTeX source, flattening `499{,}176` back to
#    `499176` so the thousands separators do not hide the big numbers.
# 3. For every claim it recomputes the value from the data and compares.
# 4. It then checks the other direction: that each number it verified actually
#    *appears* in the text. A claim that was quietly deleted or reworded shows
#    up as a NOTE, so the gate cannot pass by checking nothing.
# 5. Finally it looks for banned near-misses -- values that are wrong twins of
#    a real claim, like a stray 15.7% for a gap that is 14.8%. Those once
#    coexisted with the correct value in the same document, which is why
#    checking only that the right number is present is not enough.
#
# ## What it reads, and what it writes
#
# - **Reads** `report.tex` as text, and re-derives each number from
#   `results/comparison_17.json` and the per-run evaluation files.
# - **Writes** nothing. It prints one line per claim and a final tally.
# - **Run by** `report/verify.sh`, which is run by `5-analysis/run_comparison.sh`
#   and by `run_all.sh`.
#
# Two behaviours are worth knowing. A claim whose value disagrees with the data
# is a **FAIL** and stops the build. A claim the checker can compute but can no
# longer find in the text is only a **NOTE** -- that is a sentence someone cut,
# not a wrong number. And it bans specific near-miss values outright, because a
# wrong figure for the headline gap once sat in the prose while the correct one
# sat in the table, and a presence check passed the pair happily.
#
# Two copies of this file exist on purpose, and they are byte-identical.
# `report/` has to be checkable on its own -- somebody handed only the report
# folder should still be able to run `verify.sh` -- and `6-verification/` is
# where the rest of the gates live. `verify.sh` takes whichever it finds first.
#
# ## How to run it
#
# ```bash
# bash report/verify.sh
# ```
#
# Use `verify.sh` rather than calling this directly -- it sets the two paths
# this script needs. See that file for the options.
#
# *The original module docstring, written while the gate was being built,
# follows.*

"""
check_report_claims.py -- every number the report states about the 17
scenarios, checked against comparison_17.json.

THIS GATE EXISTS BECAUSE THE FIRST DRAFT FAILED IT. Four energy values in the
hand-typed main table (148.3, 150.9, 243.1, 246.9 J) appeared in no data file
in the project; the J/Mb/s printed beside them came from the real data, so the
two columns of one table disagreed with each other and nothing noticed. The
table is generated now, but prose still quotes numbers, and prose is where the
next one will hide.

HOW IT WORKS. Each check names a claim, the value the report prints, and the
expression that recomputes it from the json. A claim passes when the printed
value equals the recomputed one after rounding to the printed precision --
never by an absolute tolerance, which would let a genuinely wrong number pass
because it happens to be close.

It also greps the report for any number it does NOT know about in the
scenario-results sections, so a newly written sentence cannot quietly go
unchecked: unknown numbers are listed as REVIEW, not as failures.
"""
import json
import os
import re
import sys

# Paths are overridable so this gate can check a report that lives apart from
# the data it was built from. CLAIMS_DATA_DIR must point at the original
# `comparison/` directory (every data path below is relative to it);
# CLAIMS_REPORT_DIR at the directory holding report.tex and tables/.
HERE = os.environ.get("CLAIMS_DATA_DIR") or os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "results", "comparison_17.json")))
R = {r["n"]: r for r in D["rows"]}
# The report \inputs its generated tables, so a value may live in either
# file. Search both, or every table-only number reads as "missing".
_R = os.environ.get("CLAIMS_REPORT_DIR") or os.path.join(HERE, "..", "report")

# The eight-page report is report.tex; the uncut version next to it is
# report-extended.tex. Rather than make the caller rename files, take
# report.tex when it is there and otherwise the one report*.tex in the
# directory. Two candidates and no report.tex is an error worth stopping on,
# because silently checking the wrong file is exactly the failure this script
# is supposed to prevent.
def _find_tex(d):
    import glob as _g
    exact = os.path.join(d, "report.tex")
    if os.path.exists(exact):
        return exact
    cands = sorted(_g.glob(os.path.join(d, "report*.tex")))
    if len(cands) == 1:
        return cands[0]
    raise SystemExit(
        f"check_report_claims: expected one report*.tex in {d}, "
        f"found {len(cands)}: {[os.path.basename(c) for c in cands]}")


TEX_PATH = _find_tex(_R)
TEX = open(TEX_PATH).read()
# The banned-value guard below runs on the PROSE ONLY. The generated tables
# carry hundreds of data values, and a banned string such as "15.7" occurs in
# one of them as a legitimate OFDMA share -- banning it document-wide fails a
# correct report.
PROSE = TEX
for _t in ("table_17_scenarios.tex", "table_online.tex"):
    _f = os.path.join(_R, "tables", _t)
    if os.path.exists(_f):
        TEX += "\n" + open(_f).read()

a, h, i_, p, dq = R[16], R[9], R[10], R[15], R[17]
nt, oo, st = R[1], R[6], R[2]
hv, qv = a["vs"]["hand_designed"], a["vs"]["iql"]

# (claim, printed, recomputed, decimals)

def curve_checks():
    """Every number the curves run put into the report.

    These were the last claims in the paper written before their data
    existed, and two of them ("about 16 kJ", "31x less") were wrong when it
    arrived: both had been derived from a guessed 16 kJ rather than measured.
    Nothing here is typed from a log line -- each value is recomputed from
    episodes.jsonl or from the evaluation json, so the paper cannot drift
    from the run again.
    """
    import glob
    ONLINE = os.path.abspath(os.path.join(HERE, ".."))
    C = os.path.join(ONLINE, "curves", "results", "runs")
    if not os.path.isdir(C):
        return []

    def explore(algo):
        rows = [json.loads(l) for l in
                open(f"{C}/{algo}_eq1_s42/episodes.jsonl")]
        return sum(r["energy_j"] for r in rows)

    def snap(algo, tag):
        """J/Mb/s as a ratio of means, exactly as the figure computes it."""
        fs = glob.glob(f"{C}/{algo}_eq1_s42/eval_{tag}_s*.json")
        rs = [json.load(open(f)) for f in fs]
        return (sum(r["energy_mj_total"] for r in rs) / len(rs) / 1000.0) / \
               (sum(r["throughput_mbps"] for r in rs) / len(rs))

    def distinct(algo, tag):
        fs = glob.glob(f"{C}/{algo}_eq1_s42/eval_{tag}_s*.json")
        rs = [json.load(open(f)) for f in fs]
        return sum(r["distinct_actions"] for r in rs) / len(rs)

    def iql_distinct():
        """Mean distinct actions per episode for the offline IQL policy.

        Looks in two places, in order: the copy of the offline evaluations
        shipped inside this repository under run-data/offline-reference, and
        then the sealed offline release tree if the original project is
        present. Returns None when neither exists, so the gate reports a NOTE
        rather than dying on a division by zero -- which is what it used to do
        for anyone who had only this repository and not the offline project
        beside it.
        """
        for pat in (
            os.path.join(ONLINE, "offline-reference", "seeds10_matched",
                         "s*_iql", "*.json"),
            os.path.join(os.path.dirname(ONLINE), "release-20261115",
                         "results", "raw-evaluations", "seeds10_matched",
                         "s*_iql", "*.json"),
        ):
            fs = glob.glob(pat)
            rs = [json.load(open(f)) for f in fs]
            rs = [r for r in rs if "distinct_actions" in r]
            if rs:
                return sum(r["distinct_actions"] for r in rs) / len(rs)
        return None

    def offline_logging_j():
        """Recomputed from the sealed datasets, not hard-coded.

        This entry used to read `OFF = 499176.0` and then compare 499176
        against OFF -- a self-comparison that could never fail, in a file whose
        whole purpose is to fail. `energy_mj` is per-STA-per-step, so the total
        needs the x NUM_STA the evaluator applies. Agrees to 0.4 J with a fresh
        sum over all 2,406 raw episode files (which takes 52 s; this takes 0.4).

        Two search paths, in order: the energy_mj arrays shipped inside this
        repository under run-data/offline-reference/logging-energy (lifted
        verbatim out of the two sealed datasets -- same float32 values, same
        length, just without the 40 MB of states and actions nothing here
        reads), and then the sealed datasets themselves if the offline project
        is present. Returns None if neither is there.
        """
        import numpy as np
        dirs = [
            os.path.join(ONLINE, "offline-reference", "logging-energy"),
            os.path.join(os.path.dirname(ONLINE), "release-20261115",
                         "data", "datasets"),
        ]
        names = ("preset_energy.npz", "preset_energy_holdout.npz")
        for d in dirs:
            if not all(os.path.exists(os.path.join(d, n)) for n in names):
                continue
            tot = 0.0
            for n in names:
                tot += float(np.load(os.path.join(d, n),
                                     allow_pickle=True)["energy_mj"].sum())
            return tot * 16 / 1000.0
        return None

    def stepped_eval_worlds():
        """How many of the fifty evaluation worlds carry a load step.

        One json per world under results/runs (not curves/results/runs, which
        holds six snapshots per world and would count each world six times).
        """
        fs = glob.glob(os.path.join(ONLINE, "results", "runs",
                                    "a2c_eq1_s42", "eval_h1_s*.json"))
        rs = [json.load(open(f)) for f in fs]
        if len(rs) != 50:
            return None
        return sum(1 for r in rs if r.get("stepped"))

    # NO FALLBACK TO THE EXPECTED VALUE. Substituting the number the paper
    # claims when the data is missing is precisely the tautology this edit
    # removed from the logging-energy entry; a claim whose source is absent is
    # dropped from the list, so it reads as uncovered rather than as verified.
    OFF = offline_logging_j()
    eA, eP, eD = explore("a2c"), explore("ppo"), explore("dqn")
    nstep = stepped_eval_worlds()
    iqld = iql_distinct()
    extra = []
    if OFF is not None:
        extra.append(("offline logging energy", 499176, OFF, 0))
        extra.append(("cheapest ratio x", 18, OFF / eD, 0))
        extra.append(("best-arm ratio x", 39, OFF / eA, 0))
    else:
        print("  NOTE: sealed datasets absent -- logging-energy claims skipped")
    if nstep is not None:
        extra.append(("stepped evaluation worlds", 31, nstep, 0))
    else:
        print("  NOTE: per-world eval json absent -- stepped-worlds claim skipped")
    if iqld is not None:
        extra.append(("IQL distinct per episode", 12.72, iqld, 2))
    else:
        print("  NOTE: offline IQL evaluations absent -- distinct-action "
              "comparison skipped")
    return extra + [
        ("A2C exploration J",        12849, eA, 0),
        ("PPO exploration J",        16775, eP, 0),
        ("DQN exploration J",        27478, eD, 0),
        ("A2C exploration kJ",        12.8, eA / 1000.0, 1),
        ("DQN exploration kJ",        27.5, eD / 1000.0, 1),
        ("A2C J/Mb/s at 1920",         5.68, snap("a2c", "ck01920"), 2),
        ("DQN J/Mb/s at 640",         13.13, snap("dqn", "ck00640"), 2),
        ("DQN J/Mb/s final",          20.75, snap("dqn", "ck03328"), 2),
        ("PPO J/Mb/s final (s42)",     6.15, snap("ppo", "ck03328"), 2),
        ("A2C distinct at 640",        5.46, distinct("a2c", "ck00640"), 2),
        ("A2C distinct at 1920",       1.00, distinct("a2c", "ck01920"), 2),
        ("PPO distinct final",         1.36, distinct("ppo", "ck03328"), 2),
        ("DQN distinct final",         9.04, distinct("dqn", "ck03328"), 2),
    ]



# Set to True only when Table~\ref{tab:ent}'s control column holds control5's
# five-seed numbers AND each has a hard-coded CHECKS entry below.
CONTROL5_IN_REPORT = True


def entropy_checks():
    """Section sec:ent -- the budget x entropy arm.

    Every value is recomputed from the stored JSON and rounded LAST. Writing a
    rounded number into a derived expression put three wrong values in this
    paper once; the share-of-gain and the control-vs-treatment percentage below
    are both derived, so they are computed from the unrounded cells.

    Reads four files, never the report: the finished 4x arm (budget), the
    five-seed treatment (seeds5), the two extra budgets (seeds5/extra) and, once
    it exists, the five-seed control (control5). The control5 cells are checked
    only when that run has finished, so this gate neither blocks on it nor
    silently drops it.
    """
    out = []
    bj = os.path.join(HERE, "..", "budget", "results", "budget_summary.json")
    xj = os.path.join(HERE, "..", "seeds5", "results", "extra_summary.json")
    sj = os.path.join(HERE, "..", "seeds5", "results", "seeds5_summary.json")
    if not (os.path.exists(bj) and os.path.exists(xj) and os.path.exists(sj)):
        return out
    B = json.load(open(bj))
    X = json.load(open(xj))
    S = json.load(open(sj))

    # The five-seed control. CONTROL5_IN_REPORT says the report prints it, so
    # its absence is now a FAILURE rather than something to skip: the paper
    # would be quoting numbers with no source.
    cj = os.path.join(HERE, "..", "control5", "results", "control5_summary.json")
    if CONTROL5_IN_REPORT and not os.path.exists(cj):
        raise SystemExit(
            "CONTROL5_IN_REPORT is True but control5_summary.json is missing: "
            "Table~\\ref{tab:ent}'s control column has no source.")
    C5 = json.load(open(cj))["arms"]["ent001"] if os.path.exists(cj) else None

    ctl = B["cells"]["a2c_ent001_s42"]["scores"]
    tb = B["cells"]["a2c_ent001_s42"]["tb"]
    agg = S["aggregate"]
    hand, iql = R[9]["J_per_Mbps"], R[10]["J_per_Mbps"]
    a2c_pub = R[16]["J_per_Mbps"]
    p1 = X["groups"]["ck03328"]["pooled"]["J_per_Mbps"]
    p2 = X["groups"]["ck06656"]["pooled"]["J_per_Mbps"]
    p4 = agg["J_per_Mbps"]
    # the control at the matched budget: seed 42 today, control5's five-seed
    # cell once that run has finished (finalize_control5.sh swaps it in)
    c1 = (C5["ck03328"]["pooled"]["J_per_Mbps"] if C5
          else ctl["ck03328"]["J_per_Mbps"])

    out += [
        # Seed 42's own number is no longer the control COLUMN, but it is
        # still printed, in the Limitations reproducibility claim. Retiring
        # every ent001 check would leave that sentence unverified.
        ("A2C seed42 reproducibility", 5.679, ctl["ck03328"]["J_per_Mbps"], 3),
        # the treatment: the dose-response
        ("ent010 pooled @1x",       5.562, p1, 3),
        ("ent010 pooled @2x",       4.726, p2, 3),
        ("ent010 pooled @4x",       4.482, p4, 3),
        ("ent010 @4x min seed",     4.409, agg["min_seed"], 3),
        ("ent010 @4x max seed",     4.655, agg["max_seed"], 3),
        ("ent010 @4x sd",           0.107, agg["sd_across_seeds"], 3),
        ("ent010 @4x worlds better",   48, agg["worlds_better_than_iql"], 0),
        ("ent010 @4x distinct",      1.19, agg["distinct_actions"], 2),
        ("ent010 @2x sd",           0.516, X["groups"]["ck06656"]["sd_across_seeds"], 3),
        ("ent010 @2x seed43",       5.633,
         X["groups"]["ck06656"]["cells"]["43"]["J_per_Mbps"], 3),
        # derived -- computed from the unrounded cells, rounded last
        ("ent010 @4x share of IQL gain %", 111.4,
         100 * (hand - p4) / (hand - iql), 1),
        # Treatment vs control AT THE SAME BUDGET, from the same run shape --
        # not against R[16], the separately-trained published row. Same
        # trainer, same snapshot mechanism, so the coefficient is the only
        # difference. c1 becomes control5's five-seed cell when that lands.
        ("raised bonus at matched budget %", 1.3,
         100 * (c1 - p1) / c1, 1),
        # the mechanism the arm was designed from
        ("ent001 entropy start",     6.52, tb["entropy_nats"]["first"], 2),
        ("ent001 entropy end",      0.002, tb["entropy_nats"]["last"], 3),
        ("max entropy ln760",       6.633, B["max_entropy_nats"], 3),
        ("ent001 top action %",     99.98, 100 * tb["top_action_prob"]["last"], 2),
        ("ent010 @4x exploration J", 45583,
         B["cells"]["a2c_ent010_s42"]["training"]["energy_J"], 0),
        # the two other algorithms at 4x: future work that is already answered
        ("PPO @4x first snapshot",   6.90,
         B["cells"]["ppo_ent001_s42"]["scores"]["ck01664"]["J_per_Mbps"], 2),
        ("PPO @4x worst snapshot",  17.04,
         B["cells"]["ppo_ent001_s42"]["scores"]["ck06656"]["J_per_Mbps"], 2),
        ("PPO @4x final",           10.00,
         B["cells"]["ppo_ent001_s42"]["scores"]["ck13312"]["J_per_Mbps"], 2),
    ]
    if C5 is not None:
        f1, f2, f4 = C5["ck03328"], C5["ck06656"], C5["FINAL"]
        out += [
            # the control column of Table tab:ent, five seeds
            ("ent001 5-seed @1x",   5.638, f1["pooled"]["J_per_Mbps"], 3),
            ("ent001 5-seed @2x",   5.638, f2["pooled"]["J_per_Mbps"], 3),
            ("ent001 5-seed @4x",   5.149, f4["pooled"]["J_per_Mbps"], 3),
            ("ent001 @1x sd",       0.068, f1["sd_across_seeds"], 3),
            ("ent001 @4x sd",       0.630, f4["sd_across_seeds"], 3),
            ("ent001 @4x min seed", 4.409, f4["min_seed"], 3),
            ("ent001 @1x beat",         0, f1["seeds_beating_iql"], 0),
            ("ent001 @2x beat",         0, f2["seeds_beating_iql"], 0),
            ("ent001 @4x beat",         2, f4["seeds_beating_iql"], 0),
            # the second control seed that crosses, printed as 4.535
            ("ent001 @4x 2nd crossing", 4.535,
             sorted(f4["per_seed_J_per_Mbps"])[1], 3),
            # derived, from the unrounded cells
            ("ent001 @4x share of IQL gain %", 93.7,
             100 * (hand - f4["pooled"]["J_per_Mbps"]) / (hand - iql), 1),
        ]

        # ---- the action lottery -------------------------------------------
        # The mechanism is the section's central claim, so it is recomputed
        # from the 1,500 per-world evaluations rather than asserted. Two runs
        # that collapse onto the same action agree on every world; the scores
        # are bimodal with an empty interval between the clusters.
        import glob as _g
        import statistics as _st
        ONLINE = os.path.abspath(os.path.join(HERE, ".."))
        # The scoring is imported, never reimplemented here: the report's
        # five-seed number and this check have to come out of the same
        # arithmetic or they can disagree without either being edited. Look in
        # the original project layout first, then in this repository's own
        # experiment folder, so the gate works from either tree.
        _GATEDIR = os.path.dirname(os.path.abspath(__file__))
        _SS = "summarize_seeds5.py"
        for _c in (
            # the live project: the module sits with the run it summarises
            os.path.join(ONLINE, "seeds5"),
            # this repository, reached from the gate or from the data folder
            os.path.join(_GATEDIR, "..", "4-experiments",
                         "3-five-seed-confirmation"),
            os.path.join(ONLINE, "..", "4-experiments",
                         "3-five-seed-confirmation"),
            # the submission folder, where code is grouped by role
            os.path.join(_GATEDIR, "..", "2-code", "experiments", "4-seeds5"),
            os.path.join(ONLINE, "..", "2-code", "experiments", "4-seeds5"),
        ):
            if os.path.exists(os.path.join(_c, _SS)):
                sys.path.insert(0, os.path.abspath(_c))
                break
        else:
            raise SystemExit(
                "check_report_claims: cannot find %s, which this gate imports "
                "rather than reimplementing so the paper and the check cannot "
                "disagree. Put it on PYTHONPATH." % _SS)
        from summarize_seeds5 import load_cell as _lc, score as _sc

        def _dir(arm, s):
            if s == 42:
                return os.path.join(ONLINE, "budget", "results", "runs",
                                    f"a2c_{arm}_s42")
            if arm == "ent001":
                return os.path.join(ONLINE, "control5", "results", "runs",
                                    f"a2c_ent001_s{s}")
            return os.path.join(ONLINE, "seeds5", "results", "runs",
                                f"a2c_ent010_s{s}")

        def _ftag(d):
            sn = json.load(open(os.path.join(d, "snapshots.json")))
            return next((x["tag"] for x in sn if x.get("why") == "final"),
                        sn[-1]["tag"])

        cells = []
        for arm in ("ent001", "ent010"):
            for tg in ("ck03328", "ck06656", "FINAL"):
                for s in (42, 43, 44, 45, 46):
                    d = _dir(arm, s)
                    if not os.path.isdir(d):
                        continue
                    t = _ftag(d) if tg == "FINAL" else tg
                    js = [json.load(open(f)) for f in
                          sorted(_g.glob(f"{d}/eval_{t}_s900*.json"))]
                    if len(js) != 50:
                        continue
                    rws, _, _ = _lc(d, t)
                    cells.append(dict(
                        arm=arm,
                        bucket=str(js[0]["modal_schedule"]),
                        da=sum(j["distinct_actions"] for j in js) / 50.0,
                        J=_sc(rws)["J_per_Mbps"],
                        # per-world (energy J, throughput) -- the fingerprint
                        # that identifies a policy's ACTION, and the paired
                        # samples the power calculation needs
                        pw={j["seed"]: (j["energy_mj_total"] / 1000.0,
                                        j["throughput_mbps"]) for j in js}))
        if len(cells) == 30:
            lo = [x["J"] for x in cells if x["J"] < iql]
            hi = [x["J"] for x in cells if x["J"] >= iql]
            out += [
                ("lottery: total cells",        30, len(cells), 0),
                ("lottery: cells below IQL",    11, len(lo), 0),
                ("lottery: cluster low max",  4.655, max(lo), 3),
                ("lottery: cluster high min", 5.446, min(hi), 3),
                ("lottery: cluster high max", 5.736, max(hi), 3),
                ("lottery: distinct buckets",    6,
                 len({x["bucket"] for x in cells}), 0),
                ("lottery: ent001 distinct actions", 1.00,
                 _st.mean(x["da"] for x in cells if x["arm"] == "ent001"), 2),
                ("lottery: ent010 distinct actions", 1.26,
                 _st.mean(x["da"] for x in cells if x["arm"] == "ent010"), 2),
                ("lottery: ent001 cells below IQL", 2,
                 sum(1 for x in cells if x["arm"] == "ent001" and x["J"] < iql), 0),
                ("lottery: ent010 cells below IQL", 9,
                 sum(1 for x in cells if x["arm"] == "ent010" and x["J"] < iql), 0),
            ]
            # the two cross-arm pairs the paper quotes to 4 dp
            def _exact(arm, want):
                v = [x["J"] for x in cells
                     if x["arm"] == arm and abs(x["J"] - want) < 5e-4]
                return v[0] if v else None
            for lab, want in (("4.4093", 4.4093), ("4.5352", 4.5352)):
                a, b = _exact("ent001", want), _exact("ent010", want)
                if a is not None and b is not None:
                    out.append((f"lottery: {lab} control==treatment",
                                round(a, 4), b, 4))

            # ---- the plateau, and the power calculation behind it ---------
            # Distinct POLICIES, not cells: two cells with the same per-world
            # fingerprint are emitting the same action. Then, for the top
            # policies, the paired-t sample size at 80% power / alpha=0.05,
            # n = (z_{.975}+z_{.80})^2 (sd/delta)^2 = 7.849 (sd/delta)^2,
            # computed on the per-world DIFFERENCES because the arms share
            # the fifty worlds.
            _byfp = {}
            for x in cells:
                _byfp.setdefault(
                    tuple((round(x["pw"][w][0], 6), round(x["pw"][w][1], 6))
                          for w in sorted(x["pw"])), []).append(x)
            _pol = sorted((v[0] for v in _byfp.values()), key=lambda x: x["J"])

            def _n80(x, y):
                ws = sorted(set(x["pw"]) & set(y["pw"]))
                dd = [x["pw"][w][0] / x["pw"][w][1]
                      - y["pw"][w][0] / y["pw"][w][1] for w in ws]
                md, sdv = _st.mean(dd), _st.stdev(dd)
                return 7.849 * (sdv / abs(md)) ** 2 if md else float("inf")

            if len(_pol) >= 4:
                out += [
                    ("plateau: distinct policies", 17, len(_byfp), 0),
                    ("plateau: rank 1", 4.4093, _pol[0]["J"], 4),
                    ("plateau: rank 2", 4.4168, _pol[1]["J"], 4),
                    ("plateau: rank 3", 4.4201, _pol[2]["J"], 4),
                    ("plateau: rank 4", 4.5352, _pol[3]["J"], 4),
                    ("plateau: top-3 spread", 0.011,
                     _pol[2]["J"] - _pol[0]["J"], 3),
                    # printed rounded to the nearest hundred, because the third
                    # digit of a power calculation is not meaningful
                    ("plateau: worlds to separate 1 from 2", 25900,
                     round(_n80(_pol[0], _pol[1]), -2), 0),
                    ("plateau: worlds to separate 1 from 3", 7800,
                     round(_n80(_pol[0], _pol[2]), -2), 0),
                    ("plateau: worlds to separate 1 from 4", 102,
                     _n80(_pol[0], _pol[3]), 0),
                    ("plateau: worlds to separate 3 from 4", 18,
                     _n80(_pol[2], _pol[3]), 0),
                ]
        else:
            print(f"  NOTE: {len(cells)} of 30 lottery cells found "
                  "-- mechanism claims skipped")

    # ---- the cost of the static-action sweep, all derived from one measured
    # rate. Printed rounded; computed here from the unrounded energy so a
    # rounded input cannot poison the derived kJ and MJ figures.
    _tr = B["cells"]["a2c_ent010_s42"]["training"]["energy_J"]
    _jpd = _tr / 13312.0           # J per decision
    _jpe = _jpd * 42.0             # J per 42-decision episode
    out += [
        ("sweep: J per decision",      3.42, _jpd, 2),
        ("sweep: J per episode",        144, _jpe, 0),
        ("sweep: A2C 4x kJ",           45.6, _tr / 1000.0, 1),
        ("sweep: 380 actions x1 kJ",   54.7, 380 * _jpe / 1000.0, 1),
        ("sweep: 760 actions x50 MJ",   5.5, 760 * 50 * _jpe / 1e6, 1),
        ("sweep: x logging campaign",    11, 760 * 50 * _jpe / 499176.0, 0),
    ]
    # the per-world spread of the single best cell, which is why a one-world
    # screen cannot rank actions
    import glob as _gg
    _ws = sorted(
        (json.load(open(f))["energy_mj_total"] / 1000.0)
        / json.load(open(f))["throughput_mbps"]
        for f in _gg.glob(os.path.join(
            HERE, "..", "seeds5", "results", "runs", "a2c_ent010_s44",
            "eval_ck13316_s900*.json")))
    if len(_ws) == 50:
        import statistics as _s2
        out += [
            ("sweep: best cell per-world min", 3.82, _ws[0], 2),
            ("sweep: best cell per-world max", 5.44, _ws[-1], 2),
            ("sweep: best cell per-world sd",  0.33, _s2.stdev(_ws), 2),
        ]
    else:
        print(f"  NOTE: {len(_ws)} of 50 worlds for the sweep spread -- skipped")

    # ---- the MEASURED static-action search (bandit/), Sec. IV-E -------------
    # Every figure is recomputed from the arm's own 942 episode files and its
    # summary json. The screen's cost is summed from the episodes, NOT scaled
    # from the agent's J/episode: that projection is the thing the paper now
    # reports as 28% low, so using it here would compare a number to itself.
    _bsum = os.path.join(HERE, "..", "bandit", "results", "bandit_summary.json")
    _bev = os.path.join(HERE, "..", "bandit", "results", "evals")
    if os.path.exists(_bsum):
        BS = json.load(open(_bsum))
        # the 380-action, one-world screen, measured
        _scr = [json.load(open(f)) for f in _gg.glob(
            os.path.join(_bev, "*_w90000.json"))]
        _scr_J = sum(j["energy_mj_total"] / 1000.0 for j in _scr)
        _fin = {r["action"]: r for r in BS["finalists"]}
        _best = BS["best"]

        def _pw_static(a):
            d = {}
            for w in range(90000, 90050):
                f = os.path.join(_bev, f"a{a:03d}_w{w}.json")
                if not os.path.exists(f):
                    return None
                j = json.load(open(f))
                d[w] = (j["energy_mj_total"] / 1000.0, j["throughput_mbps"])
            return d

        # the paired test against the best learned policy, recomputed here
        _lw = {}
        for f in _gg.glob(os.path.join(
                HERE, "..", "seeds5", "results", "runs", "a2c_ent010_s44",
                "eval_ck13316_s900*.json")):
            j = json.load(open(f))
            _lw[j["seed"]] = (j["energy_mj_total"] / 1000.0,
                              j["throughput_mbps"])
        _ps = _pw_static(_best["action"]) if _best else None
        out += [
            ("bandit: episodes run",          942, BS["n_episodes"], 0),
            ("bandit: measured kJ",         129.9, BS["bandit_energy_J"]/1000.0, 1),
            ("bandit: x the agent's 4x",     2.85, BS["bandit_over_a2c"], 2),
            ("bandit: best static J/Mb/s", 4.4201, _best["J_per_Mbps"], 4),
            ("bandit: best vs IQL %",        10.0, BS["best_vs_iql_pct"], 1),
            ("bandit: best is schedule",       17, _best["schedule"], 0),
            ("bandit: best is assignment",     11, _best["assignment"], 0),
            ("screen: 380x1 measured kJ",    69.7, _scr_J/1000.0, 1),
            ("screen: projection low by %",    28, 100*(_scr_J/1000.0)/(380*_jpe/1000.0)-100, 0),
            ("screen: actions screened",      380, len(_scr), 0),
            ("degeneracy: distinct outcomes", 179,
             len({(round(j["energy_mj_total"], 6), round(j["throughput_mbps"], 6))
                  for j in _scr}), 0),
        ]
        if _ps and len(_lw) == 50:
            import math as _m
            _d = [_ps[w][0]/_ps[w][1] - _lw[w][0]/_lw[w][1]
                  for w in sorted(_lw)]
            _md, _sd = _s2.mean(_d), _s2.stdev(_d)
            _t = _md / (_sd / _m.sqrt(len(_d)))
            _agent = (sum(v[0] for v in _lw.values())
                      / sum(v[1] for v in _lw.values()))
            out += [
                ("bandit: agent best J/Mb/s", 4.4093, _agent, 4),
                ("bandit: paired gap J/Mb/s",  0.011,
                 _best["J_per_Mbps"] - _agent, 3),
                ("bandit: paired t",            0.22, _t, 2),
            ]
        else:
            print("  NOTE: paired bandit-vs-agent test skipped (missing worlds)")

        # g11 == g18 on all fifty worlds, at each of the three schedules.
        # Checked as a COUNT of identical worlds, not as "a fingerprint equals
        # itself": the two actions are read from different files.
        # 06/12 at schedule 17 was added once the follow-on scored a335 on
        # all fifty worlds; it is asserted in disclosure 26, so it is checked.
        _pairs = {17: (334, 341), 18: (353, 360), 19: (372, 379),
                  "17b": (329, 335)}
        _eqs = []
        for _s_, (_x, _y) in _pairs.items():
            _a, _b = _pw_static(_x), _pw_static(_y)
            if _a and _b:
                _eqs.append(sum(1 for w in _a
                                if abs(_a[w][0]-_b[w][0]) < 1e-9
                                and abs(_a[w][1]-_b[w][1]) < 1e-9))
        # The printed claim is "bit-identical on 50 of 50 worlds", per pair, so
        # 50 is what each entry compares against. A summed 200 appears nowhere
        # in the prose, and the gate rightly flags a literal it cannot find.
        for _k, _n in zip(_pairs, _eqs):
            out.append((f"degeneracy: pair {_k} identical worlds", 50, _n, 0))
        if len(_eqs) != 4:
            print(f"  NOTE: {len(_eqs)} of 4 assignment pairs scored on all "
                  "fifty worlds -- the rest are not checked")

        # ---- the action the search THREW AWAY, Sec. IV-E ------------------
        # a329 is scored on the same fifty worlds by the same ratio of means.
        # Its 4.4093 is compared against the LEARNED policy's 4.4093 computed
        # from a different directory, so this is two sources agreeing, not a
        # value checked against itself.
        _a329 = _pw_static(329)
        if _a329 and len(_lw) == 50:
            _eq329 = sum(1 for w in _a329
                         if abs(_a329[w][0] - _lw[w][0]) < 1e-9
                         and abs(_a329[w][1] - _lw[w][1]) < 1e-9)
            # its rank in the eight-world round that eliminated it
            def _rom8(a):
                d = {}
                for w in range(90000, 90008):
                    f = os.path.join(_bev, f"a{a:03d}_w{w}.json")
                    if not os.path.exists(f):
                        return None
                    j = json.load(open(f))
                    d[w] = (j["energy_mj_total"] / 1000.0, j["throughput_mbps"])
                return (sum(v[0] for v in d.values())
                        / sum(v[1] for v in d.values()))
            _r3 = sorted(
                (v, a) for a, v in
                ((int(os.path.basename(f).split("_")[0][1:]), None)
                 for f in _gg.glob(os.path.join(_bev, "*_w90007.json")))
                for v in [_rom8(a)] if v is not None)
            out += [
                ("eliminated: a329 J/Mb/s", 4.4093,
                 ratio := (sum(v[0] for v in _a329.values())
                           / sum(v[1] for v in _a329.values())), 4),
                ("eliminated: a329 == learned, worlds", 50, _eq329, 0),
                ("eliminated: a329 is schedule", 17, (329 % 380) // 19, 0),
                ("eliminated: a329 is assignment", 6, 329 % 19, 0),
            ]
            if _r3:
                out.append(("eliminated: a329 R3 rank",
                            7, [a for _, a in _r3].index(329) + 1, 0))
            if _eq329 != 50:
                raise SystemExit(
                    "Sec. IV-E states the agent's best policy IS one static "
                    "action (a329) on all fifty worlds, but the two agree on "
                    f"only {_eq329}. The sentence is no longer true.")
        else:
            print("  NOTE: eliminated-action (a329) claims skipped")

        # the identification: the sweep's winner IS the published seed-42 action
        _m42 = [m for m in BS["learned_action_matches"]
                if m["cell"] == ["ent010", "FINAL", 42]
                and m["action"] == _best["action"]]
        if not _m42:
            raise SystemExit(
                "Sec. IV-E states the bandit's winner is bit-identical to the "
                "published seed-42 policy on all fifty worlds, but "
                "bandit_summary.json records no such 50-world fingerprint "
                "match for action %s. Re-run summarize_bandit.py."
                % (_best["action"] if _best else "?"))
    else:
        print("  NOTE: bandit_summary.json absent -- static-search claims skipped")

    dqn = [v["J_per_Mbps"] for v in B["cells"]["dqn_stock_s42"]["scores"].values()]
    out += [("DQN @4x snapshot min", 20.70, min(dqn), 2),
            ("DQN @4x snapshot max", 21.03, max(dqn), 2)]

    # The five-seed control, only once control5 has actually finished. Checking
    # it earlier would fail the gate on a run still in flight; not checking it
    # at all would let its numbers into the paper unverified.
    # The five-seed control. When control5 finishes, Table~\ref{tab:ent}'s
    # control column must be replaced with ITS numbers, and each one needs a
    # hard-coded expected value here, exactly like every row above.
    #
    # The obvious shortcut -- appending (value_from_json, value_from_json) --
    # is a check that CANNOT FAIL: both sides come from one source, so it
    # reports a pass whatever the report says. This paper has been bitten twice
    # by gates that passed vacuously, and says so in Section V-C. So instead of
    # a fake check, this raises until a human writes the real ones in, and the
    # message says what to do.
    if C5 is not None and not CONTROL5_IN_REPORT:
        done = {t: x for t, x in C5.items() if x.get("n_seeds") == 5}
        if done:
            vals = ", ".join(f"{t}={x['pooled']['J_per_Mbps']:.3f}"
                             for t, x in sorted(done.items()))
            raise SystemExit(
                "control5 has finished with five seeds (" + vals + ") but "
                "CONTROL5_IN_REPORT is False, so the report's control column "
                "has not been updated. Refusing to pass: a control column that "
                "silently stays single-seed is the defect that run removed.")
    return out


CHECKS = [
    ("A2C efficiency",            5.64,  a["J_per_Mbps"], 2),
    ("IQL efficiency",            4.91,  i_["J_per_Mbps"], 2),
    ("hand-designed efficiency",  8.66,  h["J_per_Mbps"], 2),
    ("PPO efficiency",           13.51,  p["J_per_Mbps"], 2),
    ("DQN efficiency",           20.53,  dq["J_per_Mbps"], 2),
    ("no-TWT efficiency",        17.68,  nt["J_per_Mbps"], 2),
    ("A2C vs hand-designed %",    34.9,  abs(hv["pct_change"]), 1),
    ("A2C vs IQL %",              14.8,  qv["pct_change"], 1),
    # The decision rule in the Conclusion turns the gap into a share of the
    # learnable gain: how much of what IQL wins over the hand-designed
    # controller A2C still captures without any logged data.
    ("A2C share of IQL gain %", 80.6,
     100 * (R[9]["J_per_Mbps"] - R[16]["J_per_Mbps"])
         / (R[9]["J_per_Mbps"] - R[10]["J_per_Mbps"]), 1),
    ("A2C better in N worlds",    50,    hv["better_in_worlds"], 0),
    ("A2C energy",               120.3,  a["energy_J"], 1),
    ("IQL energy",               103.8,  i_["energy_J"], 1),
    ("hand-designed energy",     166.5,  h["energy_J"], 1),
    ("no-TWT energy",            441,    nt["energy_J"], 0),
    ("DQN energy",               442,    dq["energy_J"], 0),
    ("A2C throughput",           21.33,  a["throughput_mbps"], 2),
    ("hand-designed throughput", 19.22,  h["throughput_mbps"], 2),
    ("IQL throughput",           21.13,  i_["throughput_mbps"], 2),
    ("no-TWT throughput",        24.95,  nt["throughput_mbps"], 2),
    ("OFDMA-only throughput",    24.30,  oo["throughput_mbps"], 2),
    ("A2C fairness",             0.421,  a["fairness"], 3),
    ("IQL fairness",             0.417,  i_["fairness"], 3),
    ("hand-designed fairness",   0.404,  h["fairness"], 3),
    ("PPO fairness",             0.378,  p["fairness"], 3),
    ("A2C delay",                2767,   a["delay_ms_mean"], 0),
    ("hand-designed delay",      2888,   h["delay_ms_mean"], 0),
    ("A2C delay viol %",         34.9,   100 * a["delay_viol"], 1),
    ("hand delay viol %",        40.7,   100 * h["delay_viol"], 1),
    ("IQL delay viol %",         36.9,   100 * i_["delay_viol"], 1),
    ("PPO delay",                3197,   p["delay_ms_mean"], 0),
    ("PPO delay viol %",         68.6,   100 * p["delay_viol"], 1),
    ("no-TWT delay viol %",      23.9,   100 * nt["delay_viol"], 1),
    ("PPO sd over seeds",        4.86,   p["J_per_Mbps_sd_fits"], 2),
    ("A2C sd over seeds",        0.07,   a["J_per_Mbps_sd_fits"], 2),
] + curve_checks() + entropy_checks()

fails, ok = [], 0
for name, printed, actual, dp in CHECKS:
    got = round(float(actual), dp)
    want = round(float(printed), dp)
    if got != want:
        fails.append(f"{name}: report prints {printed}, data gives "
                     f"{actual:.6g} (rounds to {got})")
    else:
        ok += 1

# Match the claims in context so an incorrect abstract value cannot be
# masked by the correct value elsewhere in the report.
abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", PROSE, re.S)
headline = re.search(
    r"A2C reaches\s+(?P<a2c>\d+\.\d+)~J/Mb/s,\s+"
    r"(?P<controller_gap>\d+\.\d+)\\% better than the hand-designed\s+"
    r"controller and\s+(?P<iql_gap>\d+\.\d+)\\% above IQL,\s+"
    r"the best offline method\s+\((?P<iql>\d+\.\d+)~J/Mb/s\)",
    abstract.group(1) if abstract else "",
)
if not headline:
    fails.append("Abstract: expected the A2C, controller and IQL comparison.")
else:
    for key, label, value, decimals in (
        ("a2c", "A2C efficiency", a["J_per_Mbps"], 2),
        ("controller_gap", "A2C improvement over the controller", abs(hv["pct_change"]), 1),
        ("iql_gap", "A2C gap to IQL", qv["pct_change"], 1),
        ("iql", "IQL efficiency", i_["J_per_Mbps"], 2),
    ):
        expected = f"{value:.{decimals}f}"
        if headline[key] != expected:
            fails.append(f"Abstract {label}: report prints {headline[key]}, "
                         f"data gives {expected}.")

# Is each printed value actually IN the report text?
# IEEEtran writes thousands as 499{,}176, so a bare-digit search finds none of
# the paper's large numbers and silently reports every one of them "missing".
# Strip the separators from a copy of the text before searching it.
TEX_FLAT = TEX.replace("{,}", "").replace("\\,", "")
TEX_FLAT = re.sub(r"(?<=\d),(?=\d\d\d(?![0-9]))", "", TEX_FLAT)
missing = []
for name, printed, actual, dp in CHECKS:
    pat = re.escape(f"{printed:.{dp}f}" if dp else str(int(printed)))
    if not re.search(rf"(?<![0-9.]){pat}(?![0-9])", TEX_FLAT):
        missing.append(f"{name}: {printed} is checked but not found in "
                       f"report.tex (claim removed or reworded?)")

# A claim can be verified and still have a WRONG TWIN elsewhere in the text. The
# presence loop above passes as soon as 14.8 appears once, so a stray "15.7%"
# describing that same gap sat in Results undetected. Near-miss values for a
# real claim are therefore banned outright, with the reason, so the next person
# who meets the failure knows which number is the true one.
BANNED = [
    ("15.7",   "a wrong value for the IQL-A2C gap; the gap is 14.8%"),
    ("16~kJ",  "the pre-measurement guess for A2C exploration; it is 12.8 kJ"),
    (r"31\\times", "the pre-measurement guess for the cost ratio; it is 18-39x"),
    # The arm's result is the FIVE-SEED pooled 4.482. 4.420 is seed 42 alone,
    # the number that motivated the confirmation run. Quoting it as the arm's
    # result is the same wrong-twin failure that put 15.7 in a built PDF.
    ("4.420", "seed 42 alone; the arm's five-seed result is 4.482 J/Mb/s"),
]
PROSE_FLAT = PROSE.replace("{,}", "").replace("\\,", "")
PROSE_FLAT = re.sub(r"(?<=\d),(?=\d\d\d(?![0-9]))", "", PROSE_FLAT)
banned = []
for pat, why in BANNED:
    if re.search(rf"(?<![0-9.]){pat}(?![0-9])", PROSE_FLAT):
        banned.append(f"{pat} appears in report.tex -- {why}")

print("=" * 70)
print(f"  {ok}/{len(CHECKS)} numeric claims match the data")
for m in missing:
    print("  NOTE " + m)
if fails or banned:
    print("=" * 70)
    for f in fails:
        print("  FAIL " + f)
    for b in banned:
        print("  BANNED " + b)
    print(f"\n{len(fails) + len(banned)} problem(s): "
          f"{len(fails)} claim(s) disagree with the data, "
          f"{len(banned)} banned value(s) still in the text")
    sys.exit(1)
print("=" * 70)
print("ALL REPORT CLAIMS MATCH THE DATA")
