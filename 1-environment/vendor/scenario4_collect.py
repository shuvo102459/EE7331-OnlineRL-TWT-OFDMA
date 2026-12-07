#!/home/shuvo/NS3-project/EHRL/bin/python3.11
# ---------------------------------------------------------------------------
# # scenario4_collect.py
#
# **What it is:** the bridge to the ns-3 simulator and the state encoder,
# copied unchanged from the offline project.
#
# ## Why this file exists
#
# This file knows how to start the simulator, hand it an action and read
# back the 130-number state vector. It is vendored verbatim for the same
# reason as the reward: re-deriving the state encoding would be the easiest
# way to make the two halves of the study incomparable without anyone
# noticing.
#
# One thing was adapted -- it finds the simulator by walking up the
# directory tree looking for the `ns3` launcher, rather than counting `..`
# levels, because this copy sits one directory deeper than the original and
# a fixed count pointed at the wrong place.
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ## What it reads, and what it writes
#
# - **Reads** the ns-3 shared-memory bridge.
# - **Writes** one `.jsonl` of transitions per spawn when run as a collector.
# - **Used by** `offline_evaluate.py`, which imports its simulator plumbing.
#
# **Vendored, not written here.** This is how the 101,052-transition offline
# dataset was logged in the first place, at a cost of 499,176 J. It is kept
# because the online study reuses its connection to the simulator, and because
# the logging cost the report quotes is only checkable if the logger is here.
#
#
# ## How to run it
#
# It is imported by `offline_evaluate.py`. It can also collect, which is how
# the offline dataset was made, but that is the earlier study's job and
# rerunning it would cost another 499,176 J:
#
# ```bash
# python3 scenario4_collect.py --seed 1000 --spawn-id 0 \
#     --output rl-data/spawn_0.jsonl
# ```
# ---------------------------------------------------------------------------

"""
Data collection for DQN retraining using scenario4_rl_twt_ofdma.

Runs scenario4 with random (schedule_id, assign_id) actions and collects
(state, action, metrics, next_state) tuples compatible with stack-rl-data.py.

This produces semantically correct training data: the same action table
and state encoding that scenario4_ns3ai_agent.py uses at inference time.

Usage:
    python3 scenario4_collect.py --seed 1000 --spawn-id 0 --output rl-data/spawn_0.jsonl
"""

import sys
import os
import argparse
import json
import random
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
# Found by walking up to the directory holding the ns3 launcher, not by
# counting '..' levels: this file is vendored one subdirectory deeper than the
# RL-room original, so a fixed level count silently resolved to contrib/ai and
# every path built from it (python_utils, ns3Path) pointed nowhere.
def _find_ns3_root(start):
    d = start
    while True:
        if os.path.isfile(os.path.join(d, 'ns3')):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            raise SystemExit(f"no ns-3 root (a dir containing 'ns3') above {start}")
        d = parent

_NS3_ROOT = _find_ns3_root(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_NS3_ROOT, 'contrib', 'ai', 'python_utils'))
# Appended, not inserted: the 16-station binding (ns3ai_scenario4_py) is built
# into RL-room, but RL-room also holds the ORIGINAL copies of this module and
# reward_functions.py. Appending makes the binding reachable while leaving the
# vendored .py files ahead of it, so a 32-station run cannot pick up 16-station
# code. The 32-station binding is built into this directory instead.
sys.path.append(os.path.join(_NS3_ROOT, 'contrib', 'ai', 'examples',
                             'MobiCom', 'twt', 'RL-room'))

from ns3ai_utils import Experiment

# ── Constants (must match scenario4_rl_twt_ofdma.cc) ──────────────────────────
# Station count is now configurable so a 32-STA scalability arm can reuse this
# module unchanged. Default 16 reproduces every result in the v1 baseline.
NUM_STA     = int(os.environ.get("TWT_NUM_STA", "16"))

# The ns-3 binary and the pybind module each declare ScenEnvStruct from their
# own compile-time station count. Nothing checks that the two agree at runtime:
# if they disagree the shared segment is read at the wrong stride, so every
# observation is silently wrong and the run still "succeeds". Pairing them here
# is the only place a caller cannot get it wrong.
_BINDINGS = {
    16: ("ns3ai_scenario4_py",       "scenario4_rl_twt_ofdma"),
    32: ("ns3ai_scenario4_py_sta32", "scenario4_rl_twt_ofdma_sta32"),
}
if NUM_STA not in _BINDINGS:
    raise SystemExit(
        f"TWT_NUM_STA={NUM_STA} has no binding. Add a pybind module and an ns-3 "
        f"target for it; known: {sorted(_BINDINGS)}")
_mod, NS3_TARGET = _BINDINGS[NUM_STA]
py_binding = __import__(_mod)

# Guard the pairing anyway: the binding exposes its arrays as Python lists, so
# their length is the station count it was compiled with.
_probe = len(py_binding.PyScenEnvStruct().device_class)
if _probe != NUM_STA:
    raise SystemExit(
        f"{_mod} was built for {_probe} stations but TWT_NUM_STA={NUM_STA}. "
        f"Rebuild it (./ns3 build) before running.")

DELTA_STEP  = 20
BI_DURATION = 0.1024       # seconds per BI
TIME_WINDOW = DELTA_STEP * BI_DURATION   # 2.048 s per RL step
SEG_NAME = "TwtScen4RL"
SHM_SIZE = 65536

# Per-class demand rates — must match DEMAND_MBPS[4] in rl-agent-scenario-v2.cc
# 0=IoT(0.256 Mbps), 1=Camera(2.000 Mbps), 2=Voice(0.064 Mbps), 3=Streamer(5.000 Mbps)
# Offered IP-layer load per class, NOT the OnOff peak DataRate:
#   offered = peak * duty * (payload + 28) / payload,  duty = E[on]/(E[on]+E[off])
# Peak rate overstated demand up to 4.39x and pinned 72.3% of station-samples
# at qnorm == 1.0. Must match rl-agent-scenario-v2.cc, scenario4_ns3ai_agent.py
# and stats_eval.py::_offered_ip_mbps.
_DEMAND_MBPS_BASE = [0.058368, 2.037333, 0.030080, 3.400000]

# Mirrors g_loadScale / RateOf() in the scenario. The delay proxy and qnorm below
# divide observed bytes by these rates, so if ns-3 is told --loadScale 0.5 and
# this is left at 1.0 the agent sees a backlog and a delay that the traffic
# cannot produce. Both sides must be set together; the runner sets both.
LOAD_SCALE  = float(os.environ.get("TWT_LOAD_SCALE", "1.0"))
DEMAND_MBPS = [r * LOAD_SCALE for r in _DEMAND_MBPS_BASE]
QNORM_DENOM = 10000.0  # bytes — matches C++ denominator in qnorm computation

# ── Action table (same as scenario4_ns3ai_agent.py) ───────────────────────────
NUM_SCHEDULES   = 20
NUM_ASSIGNMENTS = 19
ACTION_TABLE = [(_s, _a) for _s in range(NUM_SCHEDULES) for _a in range(NUM_ASSIGNMENTS)]
NUM_TWT_ACTIONS = len(ACTION_TABLE)   # 380 (20 schedules × 19 assignments)
# Full joint space: a = ofdma_bit*380 + schedule*19 + assignment, matching the
# 760-way index the evaluation scenario decodes. The scenario and the pybind
# binding have ALWAYS carried a per-decision `ofdma_enabled` field (applied at
# scenario4_rl_twt_ofdma.cc:515), but collection never set it -- it sampled 380
# TWT actions and left OFDMA as a run-level CLI flag. The historical 49.2/50.8
# OFDMA split therefore came from whole episodes being on or off, so the dataset
# never contained a within-episode switch and the agent could not learn WHEN to
# toggle. Sampling the bit per decision is what makes the joint action space real.
NUM_ACTIONS = 2 * NUM_TWT_ACTIONS     # 760


def jain_fairness(vals):
    v = np.array(vals, dtype=float)
    s = v.sum()
    if s <= 0 or len(v) == 0:
        return 1.0
    return (s ** 2) / (len(v) * (v ** 2).sum() + 1e-12)


def _qnorm_demand_deficit(d_bytes_i, device_class_i):
    """Compute qnorm as demand-deficit bytes / QNORM_DENOM.
    Matches the formula in rl-agent-scenario-v2.cc exactly:
      expBytes = demand_rate * 1e6/8 * dt
      actBytes = tput * 1e6/8 * dt  (= d_bytes_tx[i])
      qBytes   = max(0, expBytes - actBytes)
      qnorm    = min(qBytes / 10000, 1.0)
    """
    demand_bytes = DEMAND_MBPS[int(device_class_i)] * 1e6 / 8.0 * TIME_WINDOW
    q_bytes = max(0.0, demand_bytes - d_bytes_i)
    return min(q_bytes / QNORM_DENOM, 1.0)


def extract_state(env):
    """
    Build 130-dim state: [total_tp, fairness, STA_0..15 × 8 features].
    qnorm uses demand-deficit bytes — matches rl-agent-scenario-v2.cc exactly.
    """
    d_bytes   = np.array(env.d_bytes_tx,    dtype=float)
    d_energy  = np.array(env.d_energy,      dtype=float)
    d_drops   = np.array(env.d_mpdu_drops,  dtype=float)
    dev_class = np.array(env.device_class,  dtype=int)

    total_tp = d_bytes.sum() * 8.0 / (TIME_WINDOW * 1e6)
    fairness = jain_fairness(d_bytes)

    state = [total_tp, fairness]
    for i in range(NUM_STA):
        tp_i  = d_bytes[i] * 8.0 / (TIME_WINDOW * 1e6)
        qnorm = _qnorm_demand_deficit(d_bytes[i], dev_class[i])
        bsr50 = min(qnorm * 1.5, 1.0)
        bsr75 = min(qnorm * 1.2, 1.0)
        bsr95 = min(qnorm * 0.8, 1.0)
        eff   = (d_bytes[i] * 8.0 / 1e6) / max(d_energy[i], 0.001)
        state.extend([tp_i, qnorm, bsr50, bsr75, bsr95, eff, d_drops[i], d_energy[i]])

    return np.array(state, dtype=np.float32)


def build_sta_observations(env):
    """
    Build per-STA observation list compatible with reward_functions.py.
    All 16 STAs are included so fairness is computed over the full set.
    qnorm uses demand-deficit bytes — matches rl-agent-scenario-v2.cc exactly.
    """
    d_bytes   = list(env.d_bytes_tx)
    d_energy  = list(env.d_energy)
    d_drops   = list(env.d_mpdu_drops)
    dev_class = list(env.device_class)
    duty      = list(env.duty_cycle)
    # Queue depth in bytes, straight from the simulator. Stored so a
    # latency-constrained reward can be built offline: by Little's law the
    # queueing delay is backlog / service rate. The env struct carries no
    # latency field, and the reward must be recomputable from the logged record
    # alone -- otherwise a new objective would mean a new collection.
    qbytes    = list(env.queue_size_bytes)

    obs = []
    for i in range(NUM_STA):
        tp_i  = d_bytes[i] * 8.0 / (TIME_WINDOW * 1e6)
        qnorm = _qnorm_demand_deficit(d_bytes[i], dev_class[i])
        bsr50 = min(qnorm * 1.5, 1.0)
        bsr75 = min(qnorm * 1.2, 1.0)
        bsr95 = min(qnorm * 0.8, 1.0)
        eff   = (d_bytes[i] * 8.0 / 1e6) / max(d_energy[i], 0.001)
        obs.append({
            "sta_id":               i,
            "throughput_mbps":      tp_i,
            "efficiency":           eff,
            "energy_consumed_mj":   d_energy[i],
            "bsr_mean_occupancy":   qnorm,
            "bsr_time_above_50pct": bsr50,
            "bsr_time_above_75pct": bsr75,
            "bsr_time_above_95pct": bsr95,
            "queue_bytes":          qbytes[i],
            # Delay proxy (ms) by Little's law: backlog / OFFERED rate. Dividing
            # by the ACHIEVED rate is unusable -- a station that sent nothing in
            # this window drives the denominator to its floor and the proxy to
            # ~1e9 ms. The offered rate is a per-class constant, never zero, so
            # the proxy stays bounded and physically meaningful: how long this
            # backlog takes to drain at the rate the source actually offers.
            "queue_delay_ms":       qbytes[i] / (DEMAND_MBPS[int(dev_class[i])] * 1e6 / 8.0) * 1000.0,
            "mpdu_drops_expired":   d_drops[i],
            "psdu_timeouts":        0,
            "duty_cycle":           duty[i],
        })
    return obs


def run_single_spawn(seed, spawn_id, output_file, seg_name=None, enable_ofdma=False,
                     nonstationary=False):
    """Run one scenario4 episode with random actions and collect transitions."""
    random.seed(seed)
    np.random.seed(seed)

    output_file = os.path.abspath(output_file)
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)

    # Non-stationary profile. Derived from the episode seed so a run is exactly
    # reproducible, and VARIED across episodes so the agent must infer the regime
    # from the state (backlog) rather than memorise a fixed switch time -- the
    # state carries no clock. 40% of episodes stay stationary so the dataset
    # covers both worlds; without that the agent could learn "always expect a
    # step" and mis-handle steady load.
    load_step_at, load_step_mult = -1.0, 2.0
    if nonstationary:
        _r = random.Random(seed * 7919 + 13)
        if _r.random() < 0.60:
            load_step_at   = round(_r.uniform(30.0, 70.0), 2)
            load_step_mult = round(_r.choice([1.5, 2.0, 2.5]), 2)

    effective_seg = seg_name if seg_name else SEG_NAME
    exp = Experiment(
        targetName=NS3_TARGET,
        ns3Path=_NS3_ROOT,
        msgModule=py_binding,
        handleFinish=True,
        shmSize=SHM_SIZE,
        segName=effective_seg,
    )

    setting = {"seed": seed, "preset": "energy", "segName": effective_seg,
               "enableOfdma": "true" if enable_ofdma else "false",
               "loadStepAtS": load_step_at, "loadStepMult": load_step_mult}
    if load_step_at >= 0:
        print(f"[Spawn {spawn_id}] nonstationary: step at {load_step_at}s x{load_step_mult}")
    elif nonstationary:
        print(f"[Spawn {spawn_id}] nonstationary: stationary episode (control)")
    msgInterface = exp.run(setting=setting, show_output=True)

    transitions = []
    prev_state  = None
    prev_action = None
    prev_obs    = None
    step        = 0

    try:
        while True:
            msgInterface.PyRecvBegin()
            if msgInterface.PyGetFinished():
                print(f"[Spawn {spawn_id}] finished after {step} steps")
                break

            env      = msgInterface.GetCpp2PyStruct()
            is_done  = env.done > 0.5
            state    = extract_state(env)
            sta_obs  = build_sta_observations(env)
            msgInterface.PyRecvEnd()

            # Store transition from previous step
            if prev_state is not None:
                total_tp = sum(s["throughput_mbps"] for s in sta_obs)
                fairness  = jain_fairness([s["throughput_mbps"] for s in sta_obs])
                avg_eff   = sum(s["efficiency"] for s in sta_obs) / NUM_STA
                total_drops = sum(s["mpdu_drops_expired"] for s in sta_obs)
                avg_bsr   = sum(s["bsr_mean_occupancy"] for s in sta_obs) / NUM_STA

                transitions.append({
                    "spawn_id":       spawn_id,
                    "step":           step - 1,
                    "state":          prev_state.tolist(),
                    "action":         prev_action,
                    "next_state":     state.tolist(),
                    "done":           bool(is_done),
                    "throughput":     total_tp,
                    "fairness":       fairness,
                    "efficiency":     avg_eff,
                    "drops":          total_drops,
                    "bsr_occupancy":  avg_bsr,
                    "sta_observations": sta_obs,
                })

            # Random action
            action_idx = random.randint(0, NUM_ACTIONS - 1)
            ofdma_bit  = action_idx // NUM_TWT_ACTIONS
            sched_id, assign_id = ACTION_TABLE[action_idx % NUM_TWT_ACTIONS]

            msgInterface.PySendBegin()
            act = msgInterface.GetPy2CppStruct()
            act.schedule_id   = sched_id
            act.assignment_id = assign_id
            act.ofdma_enabled = ofdma_bit
            msgInterface.PySendEnd()

            prev_state  = state
            prev_action = action_idx
            prev_obs    = sta_obs
            step       += 1

    except Exception as e:
        import traceback
        print(f"[Spawn {spawn_id}] Error: {e}")
        traceback.print_exc()
    finally:
        if transitions:
            transitions[-1]["done"] = True
        del exp

    # Save transitions
    with open(output_file, 'w') as f:
        for t in transitions:
            f.write(json.dumps(t) + "\n")

    print(f"[Spawn {spawn_id}] Saved {len(transitions)} transitions → {output_file}")
    return len(transitions)


def main():
    parser = argparse.ArgumentParser(description="Scenario4 data collection")
    parser.add_argument("--seed",     type=int, required=True)
    parser.add_argument("--spawn-id", type=int, required=True)
    parser.add_argument("--output",   type=str, required=True)
    parser.add_argument("--seg-name", type=str, default=None,
                        help="Shared memory segment name (default: TwtScen4RL)")
    parser.add_argument("--enable-ofdma", action="store_true",
                        help="Collect with UL OFDMA enabled (TwtAwareScheduler). "
                             "Default off — preserves the historical uniform-random, "
                             "OFDMA-off dataset collection behaviour exactly.")
    parser.add_argument("--nonstationary", action="store_true",
                        help="Vary offered load within episodes: 60%% of episodes get a "
                             "Camera+Streamer rate step at a seed-derived time in [30,70]s "
                             "with multiplier in {1.5,2.0,2.5}; the rest stay stationary. "
                             "Off by default, reproducing historical collection exactly.")
    args = parser.parse_args()

    run_single_spawn(args.seed, args.spawn_id, args.output, args.seg_name, args.enable_ofdma,
                     args.nonstationary)


if __name__ == "__main__":
    main()
