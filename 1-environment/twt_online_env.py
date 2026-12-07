#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# # twt_online_env.py
#
# **What it is:** the ns-3 Wi-Fi simulator presented to Stable-Baselines3
# as an ordinary Gymnasium environment, so PPO, A2C and DQN can learn
# inside it.
#
# ## Why this file exists
#
# This is the heart of the project. The offline half of the study already
# had a working evaluation loop that drives the simulator one decision at a
# time. Rather than write a second loop for online learning, this file
# turns that same loop inside out, so both halves of the comparison use
# identical code to talk to the simulator.
#
# The trick is a fake policy object whose `act()` call blocks on a pipe.
# The real evaluator is handed that object and runs normally; meanwhile
# `step()` pushes an action down the pipe and waits for the next
# observation to come back. Because the published loop is untouched, the
# online problem is provably the same problem the offline agents were
# scored on -- not a re-implementation that merely looks similar.
#
# Each episode runs in its own child process. That is not caution: the ns-3
# bridge installs a signal handler and refuses to start on a worker thread,
# and a second simulator in the same process crashes in Boost shared
# memory. A child process also means a simulator segfault cannot take the
# learner down with it.
#
# ## What happens when it runs, step by step
#
# 1. `reset()` starts a fresh child process on the next training world and
#    waits for its first observation.
# 2. `step(action)` sends the chosen action through the pipe, lets the
#    simulator advance one control interval, and reads back the new state.
# 3. The reward is computed from that transition by `online_reward.py`, so
#    the agent optimises exactly the objective the offline agents were
#    trained on.
# 4. After 42 decisions the episode ends, the child exits, and the next
#    `reset()` draws a new world.
#
# ## What it reads, and what it writes
#
# - **Reads** the simulator through `offline_evaluate.py`, and the reward
#   through `online_reward.py` / `reward_presets.py`.
# - **Writes** nothing to disk itself. The training script owns all output.
# - **Used by** `train_online.py`, every experiment's trainer under
#   `4-experiments/`, `one_episode.py`, and
#   `6-verification/gate2_env_identity.py`.
#
# This is the Gym environment: 760 discrete actions, a 130-dimensional state,
# 42 decisions per episode. It runs each episode in a child **process**, not a
# thread, because ns-3's Python bridge installs a signal handler and only works
# on the main thread of its own process.
#
# ## How to run it
#
# ```bash
# # not run directly -- imported by train_online.py and one_episode.py
# python3 ../1-environment/one_episode.py --seed 100   # smoke-test it
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

"""
twt_online_env.py -- the logged MDP, turned inside out into a Gymnasium env.

THE POINT. `offline_evaluate.run_episode` (a verbatim copy of the evaluator the
published Table II was produced with) is ALREADY a step loop:

    recv -> state/obs -> components -> policy.act(state, obs) -> send -> repeat

so the online environment is obtained by INVERTING it, not by reimplementing it.
A `_PipePolicy` whose `.act()` blocks on a pipe is handed to the unmodified
`run_episode`; `step()` hands it an action and waits for the next observation.
The online MDP is then identical to the evaluated one by construction.
Re-deriving the state encoding, the load profile or the shared-memory protocol
here would be the single easiest way to make the offline/online comparison
meaningless.

WHY A CHILD PROCESS AND NOT A THREAD. The first version of this file ran
`run_episode` on a worker thread, which is what the design notes called for. It
fails: `ns3ai_utils.Experiment.__init__` installs a SIGINT handler, and
`signal.signal()` raises "signal only works in main thread of the main
interpreter". Monkey-patching `signal` around the constructor would work and is
wrong -- that handler is what kills the ns-3 subprocess, and suppressing it
leaks simulators. So `run_episode` is given the MAIN thread of a child process
and control is inverted through the pipe inside `act()`. This also isolates an
ns-3 segfault from the learner, which a thread could not.

REWARD ALIGNMENT -- THE SUBTLE PART, MEASURED NOT ASSUMED. Eq. (1) mixes two
decision windows. A lag scan over the training npz (2026-11-17):

    component                     k=-1     k=0      k=+1     k=+2    peak
    r_sum      vs throughput    +0.5129  +0.5688  +0.6552  +0.5592   k=+1
    r_fairness vs throughput    +0.4945  +0.5819  +0.6637  +0.6047   k=+1
    Eq.(1)     vs energy        -0.3516  -0.4182  -0.3353  -0.3287   k=0

`build_energy_v2.py` reads energy from `states[i]`, while the stored `r_sum` and
`r_fairness` are measured over `next_states[i]`. So for action a_i:

    r_i = Eq1( E(s_i),  r_sum(s_{i+1}),  r_fair(s_{i+1}) )

The energy term charges a_i for the window BEFORE it; the throughput and
fairness terms credit it with the window AFTER. That is what the five offline
policies were trained on, so it is what this env reproduces. Feeding all three
terms from one observation -- the obvious implementation -- is wrong, and no
gate on the reward CONSTANTS can catch it, because the constants are right and
only the operands are misaligned.

This is also a third independent reason the ten-decision hold matters: with an
action held ten decisions, both windows are governed by the same action nine
times out of ten, so the mixed alignment is nearly harmless. At hold = 1 the
energy and throughput terms of a single reward refer to different actions.

ONE SEGMENT PER EPISODE IS MANDATORY. Reusing a shared-memory name raises
`boost::interprocess_exception::library_error` on the second episode, so
`seg_name` carries a per-episode counter and `close()` reaps `/dev/shm`.
"""
import multiprocessing as mp
import os
import sys

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:                                    # pragma: no cover
    # Exit 3, not 1. Throughout this project 1 means "the thing we checked is
    # wrong" and 3 means "the thing we needed is not on this machine";
    # run_all.sh skips on 3 and stops on 1. Exiting 1 here made a plain
    # missing dependency look like a failed environment-identity proof.
    sys.stderr.write(
        "gymnasium is required and is not installed.\n\n"
        "From the repository root:\n"
        "    python3 -m venv venv\n"
        "    ./venv/bin/pip install -r requirements.txt\n"
        "then run this with ./venv/bin/python.\n\n"
        "Only training and the environment gate need it. Rebuilding the\n"
        "tables and checking every number in the report do not:\n"
        "    bash report/verify.sh\n")
    sys.exit(3)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from online_reward import total_energy                        # noqa: E402
from reward_presets import make_reward, REWARD_KINDS          # noqa: E402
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

import offline_evaluate as OE                                 # noqa: E402
from reward_functions import reward_per_sta_with_fairness      # noqa: E402

# "spawn" rather than "fork": the parent may already hold torch threads, and a
# forked child that inherits them can deadlock before ns-3 even starts.
_CTX = mp.get_context("spawn")

N_ACTIONS = 760
STATE_DIM = 130
DECISIONS_PER_EPISODE = 42          # nominal; the simulator decides when to stop


class _Abort(Exception):
    """Raised inside the child to unwind run_episode when the parent closes."""


class _PipePolicy:
    """A policy whose `.act()` is answered by the parent process.

    Handed to the UNMODIFIED run_episode. `twt_enabled` is read by run_episode
    to decide the scenario's enableTwt setting; True matches every learned arm
    in the published table.
    """

    twt_enabled = True

    def __init__(self, conn, name="online"):
        self.name = name
        self._conn = conn

    def reset(self):
        pass

    def act(self, state, obs):
        # Components of THIS decision's window. run_episode computes the same
        # quantities for its own trace; computing them here keeps the env's
        # reward independent of how that trace is post-processed.
        _rf, r_sum, r_fair, r_net = reward_per_sta_with_fairness(
            {"sta_observations": obs}, return_components=True, preset="energy")
        # r_network is forwarded as well: the inherited presets weight it
        # directly, and discarding it (as the first version did) would make
        # three of the four online rewards impossible to compute.
        self._conn.send(("step", np.asarray(state, dtype=np.float64),
                         float(r_sum), float(r_fair), float(r_net)))
        a = self._conn.recv()
        if a is None:
            raise _Abort
        return int(a)


def _child_main(conn, cfg):
    """Runs in the child's MAIN thread, which is what ns3ai_utils requires."""
    try:
        res = OE.run_episode(
            _PipePolicy(conn), cfg["seed"], cfg["seg"],
            nonstationary=cfg["nonstationary"],
            sp_aligned=cfg["sp_aligned"],
            sleep_guard_us=cfg["sleep_guard_us"],
            hold_steps=1)                 # the env owns the hold, not run_episode
        conn.send(("done", res))
    except _Abort:
        conn.send(("aborted", None))
    except BaseException as e:            # noqa: BLE001 - reported to the parent
        import traceback
        conn.send(("error", f"{e!r}\n{traceback.format_exc()}"))
    finally:
        try:
            conn.close()
        except Exception:
            pass


class TwtOnlineEnv(gym.Env):
    """One ns-3 episode per `reset()`; one decision (or `hold_steps`) per `step()`.

    Parameters mirror the evaluator's so an online arm and a published arm can
    be put under a single configuration. The defaults are the published
    evaluation configuration: service-period aligned, sleep guard disabled.
    """

    metadata = {"render_modes": []}

    def __init__(self, seg_prefix="on", hold_steps=10, nonstationary=True,
                 sp_aligned=True, sleep_guard_us=0, energy_source="state",
                 reward_constants=None, seed_pool=None, worker=0,
                 max_decisions=DECISIONS_PER_EPISODE, reward_kind="eq1",
                 reset_timeout_s=240.0, step_timeout_s=120.0):
        super().__init__()
        self.observation_space = spaces.Box(-np.inf, np.inf, (STATE_DIM,), np.float64)
        self.action_space = spaces.Discrete(N_ACTIONS)

        if reward_kind not in REWARD_KINDS:
            raise ValueError(f"reward_kind must be one of {REWARD_KINDS}")
        self.reward_kind = reward_kind
        self.reward_fn = make_reward(reward_kind, reward_constants)
        # energy_source only means anything for Eq.(1); reject the combination
        # rather than silently ignoring it.
        if energy_source != "state" and reward_kind != "eq1":
            raise ValueError("energy_source applies only to reward_kind='eq1'")
        self.energy_source = energy_source
        self.hold_steps = int(hold_steps)
        if self.hold_steps < 1:
            raise ValueError("hold_steps must be >= 1")
        # The simulator yields 43 observations and so 42 rewards: the first
        # observation precedes any action of ours, exactly as run_episode's
        # `if step > 0` guard encodes. Without this cap the env would emit a
        # 43rd step carrying no reward, which both injects a spurious 0 into
        # the return and inflates the interaction budget by 1/42 = 2.4 % --
        # and that budget is the control variable of the whole comparison.
        self.max_decisions = int(max_decisions)
        # UNATTENDED SAFETY. Without these the env blocks forever when the
        # simulator dies or wedges: the ns-3 process sits alive holding its
        # segment and `conn.recv()` never returns. That is the exact hang a
        # process-existence watchdog cannot see, and it cost this project three
        # days once already. A timeout turns a hang into an ordinary exception
        # that the supervisor can retry, so progress is always either made or
        # reported. Generous relative to the measured ~16 s reset and ~3 s
        # step, because a loaded 8-core box running K workers is much slower
        # than an idle one.
        self.reset_timeout_s = float(reset_timeout_s)
        self.step_timeout_s = float(step_timeout_s)
        self.nonstationary = bool(nonstationary)
        self.sp_aligned = bool(sp_aligned)
        self.sleep_guard_us = sleep_guard_us
        # Segment names must be unique for the lifetime of the process AND
        # across concurrent workers, hence prefix + worker + counter (+ seed,
        # which run_episode appends itself).
        self.seg_prefix = f"{seg_prefix}w{int(worker)}e"
        self.seed_pool = list(seed_pool) if seed_pool is not None else list(range(100, 2506))

        self._episode = 0
        self._proc = None
        self._conn = None
        self._result = None
        self._prev_energy = None      # E(s_i), carried across the step boundary
        self._last_state = None
        self._decisions = 0
        self._rng = np.random.default_rng(0)
        self.last_info = {}

    # ------------------------------------------------------------ lifecycle
    def _stop_worker(self):
        """Unwind the child politely, then make sure it is gone."""
        if self._proc is None:
            return
        try:
            self._conn.send(None)            # make a blocked act() raise _Abort
        except Exception:
            pass
        self._proc.join(timeout=30)
        if self._proc.is_alive():            # a hung simulator never returns
            self._proc.terminate()
            self._proc.join(timeout=10)
            if self._proc.is_alive():
                self._proc.kill()
                self._proc.join(timeout=10)
        try:
            self._conn.close()
        except Exception:
            pass
        self._proc, self._conn = None, None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._stop_worker()
        if seed is None:
            seed = int(self._rng.choice(self.seed_pool))
        self.episode_seed = int(seed)
        self._episode += 1
        seg = f"{self.seg_prefix}{self._episode}_"

        cfg = dict(seed=self.episode_seed, seg=seg,
                   nonstationary=self.nonstationary,
                   sp_aligned=self.sp_aligned,
                   sleep_guard_us=self.sleep_guard_us)
        self._result = None
        parent, child = _CTX.Pipe(duplex=True)
        self._proc = _CTX.Process(target=_child_main, args=(child, cfg),
                                  daemon=True, name=f"ns3-{seg}{self.episode_seed}")
        self._proc.start()
        child.close()                        # only the child keeps its end
        self._conn = parent

        try:
            kind, *rest = self._recv(self.reset_timeout_s)
        except BaseException:
            self._stop_worker()
            self._reap_segments()
            raise
        if kind != "step":
            raise RuntimeError(f"episode {seg} seed {self.episode_seed} produced "
                               f"no decisions ({kind}: {rest[0] if rest else ''})")
        state = rest[0]
        self._last_state = state
        self._prev_energy = float(total_energy(state)[0])
        self._decisions = 0
        self.last_info = {"seed": self.episode_seed, "segment": seg}
        return state.copy(), dict(self.last_info)

    def _recv(self, timeout=None):
        """Receive one message, turning a child failure OR HANG into an exception."""
        if timeout is None:
            timeout = self.step_timeout_s
        if not self._conn.poll(timeout):
            raise TimeoutError(
                f"no message from the ns-3 child in {timeout:.0f}s "
                f"(seed {getattr(self, 'episode_seed', '?')}, "
                f"decision {self._decisions}); treating as a hang")
        try:
            msg = self._conn.recv()
        except EOFError as e:
            raise RuntimeError("ns-3 child exited without sending a result") from e
        if msg[0] == "error":
            raise RuntimeError(f"ns-3 child failed:\n{msg[1]}")
        return msg

    def _finish(self, action):
        """Send one more action so run_episode's loop ends and returns.

        The result dict (total energy, throughput, OFDMA share) only exists
        after that loop breaks, so the episode cannot simply be abandoned at
        decision 42 -- aborting the child would discard exactly the numbers the
        evaluation needs. One extra action is sent and NOT counted as an env
        step, which is what keeps `len(rewards) == run_episode["steps"]`.
        """
        for _ in range(3):
            self._conn.send(int(action))
            msg = self._recv()
            if msg[0] != "step":
                if msg[0] == "done":
                    self._result = msg[1]
                return
        raise RuntimeError(
            f"simulator still producing decisions past max_decisions="
            f"{self.max_decisions}; the episode length assumption is wrong")

    # ----------------------------------------------------------------- step
    def _one_decision(self, action):
        """Advance exactly one decision. Returns (state, reward, done)."""
        self._conn.send(int(action))
        msg = self._recv()
        if msg[0] != "step":
            if msg[0] == "done":
                self._result = msg[1]
            return None, 0.0, True
        _kind, state, r_sum, r_fair, r_net = msg
        # Eq.(1) is MIXED ALIGNMENT, deliberately: energy from the state the
        # action was chosen in, throughput/fairness from the window it
        # produced. The presets are uniformly aligned and ignore prev_energy.
        r = self.reward_fn(self._prev_energy, r_sum, r_fair, r_net)
        self._prev_energy = float(total_energy(state)[0])
        self._last_state = state
        self._decisions += 1
        return state, float(r), False

    def step(self, action):
        if self._proc is None:
            raise RuntimeError("step() before reset()")
        total_r, done, state = 0.0, False, self._last_state
        n = 0
        info_early = False
        # Action repeat = the semi-MDP option. The reward of the option is the
        # SUM of its decisions' rewards, so the agent's objective is the same
        # undiscounted quantity the offline arms were scored on.
        for _ in range(self.hold_steps):
            state, r, done = self._one_decision(action)
            if done:
                # The child finished earlier than max_decisions. Every logged
                # episode ran the full 42, so this is worth surfacing.
                info_early = True
                break
            total_r += r
            n += 1
            if self._decisions >= self.max_decisions:
                self._finish(action)
                done = True
                break
        info = dict(self.last_info)
        info.update(decisions=self._decisions, decisions_this_step=n)
        if info_early:
            info["ended_early"] = True
        if done:
            self._stop_worker()
            if self._result:
                info["episode_result"] = self._result
                info["energy_mj_total"] = self._result.get("energy_mj_total")
                info["throughput_mbps"] = self._result.get("throughput_mbps")
            obs = (self._last_state if self._last_state is not None
                   else np.zeros(STATE_DIM))
            return obs.copy(), total_r, True, False, info
        return state.copy(), total_r, False, False, info

    # ---------------------------------------------------------------- close
    def _reap_segments(self):
        """Remove this env's own segments only, never a concurrent worker's.

        The child's `finally: del exp` releases the segment on a clean exit, but
        a kill or a hang leaves one mapped, and a leak fills /dev/shm until
        every later episode dies at segment creation. Matching on this env's
        own prefix is what keeps K parallel workers from reaping each other.
        """
        try:
            for f in os.listdir("/dev/shm"):
                if f.startswith(self.seg_prefix):
                    os.unlink(os.path.join("/dev/shm", f))
        except Exception:
            pass

    def close(self):
        self._stop_worker()
        self._reap_segments()
