# ---------------------------------------------------------------------------
# # reward_functions.py
#
# **What it is:** the per-station reward calculation, copied unchanged from
# the offline project.
#
# ## Why this file exists
#
# This is vendored, not rewritten. It is the function the offline dataset's
# rewards were built from, so copying it byte-for-byte is the only way to
# be sure the online agent is scored on the same quantity.
#
# Treat this file as read-only. If it ever needs changing, both halves of
# the study have to be re-run together, otherwise the comparison breaks
# silently.
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ## What it reads, and what it writes
#
# - **Reads** a reward config JSON when one is passed.
# - **Writes** nothing.
# - **Used by** `offline_evaluate.py` and the identity gates.
#
# **Vendored, not written here.** This is the offline study's own reward code,
# copied in unchanged. It is the reference the online reward is checked
# against, so editing it would defeat the comparison -- if it needs to change,
# change it upstream and re-vendor.
#
#
# ## How to run it
#
# It is imported, never run, and it is vendored -- do not edit it here.
# `6-verification/gate1_reward_identity.py` is what exercises it.
# ---------------------------------------------------------------------------

"""
Reward Function Module

Per-STA reward function with fairness considerations using Jain's Fairness Index.

Three-component reward:
1. R_sum: Sum of per-STA rewards
2. R_fairness: Jain's Fairness Index on reward distribution
3. R_network: Aggregate network metrics

Normalization scales are loaded from normalization_config.json if available,
otherwise defaults are used.
"""

import numpy as np
import json
import os


def load_normalization_config():
    """
    Load normalization scales from config file.
    Falls back to reasonable defaults if file doesn't exist.
    """
    config_path = os.path.join(os.path.dirname(__file__), "normalization_config.json")

    # Default scales (conservative - avoid saturation)
    defaults = {
        "throughput": 20.0,
        "efficiency": 10.0,  # WARNING: Will cause saturation if efficiency > 100!
        "energy": 69.0,
        "drops": 226.0,
        "total_throughput": 100.0,
        "total_energy": 400.0,
        "system_efficiency_target": 0.05,
    }

    if os.path.exists(config_path):
        try:
            with open(config_path, "r") as f:
                config = json.load(f)
                scales = config.get("scales", {})
                print(f"[Reward] Loaded normalization config from {config_path}")
                print(
                    f"[Reward] Scales: efficiency={scales.get('efficiency', defaults['efficiency']):.4g}, "
                    f"energy={scales.get('energy', defaults['energy']):.4g}, "
                    f"total_energy={scales.get('total_energy', defaults['total_energy']):.4g}, "
                    f"system_eff_target={scales.get('system_efficiency_target', defaults['system_efficiency_target']):.4g}"
                )
                return scales
        except Exception as e:
            raise SystemExit(
                f"[Reward] FATAL: could not read {config_path}: {e}\n"
                f"  Refusing to fall back to the built-in defaults. They are not\n"
                f"  close to the tuned scales (total_energy 400 vs 9059.6), and at\n"
                f"  typical energies 400 saturates tanh to exactly 1.0, which makes\n"
                f"  the energy penalty a constant and the reward blind to energy --\n"
                f"  the failure this project already diagnosed and repaired once.\n"
                f"  Regenerate with normalize_reward.py or restore the file.")
    else:
        raise SystemExit(
            f"[Reward] FATAL: no normalization config at {config_path}\n"
            f"  Refusing to fall back to the built-in defaults -- see above.\n"
            f"  Run normalize_reward.py to generate tuned scales.")


# Load scales at module import time
SCALES = load_normalization_config()


def reward_per_sta_with_fairness(metrics, return_components=False, preset="balanced"):
    """
    Three-component reward function:
    1. R_sum: Sum of per-STA rewards
    2. R_fairness: Jain's Fairness Index on reward distribution
    3. R_network: Aggregate network metrics

    Balanced weights for general use (not SWIPT-specific).
    Excludes inactive STAs (duty_cycle < threshold).

    Args:
        metrics: Dictionary containing sta_observations
        return_components: If True, returns (total_reward, R_sum, R_fairness, R_network)
                          If False, returns only total_reward
    """

    sta_observations = metrics.get("sta_observations", [])

    # ========================================================================
    # COMPONENT 1: PER-STA REWARDS (R_sum)
    # ========================================================================

    per_sta_rewards = []

    for sta in sta_observations:
        sta_id = sta["sta_id"]

        # Extract metrics
        throughput = sta["throughput_mbps"]
        efficiency = sta["efficiency"]
        energy = sta["energy_consumed_mj"]
        bsr_mean = sta["bsr_mean_occupancy"]
        bsr_50 = sta["bsr_time_above_50pct"]
        bsr_75 = sta["bsr_time_above_75pct"]
        bsr_95 = sta["bsr_time_above_95pct"]
        mpdu_drops = sta["mpdu_drops_expired"]
        psdu_timeouts = sta["psdu_timeouts"]
        duty_cycle = sta["duty_cycle"]

        # --- Calculate per-STA reward ---

        # Positive components (what we want to maximize)
        # Throughput reward - uses data-driven scale
        throughput_reward = 0.12 * np.tanh(throughput / SCALES["throughput"])

        # STRONG efficiency reward - uses data-driven scale
        # CRITICAL: efficiency ~5000-9000, so scale must be large!
        efficiency_reward = 0.30 * np.tanh(efficiency / SCALES["efficiency"])

        # Low latency bonus (reward when BSR stays below 50%)
        low_latency_bonus = 0.08 * (1.0 - bsr_50)

        # Negative components (what we want to minimize)
        # Energy penalty - uses tanh with data-driven scale for bounded penalty
        energy_penalty = -0.15 * np.tanh(energy / SCALES["energy"])

        # DUTY CYCLE PENALTY - progressive penalty for high duty cycles
        # Equal TWT uses 88% duty cycle, this will heavily penalize it
        if duty_cycle > 0.75:
            duty_cycle_penalty = -0.6 * (
                (duty_cycle - 0.75) ** 2
            )  # Quadratic above 75%
        elif duty_cycle > 0.6:
            duty_cycle_penalty = -0.20 * (duty_cycle - 0.6)
        elif duty_cycle > 0.5:
            duty_cycle_penalty = -0.10 * (duty_cycle - 0.5)
        else:
            duty_cycle_penalty = 0.0

        bsr_penalty = -0.12 * bsr_mean
        bsr_congestion_penalty = -0.10 * bsr_95 - 0.06 * bsr_75
        drop_penalty = -0.10 * np.tanh(mpdu_drops / SCALES["drops"])
        timeout_penalty = -0.08 * np.tanh(psdu_timeouts / 20.0)

        # Combine into per-STA reward
        r_i = (
            throughput_reward
            + efficiency_reward
            + low_latency_bonus
            + energy_penalty
            + duty_cycle_penalty
            + bsr_penalty
            + bsr_congestion_penalty
            + drop_penalty
            + timeout_penalty
        )

        per_sta_rewards.append(r_i)

    # Sum of per-STA rewards
    R_sum = sum(per_sta_rewards)

    # ========================================================================
    # COMPONENT 2: FAIRNESS (R_fairness) - Jain's Fairness Index
    # ========================================================================

    # Compute fairness over ALL STAs
    if len(per_sta_rewards) > 1:
        # Jain's Fairness Index: (sum(x_i))^2 / (n * sum(x_i^2))
        # Range: [1/n, 1], where 1 = perfect fairness
        sum_rewards = sum(per_sta_rewards)
        sum_squared_rewards = sum([r**2 for r in per_sta_rewards])
        n_total = len(per_sta_rewards)

        # Avoid division by zero
        if sum_squared_rewards > 1e-9:
            jfi = (sum_rewards**2) / (n_total * sum_squared_rewards)
        else:
            jfi = 1.0  # If all rewards are zero, consider it fair

        # Normalize JFI to [0, 1] where 1 is best
        # JFI ranges from 1/n (worst) to 1 (best)
        jfi_normalized = (jfi - 1.0 / n_total) / (1.0 - 1.0 / n_total)

        # Convert to reward (higher JFI = better)
        R_fairness = jfi_normalized
    else:
        # Only one STA - perfect "fairness" by definition
        R_fairness = 1.0

    # # Optional: Min-STA safety net (prevent catastrophic STA failure)
    # worst_sta_reward = min(per_sta_rewards)

    # if worst_sta_reward < -0.5:
    #     # Heavy penalty if any STA is doing very poorly
    #     safety_penalty = -2.0 * (0.5 + worst_sta_reward)
    # else:
    #     safety_penalty = 0.0

    # R_fairness += safety_penalty

    # ========================================================================
    # COMPONENT 3: NETWORK AGGREGATE METRICS (R_network)
    # ========================================================================

    R_network = 0.0

    # --- 3a. Total System Throughput ---
    total_throughput = sum([sta["throughput_mbps"] for sta in sta_observations])
    # Uses data-driven scale
    throughput_bonus = 0.08 * np.tanh(total_throughput / SCALES["total_throughput"])
    R_network += throughput_bonus

    # --- 3b. Total Energy Budget ---
    total_energy = sum([sta["energy_consumed_mj"] for sta in sta_observations])
    # Uses tanh with data-driven scale for bounded penalty
    energy_penalty = -0.20 * np.tanh(total_energy / SCALES["total_energy"])
    R_network += energy_penalty

    # --- 3d. Network-Wide Drop Rate ---
    total_drops = sum([sta["mpdu_drops_expired"] for sta in sta_observations])

    # Estimate total packets. IMPORTANT: this must be based on OFFERED load
    # (what the network is trying to deliver), not ACHIEVED throughput. Using
    # achieved throughput here creates a runaway self-amplifying penalty: a
    # schedule that delivers less traffic shrinks its own denominator, so the
    # same (or even a smaller) absolute drop count produces an inflated drop
    # rate purely because the schedule underperformed - double-punishing
    # exactly the tight/energy-saving schedules this reward is supposed to be
    # able to favour. Verified empirically (fixed-schedule probe, 2026-09-14):
    # a 20ms single-group schedule showed drop_rate>4 (400%+) under the old
    # achieved-throughput denominator purely from this effect.
    # Callers that pass total_demand_mbps (offered load, schedule-independent)
    # get the corrected denominator; callers that don't fall back to the old
    # behaviour unchanged.
    total_demand_mbps = metrics.get("total_demand_mbps")
    if total_demand_mbps and total_demand_mbps > 0:
        total_packets_estimate = max(total_demand_mbps * 100, 1)
    else:
        total_packets_estimate = max(total_throughput * 100, 1)  # legacy fallback
    drop_rate = total_drops / total_packets_estimate

    if drop_rate > 0.05:  # >5% drop rate
        drop_penalty = -0.20 * (drop_rate - 0.05) * 10
    else:
        drop_penalty = 0.0
    R_network += drop_penalty

    # --- 3e. Multi-STA Coordination (Number of Active STAs) ---
    num_total = len(sta_observations)

    if num_total > 0:
        coordination_bonus = 0.12 * 1.0  # All STAs present = perfect coordination
    else:
        coordination_bonus = 0.0
    R_network += coordination_bonus

    # --- 3f. System-Level Efficiency (Aggregate Bits/Joule) ---
    if total_energy > 1.0:  # Avoid division by zero
        system_efficiency = total_throughput / total_energy  # Mbps/mJ
        system_eff_target = SCALES["system_efficiency_target"]

        # Reward efficiency above target, penalize below target
        if system_efficiency < system_eff_target:
            # Below target: penalty proportional to gap
            efficiency_gap = system_eff_target - system_efficiency
            efficiency_bonus = -0.8 * (efficiency_gap / system_eff_target)
        else:
            # Above target: bonus with saturation
            efficiency_bonus = 0.4 * np.tanh(system_efficiency / system_eff_target)
    else:
        efficiency_bonus = 0.0
    R_network += efficiency_bonus

    # Reward presets — three operational modes following [Maksud 2026]
    PRESETS = {
        # Balanced: equal emphasis across per-STA performance, fairness, network efficiency
        "balanced":    (0.40, 0.25, 0.35),
        # Energy: de-emphasise per-STA sum, heavily weight network-level energy penalty
        "energy":      (0.25, 0.15, 0.60),
        # Throughput: push per-STA throughput/efficiency, relax network aggregate weight
        "throughput":  (0.55, 0.20, 0.25),
    }
    w_sum, w_fairness, w_network = PRESETS.get(preset, PRESETS["balanced"])

    R_final = w_sum * R_sum + w_fairness * R_fairness + w_network * R_network

    if return_components:
        return R_final, R_sum, R_fairness, R_network
    else:
        return R_final
