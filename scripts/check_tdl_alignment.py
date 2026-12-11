#!/usr/bin/env python3
"""Observation/action alignment checks for the TSC-DelayLight full env.

Checks created after the 2026-12-11 freeze investigation:

1. ``fast_substep`` (one full observation per 5 s control interval) matches
   the slow path (full observation every simulated second) at every control
   boundary, for identical net/route/seed/actions.
2. tshub's choose_next_phase needs control_objects() every simulated second;
   a phase switch must yield the paper's 3 s yellow before the target green.

Usage::

    SUMO_HOME=/usr/share/sumo PYTHONPATH=src:/usr/share/sumo/tools \
      /home/dk/anaconda3/envs/phase0_tscdl/bin/python scripts/check_tdl_alignment.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsc_thesis.baselines.tsc_delaylight.full_env import (  # noqa: E402
    SCENARIOS,
    TSCDelayLightEnv,
)

SCENARIO = "train_four_345"
ACTIONS = [0, 1, 2, 3, 0, 2, 1, 3, 1, 0, 2, 0]
NET = ROOT / "external/q2_2026/TSC-DelayLight/SumoNets" / SCENARIOS[SCENARIO]["folder"] / "env" / SCENARIOS[SCENARIO]["default_net"]
ROUTE = ROOT / "external/q2_2026/TSC-DelayLight/SumoNets" / SCENARIOS[SCENARIO]["folder"] / "routes" / SCENARIOS[SCENARIO]["routes"][0]


def make_env(fast_substep: bool):
    env = TSCDelayLightEnv(
        scenario=SCENARIO,
        net=str(NET),
        route=str(ROUTE),
        seed=42,
        fast_substep=fast_substep,
    )
    obs, _info = env.reset(seed=42)
    return env, obs


def run(fast_substep: bool) -> dict:
    env, obs = make_env(fast_substep)
    base = env._base
    tid = env.tls_id
    rec = {"obs": [obs], "rew": [], "sim": [], "phase": [], "state": []}
    for action in ACTIONS:
        obs, reward, terminated, truncated, _info = env.step(action)
        rec["obs"].append(obs)
        rec["rew"].append(reward)
        rec["sim"].append(base.sim_step)
        rec["phase"].append(base.sumo.trafficlight.getPhase(tid))
        rec["state"].append(base.sumo.trafficlight.getRedYellowGreenState(tid))
        if terminated or truncated:
            break
    env.close()
    return rec


def main() -> int:
    fast = run(True)
    slow = run(False)

    if len(fast["obs"]) != len(slow["obs"]):
        print(f"FAIL: step count {len(fast['obs'])} vs {len(slow['obs'])}")
        return 1
    for i, (a, b) in enumerate(zip(fast["obs"], slow["obs"])):
        if not np.allclose(a, b, atol=1e-5):
            print(f"FAIL: obs mismatch at control step {i}, max|diff|={np.abs(a - b).max():.3e}")
            return 1
    if not np.allclose(fast["rew"], slow["rew"], atol=1e-6):
        print(f"FAIL: reward mismatch {fast['rew']} vs {slow['rew']}")
        return 1
    if fast["sim"] != slow["sim"]:
        print(f"FAIL: sim time mismatch {fast['sim']} vs {slow['sim']}")
        return 1
    if fast["phase"] != slow["phase"]:
        print(f"FAIL: SUMO phase mismatch {fast['phase']} vs {slow['phase']}")
        return 1
    if fast["state"] != slow["state"]:
        print("FAIL: SUMO signal state mismatch")
        return 1
    print(f"OK: fast_substep == slow path for {len(ACTIONS)} control steps "
          f"({fast['sim'][-1]:.0f} simulated seconds)")

    # Yellow duration: switch phase 0 -> 1 at t=0 and sample every second.
    env, _obs = make_env(False)
    base = env._base
    tid = env.tls_id
    yellow_seconds = 0
    for _ in range(5):
        base.step({"tls": {tid: 1}})
        if "y" in base.sumo.trafficlight.getRedYellowGreenState(tid):
            yellow_seconds += 1
    env.close()
    if yellow_seconds != 3:
        print(f"FAIL: expected 3 s yellow, got {yellow_seconds}")
        return 1
    print("OK: phase switch yields 3 s yellow")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
