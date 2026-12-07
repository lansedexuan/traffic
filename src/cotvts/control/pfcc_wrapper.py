"""PFCC environment wrapper: frozen GA-ACP lookahead + PBRS.

It wraps the plain CoTV environment, so the RL policy/observation structure is
unchanged.  Only TL actions (optional lookahead) and TL rewards (PBRS) differ.

Env vars consumed by ``train_ppo1.py``:
  PFCC=1
  PFCC_CKPT=/abs/path/ga_acp.pt
  PFCC_LOOKAHEAD=1|0
  PFCC_GAMMA=0.999
  PFCC_RISK_LAMBDA=0.5
  PFCC_HISTORY=24
"""
from __future__ import annotations

import os
from collections import deque
from typing import Optional

import numpy as np
from ray.rllib.env import MultiAgentEnv

from .features import build_tl_edge_map, get_real_features, resolve_tl_ids
from .ga_acp_runtime import GAACPRuntime
from .pbrs import PBRSState
from .pfcc import PFCCConfig, PFCCController


def _unpack_step(ret):
    if len(ret) == 5:
        return ret, 5
    if len(ret) == 4:
        obs, rewards, dones, infos = ret
        return (obs, rewards, dones, dones, infos), 4
    raise RuntimeError(f"Unexpected env.step return length: {len(ret)}")


class PFCCWrapper(MultiAgentEnv):
    def __init__(
        self,
        env,
        ckpt_path: Optional[str] = None,
        runtime: Optional[GAACPRuntime] = None,
        lookahead: bool = True,
        pbrs: bool = True,
        gamma: float = 0.999,
        risk_lambda: float = 0.5,
        history_len: int = 24,
        frame_skip: int = 2,
        min_green_steps: int = 10,
        phi_scale: float = 1.0,
    ):
        object.__setattr__(self, "env", env)
        super().__init__()
        if runtime is None:
            ckpt_path = ckpt_path or os.getenv("PFCC_CKPT")
            if not ckpt_path:
                raise ValueError("PFCCWrapper needs ckpt_path/PFCC_CKPT")
            runtime = GAACPRuntime(
                ckpt_path, device=os.getenv("PFCC_DEVICE") or None
            )
        self.runtime = runtime
        self.controller = PFCCController(
            runtime, PFCCConfig(
                risk_lambda=float(risk_lambda), gamma=float(gamma),
            )
        )
        self.lookahead = bool(lookahead)
        self.pbrs = bool(pbrs)
        self.gamma = float(gamma)
        self.history_len = int(history_len)
        self.frame_skip = max(1, int(frame_skip))
        self.min_green_steps = max(0, int(min_green_steps))
        self.phi_scale = float(phi_scale)
        self._step_count = 0
        self._last_switch: dict = {}
        self._aids: list[str] = []
        self._hist: dict = {}
        self._pbrs: list[PBRSState] = []
        self._edge_map: dict = {}
        self._num_local_edges = 0
        self._c_per_agent = int(runtime.config.c_per_tl)

    def __getattr__(self, name):
        if name == "env":
            raise AttributeError("PFCCWrapper.env not set yet")
        return getattr(self.env, name)

    @property
    def unwrapped(self):
        return getattr(self.env, "unwrapped", self.env)

    def _init_state(self, obs) -> None:
        self._aids = resolve_tl_ids(self.env, obs)
        if not self._aids:
            raise RuntimeError("PFCCWrapper found no TL agents")
        if len(self._aids) != self.runtime.config.n_tl:
            raise ValueError(
                f"TL count {len(self._aids)} != GA-ACP n_tl="
                f"{self.runtime.config.n_tl}"
            )
        self._edge_map = build_tl_edge_map(self.env, self._aids)
        self._num_local_edges = int(
            getattr(self.env, "num_local_edges", 0)
            or max(len(v) for v in self._edge_map.values())
        )
        feat = self._features()
        cpa = self._c_per_agent
        self._hist = {
            aid: deque(
                [feat[i * cpa:(i + 1) * cpa].copy()
                 for _ in range(self.history_len)],
                maxlen=self.history_len,
            )
            for i, aid in enumerate(self._aids)
        }
        self._pbrs = [PBRSState(self.gamma) for _ in self._aids]
        self._step_count = 0
        self._last_switch = {
            aid: -self.min_green_steps for aid in self._aids
        }
        self._phi_prev = (
            self._potentials(self._history_matrix(), self._reference_action())
            if self.pbrs else None
        )

    def _features(self) -> np.ndarray:
        return get_real_features(
            self.env, self._aids, self._edge_map,
            self._num_local_edges, self._c_per_agent,
        )

    def _history_matrix(self) -> np.ndarray:
        rows = []
        for t in range(self.history_len):
            rows.append(np.concatenate(
                [self._hist[aid][t] for aid in self._aids]
            ))
        return np.stack(rows, axis=0).astype(np.float32)

    def _action_vector(self, action_dict) -> np.ndarray:
        tl_set = set(self._aids)
        vec = []
        for aid in self._aids:
            a = action_dict.get(aid, 0)
            try:
                flag = 1.0 if float(np.asarray(a).ravel()[0]) > 0.0 else 0.0
            except Exception:
                flag = 0.0
            vec.append(flag)
        cav = []
        for k, a in action_dict.items():
            if k in tl_set:
                continue
            try:
                cav.append(float(np.asarray(a).ravel()[0]))
            except Exception:
                continue
        vec.append(float(np.mean(cav)) if cav else 0.0)
        vec = np.asarray(vec, dtype=np.float32)
        if len(vec) != self.runtime.config.n_actions:
            raise ValueError(
                f"action vector dim {len(vec)} != GA-ACP n_actions="
                f"{self.runtime.config.n_actions}"
            )
        return vec

    def _switch_allowed(self, aid: str, idx: int) -> bool:
        try:
            yellow = getattr(self.env, "currently_yellow", None)
            if yellow is not None and int(yellow[idx]) == 1:
                return False
        except Exception:
            pass
        return (self._step_count - self._last_switch.get(aid, -10**9)
                >= self.min_green_steps)

    def _reference_action(self) -> np.ndarray:
        # State-only reference: hold every TL phase, zero CAV acceleration.
        return np.zeros(self.runtime.config.n_actions, dtype=np.float32)

    def _potentials(self, hist: np.ndarray, action: np.ndarray) -> np.ndarray:
        actions = np.repeat(
            action[None, None, :], self.runtime.config.horizon, axis=1
        )
        return self.phi_scale * self.runtime.congestion_potential_per_tl(
            hist[None], actions
        )[0]

    def reset(self, **kwargs):
        ret = self.env.reset(**kwargs)
        obs = ret[0] if isinstance(ret, tuple) else ret
        self._init_state(obs)
        return ret

    def step(self, action_dict):
        action_dict = dict(action_dict)
        hist = self._history_matrix()
        base_vec = self._action_vector(action_dict)

        # Make planner decisions on the same 2 s frame grid as the training
        # data; otherwise the policy is overridden every 1 s.
        act_update = ((self._step_count + 1) % self.frame_skip == 0)
        if self.lookahead and act_update:
            vec = self.controller.select_signal_actions(
                hist, base_vec, n_tl=len(self._aids)
            )
            for i, aid in enumerate(self._aids):
                chosen = int(round(float(vec[i])))
                if chosen == 1 and not self._switch_allowed(aid, i):
                    chosen = 0
                if chosen == 1:
                    self._last_switch[aid] = self._step_count
                action_dict[aid] = chosen

        ref = self._reference_action()
        phi_before = self._phi_prev

        ret = self.env.step(action_dict)
        unpacked, n_out = _unpack_step(ret)
        obs, rewards, terminateds, truncateds, infos = unpacked

        self._step_count += 1
        update_frame = (self._step_count % self.frame_skip == 0)
        if update_frame:
            feat = self._features()
            cpa = self._c_per_agent
            for i, aid in enumerate(self._aids):
                self._hist[aid].append(feat[i * cpa:(i + 1) * cpa].copy())

        if self.pbrs and update_frame:
            hist_next = self._history_matrix()
            phi_after = self._potentials(hist_next, ref)
            self._phi_prev = phi_after
            if os.getenv("PFCC_DEBUG") == "1" and self._step_count < 8:
                with open("/tmp/pfcc_debug.txt", "a") as f:
                    f.write(f"step={self._step_count} before={phi_before} "
                            f"after={phi_after}\n")
            if os.getenv("PFCC_DEBUG") == "1" and self._step_count < 8:
                print(f"[PFCC][debug] step={self._step_count} "
                      f"phi_before={phi_before} phi_after={phi_after}")
            for i, aid in enumerate(self._aids):
                if isinstance(rewards, dict) and aid in rewards:
                    rewards[aid] = float(rewards[aid]) + (
                        self.gamma * float(phi_after[i]) - float(phi_before[i])
                    )

        if n_out == 5:
            return obs, rewards, terminateds, truncateds, infos
        return obs, rewards, terminateds, infos
