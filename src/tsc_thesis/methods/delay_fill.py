"""Fill delayed observation frames with a frozen action-conditioned GA-ACP.

The wrapper sits after ``FrameStackDelay(num_stack=K, num_delayed=D)``.  The
delayed stack ends at t-D; the agent's last D actions (which it chose itself)
are known, so the predictor can forecast the D missing frames:

    X = delayed stack (K frames ending at t-D)
    A = one-hot of the last D actions
    -> predicted frames t-D+1 .. t (first D horizons)
    -> observation = [delayed K frames, predicted D frames]  (K+D, 8, 7)

This is the D>0 use case where prediction is necessary, unlike the D=0
auxiliary-frame experiments (T12/T13), which were negative.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from cotvts.predictors.ga_acp import GAACP, config_from_payload


class DelayFill(gym.ObservationWrapper):
    """Append D predicted frames to a delayed K-frame stack."""

    def __init__(self, env: gym.Env, ckpt: str, delay: int, device: str = "cpu") -> None:
        super().__init__(env)
        payload = torch.load(Path(ckpt), map_location=device, weights_only=False)
        cfg = config_from_payload(payload)
        if not cfg.use_action:
            raise ValueError("DelayFill requires an action-conditioned GA-ACP checkpoint")
        self.model = GAACP(cfg).to(device)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()
        self.device = device
        self.delay = int(delay)
        self.horizon = int(cfg.horizon)
        self.n_actions = int(cfg.n_actions)
        if self.delay > self.horizon:
            raise ValueError(f"delay={delay} > predictor horizon={self.horizon}")
        self.x_mean = torch.as_tensor(payload["norm"]["mean"], dtype=torch.float32, device=device)
        self.x_std = torch.as_tensor(payload["norm"]["std"], dtype=torch.float32, device=device)
        an = payload["action_norm"]
        self.a_mean = torch.as_tensor(an["mean"], dtype=torch.float32, device=device)
        self.a_std = torch.as_tensor(an["std"], dtype=torch.float32, device=device)

        base = env.observation_space
        k, n_mov, n_feat = base.shape
        pad_low = np.repeat(base.low[-1:], self.delay, axis=0)
        pad_high = np.repeat(base.high[-1:], self.delay, axis=0)
        self.observation_space = gym.spaces.Box(
            low=np.concatenate([base.low, pad_low], axis=0),
            high=np.concatenate([base.high, pad_high], axis=0),
            dtype=np.float32,
        )
        self.actions = deque(maxlen=self.delay)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.actions.clear()
        for _ in range(self.delay):
            self.actions.append(0)
        return self.observation(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        a = int(np.asarray(action).reshape(-1)[0])
        self.actions.append(a)
        return self.observation(obs), reward, terminated, truncated, info

    def observation(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        k = obs.shape[0]
        x = torch.from_numpy(obs.reshape(1, k, -1)).to(self.device)
        xn = (x - self.x_mean) / self.x_std

        a_seq = torch.zeros(1, self.horizon, self.n_actions, device=self.device)
        acts = list(self.actions)
        for i, a in enumerate(acts):
            a_seq[0, i, a] = 1.0
        if len(acts) < self.horizon:  # pad the remaining horizons
            a_seq[0, len(acts):, acts[-1]] = 1.0
        a_seq = (a_seq - self.a_mean) / self.a_std

        with torch.no_grad():
            out = self.model(xn, a_seq)
            pred = out.mean[0, : self.delay] * self.x_std + self.x_mean  # [D,56]
        pred = pred.reshape(self.delay, *obs.shape[1:]).cpu().numpy()
        return np.concatenate([obs, pred], axis=0)
