"""Feature extractors for the TSC-DelayLight full baseline.

Ported from ``external/q2_2026/TSC-DelayLight/models/{scnn,inference_scnn}.py``
with gym -> gymnasium and a numpy observation stack.  The observation layout is

    (N frames, 8 movements, 8 features)
    [flow, mean_occupancy, max_occupancy, is_s, num_lane, min_green,
     is_now_phase, is_next_phase]

``Inference_SCNN`` implements the Stage-2 action-refinement rule: it replaces
the current-frame flow/occupancy channels with phase-weighted estimates and
computes the next phase mask from current occupancy.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.Space, features_dim: int = 32):
        super().__init__(observation_space, features_dim)
        net_shape = observation_space.shape  # (N, 8, K)
        self.view_conv = nn.Sequential(
            nn.Conv2d(net_shape[0], 128, kernel_size=(1, net_shape[-1]), padding=0),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=(8, 1), padding=0),
            nn.ReLU(),
        )
        view_out_size = self._get_conv_out(net_shape)
        self.fc = nn.Sequential(
            nn.Linear(view_out_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, features_dim),
        )

    def _get_conv_out(self, shape):
        o = self.view_conv(torch.zeros(1, *shape))
        return int(np.prod(o.size()))

    def forward(self, observations):
        batch_size = observations.size()[0]
        conv_out = self.view_conv(observations).view(batch_size, -1)
        return self.fc(conv_out)


class Inference_SCNN(BaseFeaturesExtractor):
    """SCNN with the original TSC-DelayLight action-refinement channel."""

    def __init__(self, observation_space: gym.Space, features_dim: int = 32, action_space: int = 4):
        super().__init__(observation_space, features_dim)
        net_shape = observation_space.shape
        self.action_space = int(action_space)
        self.view_conv = nn.Sequential(
            nn.Conv2d(net_shape[0] + 1, 128, kernel_size=(1, net_shape[-1]), padding=0),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=(8, 1), padding=0),
            nn.ReLU(),
        )
        view_out_size = self._get_conv_out([net_shape[0] + 1, net_shape[1], net_shape[2]])
        self.fc = nn.Sequential(
            nn.Linear(view_out_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, features_dim),
        )

    def infe(self, observations):
        net_shape = observations.shape
        features = torch.randn(
            net_shape[0], net_shape[1] + 1, net_shape[2], net_shape[3]
        ).to(device)
        obs_inf = observations[:, -1, :, :].clone()
        obs_inf[:, :, 3:7] = observations[:, -1, :, 3:7].clone()
        obs_inf[:, :, 0] = self.SV1_judge(observations)
        obs_inf[:, :, 1] = self._get_weight_sum(observations[:, :, :, 1].clone())
        obs_inf[:, :, 2] = self._get_weight_sum(observations[:, :, :, 2].clone())
        obs_inf[:, :, 7] = self.phase_judge(observations[:, -1, :, :].clone())
        features[:, 0:net_shape[1], :, :] = observations[:, :, :, :].clone()
        features[:, -1, :, :] = obs_inf
        return features

    def SV1_judge(self, obs):
        SV1_temp = self._get_weight_sum(obs[:, :, :, 0].clone())
        phase_list = obs[:, -1, :, 6].clone()
        return phase_list * SV1_temp

    def phase_judge(self, obs):
        # obs: (B, 8 movements, 8 features); vectorized over batch/phases.
        occupancy = obs[:, :, 1]
        phase_masks = self.get_phase(self.action_space)
        scores = occupancy @ phase_masks.T
        best = torch.argmax(scores, dim=1)
        return phase_masks[best]

    def get_phase(self, action_space):
        phases_6 = [
            [1, 1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0, 1, 1],
            [0, 0, 0, 0, 1, 1, 0, 0],
            [0, 0, 0, 1, 0, 1, 0, 0],
            [0, 0, 1, 1, 0, 0, 0, 0],
        ]
        phases_4 = [
            [0, 1, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 1, 0, 1, 0, 0],
            [0, 0, 1, 0, 1, 0, 0, 0],
        ]
        phases_3 = [
            [0, 1, 0, 1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
        ]
        if action_space == 6:
            phase_list = phases_6
        elif action_space == 4:
            phase_list = phases_4
        elif action_space == 3:
            phase_list = phases_3
        else:
            raise ValueError(f"unsupported action_space {action_space}")
        return torch.Tensor(phase_list).to(device)

    def action_judge(self, obs, phase_list):
        occupancy = obs[:, 1].reshape(-1)
        scores = (occupancy.unsqueeze(0) * phase_list).sum(dim=1)
        return phase_list[torch.argmax(scores)]

    def _get_weight_sum(self, data):
        shape = data.shape
        W = torch.arange(start=1, end=shape[1] + 1, step=1, device=data.device, dtype=data.dtype)
        W = W / ((shape[1] / 2) * (shape[1] + 1))
        return (data * W.view(1, -1, 1)).sum(dim=1)

    def _get_conv_out(self, shape):
        o = self.view_conv(torch.zeros(1, *shape))
        return int(np.prod(o.size()))

    def forward(self, observations):
        batch_size = observations.size()[0]
        obs_inference = self.infe(observations)
        conv_out = self.view_conv(obs_inference).view(batch_size, -1)
        return self.fc(conv_out)
