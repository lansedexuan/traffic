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
        shape = obs.shape
        batch = shape[0]
        SV1 = torch.zeros(shape[0], shape[2]).to(device)
        SV1_temp = self._get_weight_sum(obs[:, :, :, 0].clone())
        phase_list = obs[:, -1, :, 6].clone()
        for i in range(batch):
            SV1[i] = phase_list[i] * SV1_temp[i]
        return SV1

    def phase_judge(self, obs):
        shape = obs.shape
        batch = shape[0]
        phase_inf = torch.zeros(shape[0], shape[2]).to(device)
        for i in range(batch):
            phase_list = self.get_phase(self.action_space)
            phase_inf[i] = self.action_judge(obs[i, :, :], phase_list)
        return phase_inf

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
        occupancy = obs[:, 1]
        # obs[:, 6] is is_now_phase; the original code multiplies occupancy by
        # the phase mask and picks the phase with the largest total occupancy.
        occupancy = occupancy.reshape(-1)
        occupancy_list = torch.zeros(phase_list.shape[0])
        for i in range(phase_list.shape[0]):
            occupancy_list[i] = (occupancy * phase_list[i]).sum()
        action = torch.argmax(occupancy_list)
        return phase_list[action]

    def _get_weight_sum(self, data):
        shape = data.shape
        W = torch.arange(start=1, end=shape[1] + 1, step=1).to(device)
        W_tensor = torch.zeros(shape[0:3]).to(device)
        W = W / ((shape[1] / 2) * (shape[1] + 1))
        for i in range(0, len(W)):
            W_tensor[:, i, :] = W[i]
        data = data * W_tensor
        return torch.sum(data, dim=1)

    def _get_conv_out(self, shape):
        o = self.view_conv(torch.zeros(1, *shape))
        return int(np.prod(o.size()))

    def forward(self, observations):
        batch_size = observations.size()[0]
        obs_inference = self.infe(observations)
        conv_out = self.view_conv(obs_inference).view(batch_size, -1)
        return self.fc(conv_out)
