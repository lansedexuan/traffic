"""Runtime adapter for a frozen GA-ACP checkpoint (PFCC building block).

The training code stores ``config/state_dict/norm/action_norm``; this adapter
exposes a small NumPy-in/NumPy-out interface so the SUMO wrapper and offline
analysis do not depend on training internals.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from ..predictors.ga_acp import GAACP, GAACPConfig


class GAACPRuntime:
    def __init__(self, ckpt_path: str, device: Optional[str] = None):
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        payload = torch.load(
            ckpt_path, map_location=self.device, weights_only=False
        )
        self.config = GAACPConfig(**payload["config"])
        self.model = GAACP(self.config).to(self.device)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()
        self.norm = payload["norm"]
        self.action_norm = payload.get("action_norm", {
            "mean": np.zeros(self.config.n_actions, dtype=np.float32),
            "std": np.ones(self.config.n_actions, dtype=np.float32),
        })
        self.meta = payload.get("meta", {})

    @torch.no_grad()
    def predict(self, x: np.ndarray,
                actions: Optional[np.ndarray] = None
                ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(mean [B,H,C], quantiles [B,H,C,Q])`` in original scale."""
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 2:
            x = x[None]
        b = x.shape[0]
        if actions is None:
            actions = np.zeros(
                (b, self.config.horizon, self.config.n_actions),
                dtype=np.float32,
            )
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 2:
            actions = actions[None]
        if actions.shape[0] == 1 and b > 1:
            actions = np.repeat(actions, b, axis=0)
        if actions.shape != (b, self.config.horizon, self.config.n_actions):
            raise ValueError(
                f"actions shape {actions.shape} != "
                f"{(b, self.config.horizon, self.config.n_actions)}"
            )

        xn = (x - self.norm["mean"]) / self.norm["std"]
        an = (actions - self.action_norm["mean"]) / self.action_norm["std"]
        out = self.model(
            torch.from_numpy(xn).to(self.device),
            torch.from_numpy(an).to(self.device),
        )
        mean = out.mean.cpu().numpy()
        quant = out.quantiles.cpu().numpy()
        mu = np.asarray(self.norm["mean"], dtype=np.float32)
        sd = np.asarray(self.norm["std"], dtype=np.float32)
        mean = mean * sd[None, None, :] + mu[None, None, :]
        quant = (quant * sd[None, None, :, None]
                 + mu[None, None, :, None])
        return mean, quant

    def queue_indices(self) -> list[int]:
        """Channel indices of the queue feature for the collector layout."""
        c_pa = self.config.c_per_tl
        n_tl = self.config.n_tl
        n_edges = max(1, c_pa // 4)
        return [
            a * c_pa + e * 4 + 2
            for a in range(n_tl) for e in range(n_edges)
        ]

    def _queue_series(self, mean: np.ndarray) -> np.ndarray:
        """Mean predicted queue as ``[B,H,n_tl]``."""
        q = mean[:, :, self.queue_indices()]  # [B,H,n_tl*n_edges]
        n_tl = self.config.n_tl
        n_edges = max(1, self.config.c_per_tl // 4)
        return q.reshape(q.shape[0], q.shape[1], n_tl, n_edges).mean(axis=-1)

    def congestion_potential_per_tl(
        self,
        x: np.ndarray,
        actions: Optional[np.ndarray] = None,
        horizon_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """PBRS potential per TL: ``-weighted mean predicted queue``, [B,n_tl]."""
        mean, _ = self.predict(x, actions)
        q = self._queue_series(mean)  # [B,H,n_tl]
        if horizon_weights is None:
            score = q.mean(axis=1)
        else:
            w = np.asarray(horizon_weights, dtype=np.float32)
            if w.shape != (self.config.horizon,):
                raise ValueError(
                    f"horizon_weights shape {w.shape} != "
                    f"({self.config.horizon},)"
                )
            w = w / max(float(w.sum()), 1e-12)
            score = (q * w[None, :, None]).sum(axis=1)
        return -score.astype(np.float32)

    def congestion_potential(
        self,
        x: np.ndarray,
        actions: Optional[np.ndarray] = None,
        horizon_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Global PBRS potential (mean over TLs), shape ``[B]``."""
        per_tl = self.congestion_potential_per_tl(x, actions, horizon_weights)
        return per_tl.mean(axis=1).astype(np.float32)
