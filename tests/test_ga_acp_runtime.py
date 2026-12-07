"""Runtime adapter smoke test on a tiny synthetic checkpoint."""
import numpy as np

from cotvts.control.ga_acp_runtime import GAACPRuntime
from cotvts.control.pfcc import PFCCController
from cotvts.predictors.train import train_ga_acp


def test_runtime_predict_and_potential(tmp_path):
    rng = np.random.default_rng(1)
    N, L, H, C, Cpa = 16, 6, 3, 16, 8
    X = rng.normal(size=(N, L, C)).astype(np.float32)
    Y = np.stack([X[:, -1, :] + 0.1 * rng.normal(size=(N, C))
                  for _ in range(H)], axis=1).astype(np.float32)
    A = rng.normal(size=(N, H, 3)).astype(np.float32)
    data = tmp_path / "d.npz"
    np.savez_compressed(
        data, X=X, Y=Y, A=A, L=L, H=H, C=C, C_per_agent=Cpa,
        frame_interval=2, seed=0,
    )
    ckpt = tmp_path / "m.pt"
    train_ga_acp(
        str(data), str(ckpt), epochs=1, batch_size=8, val_frac=0.25,
        d_model=16, n_heads=4, num_layers=1, dropout=0.0, device="cpu",
    )
    rt = GAACPRuntime(str(ckpt), device="cpu")
    mean, quant = rt.predict(X[:4], A[:4])
    assert mean.shape == (4, H, C)
    assert quant.shape == (4, H, C, 3)
    assert np.isfinite(mean).all()
    assert len(rt.queue_indices()) == 4  # 2 TL agents * 2 edges
    pot = rt.congestion_potential(X[:4], A[:4])
    assert pot.shape == (4,)
    assert np.isfinite(pot).all()
    per_tl = rt.congestion_potential_per_tl(X[:4], A[:4])
    assert per_tl.shape == (4, 2)

    # A single history without batch dim is accepted.
    mean1, _ = rt.predict(X[0], A[0])
    assert mean1.shape == (1, H, C)

    ctrl = PFCCController(rt)
    vec = ctrl.select_signal_actions(X[0], A[0, 0], n_tl=2)
    assert vec.shape == (3,)
    assert set(vec[:2].tolist()) <= {0.0, 1.0}
    assert vec[2] == A[0, 0, 2]
    assert np.isfinite(ctrl.potential(X[0], vec))
