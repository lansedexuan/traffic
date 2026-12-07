"""End-to-end smoke test for the GA-ACP trainer on synthetic data."""
import numpy as np

from cotvts.predictors.train import evaluate_ga_acp, train_ga_acp


def test_train_eval_synthetic(tmp_path):
    rng = np.random.default_rng(0)
    N, L, H, C, Cpa = 32, 6, 3, 8, 4
    X = rng.normal(size=(N, L, C)).astype(np.float32)
    # future is last history frame + small noise; a learnable signal
    Y = np.stack([X[:, -1, :] + 0.05 * rng.normal(size=(N, C))
                  for _ in range(H)], axis=1).astype(np.float32)
    A = rng.normal(size=(N, H, 3)).astype(np.float32)
    data = tmp_path / "synthetic.npz"
    np.savez_compressed(
        data, X=X, Y=Y, A=A, L=L, H=H, C=C, C_per_agent=Cpa,
        frame_interval=2, seed=0,
    )
    ckpt = tmp_path / "ga_acp.pt"
    train_ga_acp(
        str(data), str(ckpt), epochs=1, batch_size=8, val_frac=0.25,
        d_model=16, n_heads=4, num_layers=1, dropout=0.0, device="cpu",
    )
    assert ckpt.exists()
    m = evaluate_ga_acp(str(data), str(ckpt), batch_size=8, device="cpu")
    assert len(m["per_horizon"]) == H
    # 4 semantic variables, each aggregates C/4 channels (C=8 -> 2 each)
    assert len(m["per_variable"]) == 4
    assert np.isfinite(m["overall_mae"])
