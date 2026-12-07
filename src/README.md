# src/cotvts/ — 新研究代码（目标位置）

> 现状：P0 尚未迁移，代码仍在 `flow/` 与 `evaluation/`。
> 规则：`flow/` 冻结；新逻辑一律进本目录；迁移表见 `docs/03_ARCHITECTURE.md`。

## 目标模块

```
src/cotvts/
├── envs/          CoTV adapter、wrappers（forecast_obs/shaping/lookahead/logging）
├── predictors/    iTransformer、graph、action_conditioned、quantile、dataset、collect/train/evaluate
├── policies/      two_branch、risk_constrained
├── control/       lookahead、pbrs、cvar
├── evaluation/    rollout、metrics、statistics、report
├── experiments/   config、runner、registry、ray_adapter
└── utils/         logging、seeding、paths、io
```

## 迁移顺序（P1）

1. `dataset.py` + `test_dataset_window.py`（先修标签）。
2. `itransformer.py` + `test_ckpt_roundtrip.py`。
3. `evaluation/metrics.py` + `test_metrics.py`。
4. `policies/two_branch.py`。
5. wrappers + `envs/registry.py`。

每搬一个模块：保留旧入口 shim → 跑 smoke test → 更新 `docs/03_ARCHITECTURE.md` 迁移表。
