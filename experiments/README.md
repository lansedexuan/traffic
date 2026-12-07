# experiments/ — 实验台账

`registry.yaml` 是唯一实验台账；每个 run 一条记录，由 `scripts/run_experiment.py` 自动追加。

## 字段

| 字段 | 说明 |
|---|---|
| `run_id` | `{exp_id}__{scenario}__{method}__h{H}__s{seed}__{YYYYMMDD-HHMM}` |
| `exp_id` | 对应 `docs/04_EXPERIMENTS.md` 的矩阵 ID |
| `status` | `planned` / `running` / `finished` / `finished_no_ray` / `failed` / `aborted` |
| `hypothesis` | 一句话假设 |
| `git_sha` / `git_branch` / `dirty` | 代码快照 |
| `config` / `config_hash` | 配置路径与 sha256 |
| `metrics` | 从 Ray progress.csv 提取的最终指标 |
| `eval_protocol` | 独立评估协议；跑完 eval 后更新 |
| `conclusion` | 支持/不支持；一句话 |
| `tags` | 方法/场景/阶段 |

## 规则

- 只追加，不删失败 run；失败也是证据。
- 指标缺失写 `null`，不要猜。
- 完成一组实验后打 tag `exp/<id>-v1`。
- 论文中的每个数字必须能通过 `run_id` 找回 `artifacts/runs/<run_id>/`。
