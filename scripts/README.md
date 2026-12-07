# scripts/ — 薄 CLI

| 脚本 | 状态 | 作用 |
|---|---|---|
| `run_experiment.py` | **已实现（P0）** | 读 YAML → 快照 → 调 `train_ppo1.py` → 收 Ray 结果 → 写 summary/registry |
| `evaluate.py` | **已实现（P0）** | 独立评估：`explore=False`、固定 seeds、逐 episode env、tripinfo/SSM → mean±std |
| `collect_dataset.py` | 待迁移 | 采集预测数据（从 `evaluation/its_offline_predictor.py` 迁移） |
| `train_predictor.py` | 待迁移 | 训练 GA-ACP/iTransformer |
| `analyze.py` | **已实现（P0）** | 扫描 `results/**/eval_summary.json` → `results/leaderboard.csv` |
| `register_run.py` | 可选 | 手工补登记（runner 已自动登记） |

## run_experiment.py

```bash
# 预演，不写文件、不训练
python scripts/run_experiment.py --config configs/experiments/E00_cotv_1x1.yaml --seed 42 --dry-run

# 正式运行（1×6 约 100 分钟）
python scripts/run_experiment.py --config configs/experiments/E00_cotv_1x6.yaml --seed 42
```

## evaluate.py

```bash
# baseline checkpoint（USE_ITS=0）
USE_ITS=0 python scripts/evaluate.py \
  --checkpoint ~/ray_results/CoTV_1x1grid/<trial>/checkpoint_000100 \
  --scenario CoTV_grid --episodes 20 --seed-start 1001

# ITS checkpoint（必须与训练时的 H/C 一致）
USE_ITS=1 ITS_H_USED=1 ITS_C_PER_AGENT=16 \
ITS_CKPT=checkpoints/its_offline/CoTV_1x1grid.pt \
python scripts/evaluate.py --checkpoint ... --scenario CoTV_grid --episodes 20
```

输出：`eval_output/<scenario>_<ts>/eval_summary.json`（逐 episode + aggregate mean/std）。

产物：

```
artifacts/runs/<run_id>/{config.yaml,command.txt,git.json,pip_freeze.txt,seed.json,host.json,train.log,ray/,summary.json}
results/<run_id>/summary.json
experiments/registry.yaml  (追加一条)
```
