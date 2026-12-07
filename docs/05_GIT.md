# Git 与实验管理（Git / Experiment Tracking）

> 更新：2026-12-07
> 核心原则：**代码进 git，实验靠 config+seed+git SHA 标识，不靠“每个实验一个分支”。**

---

## 1. 分支模型（单人也能执行）

```
main                 稳定、可跑、论文可用；每次合并前跑 smoke test
 ├── feat/<slug>     功能开发（如 graph-attention、lookahead）
 ├── exp/<id>        仅当实验需要改代码时；验证后合并回 main
 ├── paper/<venue>   写作、图表、LaTeX
 └── hotfix/<slug>   紧急修复
```

- **实验本身不建分支**：同一份代码 + 不同 config/seed = 不同 run；否则合并地狱。
- `exp/<id>` 只用于“这个实验需要临时改代码”的情况；合并后 tag 保留。
- 需要并行改代码时：`git worktree add ../cotvts-graph feat/graph-attention`（共享 conda env，独立工作树）。
- `main` 不直接提交大改；小改可直接提交，大改走 `feat/`。

---

## 2. 提交规范

**语言规范：提交描述一律用中文；专有名词保留英文**（P0/P1、CoTV、baseline、FixedTime、checkpoint、SUMO、Ray、GA-ACP、PFCC 等）。

```
<type>(<scope>): <中文 subject>

<body: 为什么、假设、run_id、配置；中文>
```

| type | 用途 |
|---|---|
| `feat` | 新功能（predictor、wrapper、lookahead） |
| `fix` | 修 bug（P0 修复用这个） |
| `exp` | 实验配置/登记（通常只改 configs/experiments + registry） |
| `test` | 测试 |
| `docs` | 文档/状态/决策 |
| `refactor` | 不改行为 |
| `chore` | 工具/依赖 |

示例：

```
fix(predictor): load net_state/revin_state with strict=True

P0-2: wrapper previously used state.get("model") and strict=False,
so all weights were silently skipped. Add roundtrip test.

Refs: docs/09_DECISIONS.md ADR-0007
```

```
exp(E03): frozen GA-ACP concat on 1x6, seed 42

run_id=E03__CoTV_1x6grid__ga_acp_obs__h3__s42__20261215-1030
config_hash=...
```

**禁止**：提交 `output/`、`checkpoints/`、`artifacts/`、`data/`、`*.pt`、`*.npz`、密钥。
（用户偏好：commit 不加 Claude 署名。见 memory `no-claude-coauthor`。）

---

## 3. Tag 规范

| Tag | 时机 | 例子 |
|---|---|---|
| `v0.x.y` | 代码里程碑 | `v0.1.0-p0-fixed` |
| `exp/<id>-v<n>` | 一组实验完成 | `exp/E03-v1` |
| `paper/<venue>-<date>` | 投稿/送审快照 | `paper/thesis-20270210` |
| `baseline/<name>` | baseline 固化 | `baseline/cotv-torch-1x6` |

```bash
git tag -a exp/E03-v1 -m "E03 complete: 3 seeds, 1x6"
git push origin exp/E03-v1
```

---

## 4. Run 标识与目录

**run_id**：

```
{exp_id}__{scenario}__{method}__h{H}__s{seed}__{YYYYMMDD-HHMM}
E03__CoTV_1x6grid__ga_acp_obs__h3__s42__20261215-1030
```

**run 目录**（gitignore）：

```
artifacts/runs/<run_id>/
  config.yaml          # 配置快照（原样复制）
  command.txt          # 完整命令
  git.json             # sha/branch/dirty/diff（dirty 时保存 diff）
  pip_freeze.txt       # 环境快照
  seed.json            # python/numpy/torch/cuda/sumo seeds
  host.json            # hostname/GPU/CPU/RAM
  train.log            # stdout+stderr
  ray/                 # progress.csv / result.json / params.json
  eval/                # 独立评估原始输出
  summary.json         # 结构化指标 + 结论
```

**可提交的小结果**：

```
results/<run_id>/summary.json
results/leaderboard.csv
experiments/registry.yaml
```

---

## 5. 实验运行协议（每个 run 照做）

1. `git status`：干净；若不干净，runner 记录 `dirty=true` + diff（该 run 标记为“不可复现风险”）。
2. 提交/快照 config：`configs/experiments/<id>.yaml`。
3. 运行：
   ```bash
   python scripts/run_experiment.py \
     --config configs/experiments/E03.yaml --seed 42
   ```
4. runner 自动写 run 目录 + 快照 + 调训练 + 收 Ray 结果 + 写 summary + 追加 registry。
5. 跑独立评估：
   ```bash
   python scripts/evaluate.py --run-id <run_id> --episodes 20
   ```
6. 更新 registry 的 metrics/conclusion；`git add configs experiments results docs`，提交。
7. 完成一组后打 tag：`exp/E03-v1`。

---

## 6. 数据与 checkpoint 版本

大文件不进 git；用 **manifest + 可选 DVC**。

### 6.1 Manifest（最低要求）

```
manifests/
  datasets/<name>.json
  checkpoints/<name>.json
```

```json
{
  "name": "CoTV_1x6grid_ds_v2",
  "path": "data/processed/CoTV_1x6grid_ds_v2.npz",
  "sha256": "...",
  "shape": {"X": [21450, 24, 96], "Y": [21450, 6, 96]},
  "source": {"scenario": "CoTV_1x6grid", "episodes": 30, "L": 24, "H": 6, "skip": 2},
  "collector_git_sha": "...",
  "created": "2026-12-10",
  "seed": 42
}
```

### 6.2 DVC（可选，推荐在数据 >5GB 时）

```bash
dvc init
dvc add data/processed/CoTV_1x6grid_ds_v2.npz
dvc remote add -d backup /media/<external>/cotvts-dvc
dvc push
```

> 单机 + 131GB 磁盘：manifest + 外部盘 rsync 已够；DVC 是加分项，不是必做。

### 6.3 保留策略

| 产物 | 保留 |
|---|---|
| `results/<run_id>/summary.json` | 永久 |
| `experiments/registry.yaml` | 永久 |
| `artifacts/runs/*/train.log` | 90 天 |
| `~/ray_results` | 每个实验保留最后 2 个 trial；其余归档/删除 |
| `output/` | baseline 永久；其余 30 天 |
| checkpoints | 每个实验保留 best + last；旧版本归档 |

磁盘低于 30GB 时：先清 `~/ray_results` 旧 trial，再压缩 `output/`，最后归档 `artifacts/runs`。

---

## 7. 可复现性清单（每个论文表格数字都要能回答）

- [ ] git SHA + branch；dirty=false（或 diff 已保存）。
- [ ] config 文件 + config hash。
- [ ] Python/依赖版本（pip freeze）。
- [ ] seeds：Python/NumPy/Torch/CUDA/SUMO/评估 seeds。
- [ ] SUMO 版本、路网/需求文件 hash。
- [ ] 训练命令、worker 数、GPU。
- [ ] checkpoint 路径 + sha256。
- [ ] 评估协议（episodes/seeds/deterministic）。
- [ ] 原始结果位置（ray trial / eval output）。
- [ ] 一键重跑：`git checkout <sha> && python scripts/run_experiment.py ...`。

---

## 8. 常用命令

```bash
# 新功能
git switch -c feat/graph-attention
git add ... && git commit -m "feat(predictor): add graph attention"
git switch main && git merge --no-ff feat/graph-attention

# 并行工作树
git worktree add ../cotvts-graph feat/graph-attention

# 实验
python scripts/run_experiment.py --config configs/experiments/E03.yaml --seed 42
git add configs/experiments/E03.yaml experiments/registry.yaml results/
git commit -m "exp(E03): ..."

# 里程碑
git tag -a exp/E03-v1 -m "E03 complete"
git push origin main --tags

# 回溯
git log --oneline --decorate
git show exp/E03-v1:configs/experiments/E03.yaml
```

---

## 9. 远程与备份

- 私有远程：GitHub/GitLab 私有仓库；每天 push。
- 外部盘/NAS：每周 `rsync -av artifacts/checkpoints/ /media/<ext>/cotvts/`。
- 文档：`docs/` 随 git；每月打一个 `docs-YYYYMM` tag。
- 不要用 `git lfs` 存 1GB 输出；LFS 配额容易爆。

---

## 10. 与 `项目分析结论.md` 的关系

该文件是 2026-12-04 的静态审计报告，保留为历史证据；P0 修复完成后，在 `08_PROGRESS.md` 记录“P0-1..P0-8 已修复/验证”，不要直接改原报告（保留可追溯性）。
