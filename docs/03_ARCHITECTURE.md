# 工程架构（Architecture）

> 更新：2026-12-07
> 原则：**flow/ 冻结，只做最小兼容修补；研究逻辑全部进 src/cotvts/**。配置单一来源，实验可追溯。

---

## 1. 现状（as-is）

```
flow/flow/envs/multiagent/
  traffic_light_grid.py   CoTV / CoTVAll / CoTVNOCoord 环境（1280 行）
  sumo_template.py        Dublin 场景 CoTVCustomEnv
  iTransformer.py         ITransformer + ITSPredictorWrapper（1053 行，含大量逻辑）
  RevIN.py                归一化
  its_two_branch_model.py 两分支策略（90 行）
flow/examples/
  train_ppo1.py           主训练脚本（Ray 2.9 + Torch PPO，418 行）
  exp_configs/rl/multiagent/CoTV_grid.py, CoTV_grid_16.py, CoTV_Dublin.py ...
evaluation/
  its_offline_predictor.py 离线 collect/train/eval（612 行）
  getResults.py            交通 + 在线预测指标（453 行）
  outputFilesProcessing.py 输出清理（会删 baseline，弃用）
checkpoints/its_offline/   npz 数据集 + pt ckpt
output/                    1GB SUMO 输出（gitignore）
scenarios/CoTV/            Dublin / 1km SUMO 路网
```

**问题**：研究逻辑散落在 flow、evaluation、examples；配置靠环境变量；predictor 训练/部署/评估三套代码；没有测试。

---

## 2. 目标结构（to-be）

```
cotvts/
├── CLAUDE.md                     # L0 上下文（自动加载）
├── README.md                     # 项目入口（待补）
├── pyproject.toml                # 包/工具配置（P0）
├── Makefile                      # make test / lint / smoke / eval
├── .mcp.json                     # 项目级论文 MCP
├── .claude/commands/             # /resume /handoff /paper-read ...
│
├── configs/
│   ├── env/                      # grid_1x1.yaml, grid_1x6.yaml, dublin.yaml
│   ├── model/                    # predictor_*.yaml, policy_*.yaml
│   └── experiments/              # E00.yaml ... E12.yaml, _TEMPLATE.yaml
│
├── src/cotvts/
│   ├── envs/
│   │   ├── cotv_adapter.py       # 包装/子类化 flow CoTV，统一 TL/CAV 接口
│   │   ├── dublin_adapter.py     # Dublin 变长进口道 padding/mask
│   │   ├── registry.py           # 环境注册（唯一入口）
│   │   └── wrappers/
│   │       ├── forecast_obs.py   # obs 拼接（two-branch 输入）
│   │       ├── forecast_shaping.py # PBRS
│   │       ├── lookahead.py      # top-k 候选动作评估
│   │       └── logging.py        # 结构化日志
│   ├── predictors/
│   │   ├── base.py               # Forecaster Protocol + ForecastOutput
│   │   ├── itransformer.py       # 对齐官方实现
│   │   ├── graph.py              # GAT/GCN 图混合
│   │   ├── action_conditioned.py # FiLM/cross-attention 动作条件
│   │   ├── quantile.py           # 分位数头 + 损失
│   │   ├── dataset.py            # 窗口切分（唯一实现）
│   │   ├── collect.py            # 数据采集（行为策略/反事实）
│   │   ├── train.py
│   │   └── evaluate.py
│   ├── policies/
│   │   ├── two_branch.py         # 迁移 its_two_branch_model
│   │   └── risk_constrained.py   # 可选：Lagrangian
│   ├── control/
│   │   ├── lookahead.py          # 候选评估/打分
│   │   ├── pbrs.py               # potential + 不变性
│   │   └── cvar.py               # 分位数→CVaR
│   ├── evaluation/
│   │   ├── rollout.py            # explore=False + seeds + episodes
│   │   ├── metrics.py            # 交通/预测/安全指标
│   │   ├── statistics.py         # mean±std, Welch, bootstrap, Holm
│   │   └── report.py             # 表格/图/LaTeX
│   ├── experiments/
│   │   ├── config.py             # pydantic/dataclass 配置
│   │   ├── runner.py             # run_id、快照、启动、收尾
│   │   ├── registry.py           # registry.yaml 读写
│   │   └── ray_adapter.py        # Ray 结果解析
│   └── utils/{logging,seeding,paths,io}.py
│
├── scripts/                      # 薄 CLI，只做参数解析与调用
│   ├── collect_dataset.py
│   ├── train_predictor.py
│   ├── train_rl.py
│   ├── evaluate.py
│   ├── analyze.py
│   └── run_experiment.py         # P0 兼容当前 train_ppo1 的运行器
│
├── tests/
│   ├── test_dataset_window.py    # X/Y 对齐（P0）
│   ├── test_ckpt_roundtrip.py    # strict 加载 + 权重相等（P0）
│   ├── test_obs_shapes.py        # base+pred 维度（P0）
│   ├── test_metrics.py
│   └── test_smoke_1x1.py         # 5 iterations
│
├── data/                         # gitignore（原始/处理后数据）
├── manifests/                    # 提交：数据集/checkpoint 清单（sha256/shape/source）
├── artifacts/                    # gitignore；runs/checkpoints
├── results/                      # 提交 summary/leaderboard
├── experiments/registry.yaml     # 提交（实验台账）
├── docs/                         # 知识库
├── external/                     # 复现的第三方仓库（gitignore）
├── flow/                         # vendored（冻结）
├── evaluation/                   # 旧脚本（保留兼容，逐步迁移）
└── scenarios/                    # SUMO 路网（保留）
```

---

## 3. 模块契约

### 3.1 Forecaster（预测器）

```python
@dataclass
class ForecastOutput:
    mean: Tensor          # [B, H, C]
    quantiles: Tensor     # [B, H, C, Q] (Q=3: 0.1/0.5/0.9)
    aux: dict | None

class Forecaster(Protocol):
    def predict(self, x: Tensor, actions: Tensor | None = None,
                graph: GraphBatch | None = None) -> ForecastOutput: ...
    def save(self, path: str) -> None: ...
    @classmethod
    def load(cls, path: str, strict: bool = True) -> "Forecaster": ...
```

- 输入 `x: [B,L,C]`；动作 `[B,H,A]`；图 `GraphBatch`（edge_index/edge_attr/node_mask）。
- 必须支持 `strict=True` 加载；保存 `{"model": state_dict, "config": ..., "norm": ...}`。
- 训练/评估共用 `dataset.py` 的窗口切分，禁止第二套实现。

### 3.2 Wrapper（环境包装）

```python
class ForecastWrapper(gym.Wrapper):
    mode: Literal["obs", "shaping", "lookahead", "shadow"]
    def observation_space(self): ...   # 动态 base_len + H*C
    def reset(...): ...
    def step(action_dict): ...
```

- `obs`：拼接预测；`shaping`：PBRS；`lookahead`：改变动作选择；`shadow`：只记录不干预。
- 所有模式共享同一个冻结 predictor 实例（P0 决策）；不随 worker 各训各的。
- `base_len` 从 `env.observation_space_tl.shape[0]` 动态取，禁止硬编码 27。

### 3.3 Policy

- `TwoBranchModel`：输入 `[B, base_len + H*C]`，两分支 + fuse；配置 `base_len`、`pred_len`、hidden。
- `RiskConstrainedModel`（可选）：在 logits 上加 cost value head（Lagrangian）。

### 3.4 Runner

```python
run_experiment(config_path, seed, dry_run=False)
# 1. 校验 config 2. 生成 run_id 3. 快照 git/config/env/seed
# 4. 设置环境变量/注册 env 5. 启动训练 6. 定位 Ray 结果
# 7. 写 summary.json 8. 追加 registry.yaml
```

`run_id = {exp_id}__{scenario}__{method}__h{H}__s{seed}__{YYYYMMDD-HHMM}`。

### 3.5 Evaluation

- `rollout.py`：加载 PPO checkpoint，`explore=False`，固定 `eval_seed`，跑 10–20 episodes，逐车输出。
- `metrics.py`：交通指标 + 预测指标 + 安全指标；所有指标有单元测试。
- `statistics.py`：跨 seed 的 mean±std、Welch t-test、bootstrap CI、Holm 校正、Cohen's d。

---

## 4. 数据流

```
SUMO scenario
  → flow CoTV env (TL obs 27 / CAV obs 9)
  → cotv_adapter (统一 ID/变长/mask)
  → ForecastWrapper (obs/shaping/lookahead)
  → RLlib PPO (tl: two_branch; cav: FC)
  → Ray workers (15)
  → artifacts/runs/<run_id>/ (train.log, ray_results, config, git)
  → evaluation/rollout.py (explore=False, seeds)
  → metrics/statistics
  → results/<run_id>/summary.json + leaderboard.csv
  → docs/04_EXPERIMENTS.md / 论文表格

预测链路：
SUMO collect (behavior policy, actions logged)
  → dataset.py (X=t-L+1..t, Y=t+1..t+H)
  → GA-ACP train (graph + action + quantile)
  → checkpoints/ga_acp_<scen>_<ver>.pt
  → evaluate.py (per horizon/variable, skill, CRPS)
  → 冻结后注入 ForecastWrapper
```

---

## 5. 迁移表（当前 → 目标）

| 当前 | 目标 | 阶段 | 状态（2026-12-07） |
|---|---|---|---|
| `flow/.../iTransformer.py` 的 `ITransformer` | `src/cotvts/predictors/itransformer.py` | P1 | 未搬；P0 修复仍在原文件 |
| 同文件 `ITSPredictorWrapper` | `src/cotvts/envs/wrappers/forecast_obs.py` + `forecast_shaping.py` | P1 | 未搬；P0 修复完成 |
| `evaluation/its_offline_predictor.py` | `predictors/{collect,dataset,train,evaluate}.py` + `scripts/` | P1 | **dataset.py 已搬**；collect/train/eval 仍在旧文件 |
| `its_two_branch_model.py` | `src/cotvts/policies/two_branch.py` | P1 | 未搬 |
| `flow/examples/train_ppo1.py` | `src/cotvts/experiments/runner.py` + `scripts/train_rl.py` | P2 | 未搬；P0 修 seed/base_len |
| `evaluation/getResults.py` | `src/cotvts/evaluation/metrics.py` | P1 | **`scripts/evaluate.py` 已实现独立评估**；旧脚本仅参考 |
| `outputFilesProcessing.py` | **弃用**（不再删文件） | P0 | 新流程不再调用 |
| `flow/.../traffic_light_grid.py` CoTV | `src/cotvts/envs/cotv_adapter.py`（子类/包装，不复制） | P2 | 未搬 |
| `CoTV_Dublin.py` 硬编码路径 | `configs/env/dublin.yaml` + adapter | P2 | 未处理 |

**已新增（P0）**：

| 新文件 | 作用 |
|---|---|
| `src/cotvts/predictors/dataset.py` | 唯一窗口切分实现（已测试） |
| `scripts/evaluate.py` | 独立评估（`explore=False`、固定 seeds、逐 episode env） |
| `scripts/run_experiment.py` | run 快照 + registry |
| `src/cotvts/experiments/ray_setup.py` | Ray worker env 注册（保留，当前评估走 `Policy.from_checkpoint` 不需要 worker） |

**迁移原则**：先加测试，再搬代码；旧入口保留 shim，保证 `train_ppo1.py` 仍可跑；每搬一个模块做一次 smoke test。

---

## 6. 配置规范（单一来源）

目标：所有实验参数进 YAML，不再散落环境变量。

```yaml
# configs/experiments/_TEMPLATE.yaml
id: E03
name: frozen_ga_acp_concat_1x6
hypothesis: "动作条件预测拼接到 TL obs，优于 CoTV 且优于无条件 iTransformer"
scenario: CoTV_1x6grid
seeds: [42, 43, 44]
num_steps: 150
env_vars:
  USE_ITS: "1"
  ITS_USE_AUG_OBS: "1"
  ITS_CKPT: "checkpoints/ga_acp_1x6_v1.pt"
  ITS_H_USED: "3"
  ITS_C_PER_AGENT: "16"
  ITS_TRAIN_PRED: "0"
model:
  predictor: ga_acp
  integration: obs        # obs | shaping | lookahead | shadow
  two_branch: true
rl:
  algo: PPO
  lr: 1.0e-4
  gamma: 0.999
  train_batch_size: 10800
  sgd_minibatch_size: 4096
  num_sgd_iter: 10
eval:
  episodes: 20
  seeds: [1001, 1002, 1003]
  deterministic: true
notes: ""
```

P0 兼容：`scripts/run_experiment.py` 把 `env_vars` + `scenario` + `num_steps` 映射到当前 `train_ppo1.py`；P2 后由 `src/cotvts/experiments/runner.py` 原生读取。

---

## 7. 测试策略

| 测试 | 内容 | 何时跑 |
|---|---|---|
| `test_dataset_window` | 构造已知轨迹，断言 `Y[t] == X` 的未来帧；复现 P0-1 | 每次改数据代码 |
| `test_ckpt_roundtrip` | 保存→加载→逐权重相等；`strict=True` | 每次改 predictor |
| `test_obs_shapes` | 1×1/1×6/Dublin 的 TL/CAV obs 维度与 wrapper 一致 | 每次改 wrapper |
| `test_metrics` | 用手算样例验证 delay/TTC/skill | 每次改评估 |
| `test_smoke_1x1` | 1×1 跑 5 iterations 不崩 | 每次提交前 |

命令：`pytest tests/ -q`；CI 可选 GitHub Actions（本地优先）。

---

## 8. 编码规范

- Python 3.9；类型注解；dataclass/pydantic 配置。
- 日志：`logging` + JSONL（每 run 一个）；禁止 print 作为唯一记录。
- 路径：全部走 `utils/paths.py`，禁止硬编码 `/home/dk/...`。
- 随机性：`utils/seeding.py` 统一设置 `random/np/torch/CUDA/PYTHONHASHSEED`；SUMO seed 显式传入。
- 导入：`src/` 通过 `pip install -e .` 或 `PYTHONPATH=src`；不依赖 cwd。
- 依赖：`pyproject.toml` 固定 ray/torch/sumo 版本；`pip freeze` 进 run 快照。

---

## 9. 不做什么（避免过度工程）

- 不引入 Hydra（与 Ray/SUMO cwd 冲突）；用轻量 YAML + dataclass。
- 不重写 Flow；只做 adapter/wrapper。
- 不追求微服务/数据库；YAML + JSON 足够（单人、单机）。
- 不在 P0 做 online predictor 联合训练；先冻结，online 作为消融。
