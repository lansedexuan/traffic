# 实验设计与协议（Experiments）

> 更新：2026-12-07
> 原则：**先可信，再对比；先 1×1，再 1×6；每个结论 ≥3 seeds。**

---

## 1. 实验原则

1. **协议统一**：所有条件同一 PPO 超参、同一 env steps、同一评估 episodes/seeds；只改被研究的变量。
2. **独立评估**：加载 checkpoint，`explore=False`，固定 eval seeds，10–20 episodes；不使用训练 rollout。
3. **多种子**：主实验 3 seeds（42/43/44）；论文报 mean±std，不报 best。
4. **三控实验**：zero-pred（架构控制）、shuffled/noise-pred（信息控制）、oracle-future（上界诊断）必须做。
5. **负结果保留**：失败 run 也登记；负结果写进讨论，不删。
6. **算力诚实**：报告训练时间、推理延迟、lookahead 额外开销。

---

## 2. 实验矩阵

### 2.1 控制侧（主实验）

| ID | 条件 | 场景 | seeds | 优先级 | 目的 |
|---|---|---|---|---|---|
| E0 | CoTV baseline（27 维） | 1×1, 1×6 | 3 | **必须** | 基线 |
| E1 | CoTV + two-branch + zero pred | 1×1 | 3 | **必须** | 架构控制 |
| E2 | CoTV + frozen iTransformer concat | 1×1, 1×6 | 3 | **必须** | 旧方案 |
| E3 | CoTV + frozen GA-ACP concat | 1×1, 1×6 | 3 | **必须** | 新预测器 |
| E4 | CoTV + GA-ACP lookahead | 1×1, 1×6 | 3 | **必须** | 前瞻决策 |
| E5 | E4 + PBRS | 1×1 | 3 | 必须 | shaping |
| E6 | CoTV + oracle future | 1×1 | 3 | **必须** | 上界诊断 |
| E7 | CoTV + shuffled/noise pred | 1×1 | 3 | **必须** | 信息控制 |
| E8 | E4 with H=1/3/6 | 1×1 | 1–3 | 加分 | horizon 敏感性 |
| E9 | E4 + uncertainty/CVaR | 1×1 | 3 | 加分 | 风险 |
| E10 | E4 at CAV penetration 0.5 | 1×1 | 3 | 加分 | 混合交通 |
| E11 | E4 on Dublin/1km | Dublin | 1 | 可选 | 泛化 |
| E12 | E2 + PBRS only | 1×1 | 3 | 加分 | 隔离 shaping |

**主表**：E0/E2/E3/E4（1×6，3 seeds）。**机制表**：E1/E6/E7。**加分**：E5/E8/E9/E10/E12。

### 2.2 预测侧（P 系列）

| ID | 内容 | 对比 | 优先级 |
|---|---|---|---|
| P1 | 修数据 + iTransformer baseline | persistence / historical mean / LSTM | **必须** |
| P2 | + 图混合 | P1、STAEformer（可选） | **必须** |
| P3 | + 动作条件 | P2 | **必须** |
| P4 | + 分位数 | 点预测 / Gaussian NLL | 加分 |
| P5 | 反事实排序/单调性 | 动作扰动 | **必须**（小规模） |
| P6 | 跨需求/渗透率 | 分布外 | 加分 |

**P1 是门槛**：如果 iTransformer 连 persistence 都打不过，先修特征/数据，不要进 RL。

### 2.3 Baseline 策略（按现实条件）

| Baseline | 状态 | 建议 |
|---|---|---|
| CoTV（上游/当前 Torch 复现） | 可跑 | **主 baseline**，固定同一训练栈 |
| FixedTime | SUMO 原生 | **必须**，用 `sumo`/`sumo-gui` 固定配时或 actuated |
| MaxPressure | 易实现 | 推荐，10 行逻辑，强基线 |
| PressLight / CoLight / MPLight | Ray 2.9 import 失败 | 非必需；若时间允许再迁移 |
| GLOSA / FlowCAV | 旧 API 失败 | 非必需 |
| UniTSA / X-Light / Unicorn | 第三方代码 | 不要求；讨论中引用 |

> 硕士论文有 CoTV + FixedTime + MaxPressure + 预测变体，已足够支撑“控制性能”对比；不要把时间耗在旧 API 迁移上。

### 2.4 Baseline 运行命令（P0 已可用）

```bash
# CoTV baseline（训练 + 自动登记）
python scripts/run_experiment.py --config configs/experiments/E00_cotv_1x1.yaml --seed 42
python scripts/run_experiment.py --config configs/experiments/E00_cotv_1x6.yaml --seed 42

# FixedTime baseline（无需 checkpoint；cycle 建议扫 30/60/90s）
USE_ITS=0 python scripts/evaluate.py \
  --policy fixedtime --cycle-seconds 60 \
  --scenario CoTV_grid --episodes 20 --seed-start 1001 \
  --output-dir results/fixedtime_1x1_cycle60

# 独立评估 CoTV checkpoint（从 Ray trial 目录取 checkpoint_*）
USE_ITS=0 python scripts/evaluate.py \
  --checkpoint ~/ray_results/CoTV_1x1grid/<trial>/checkpoint_000149 \
  --scenario CoTV_grid --episodes 20 --seed-start 1001 \
  --output-dir results/<run_id>/eval
```

> FixedTime 的 cycle 需在验证 seeds 上选一次，再在评估 seeds 上报告；不要用评估 seeds 调参。

---

## 3. 评估协议

### 3.1 控制性能（每 episode，逐车）

| 指标 | 定义 | 备注 |
|---|---|---|
| 平均行程时间 ATT | `mean(tripinfo.duration)` | 秒/车 |
| 平均延误 | `mean(tripinfo.timeLoss)` | 秒/车 |
| 油耗 | `emission.fuel` 归一化 L/100km | 按里程 |
| CO₂ | g/km | 按里程 |
| TTC<3s 冲突率 | 冲突数 / 总车公里 | **必须按 exposure 归一化** |
| 吞吐量 | 完成车辆数 / 小时 | |
| 完成率 | 完成 / 发车 | 防止“堵死但指标好看” |
| 平均排队 | `queue.xml` 或 lane queue | |
| 平均速度 | m/s | |

### 3.2 学习效率

- 学习曲线：`episode_reward_mean` vs env steps；报告 3 seeds 均值与 95% CI。
- 样本效率：达到 baseline 最终性能 90% 所需 env steps（AUC 也可）。
- 稳定性：最后 20% 迭代的方差；是否崩溃。

### 3.3 预测性能（每 sample / horizon / variable）

- MAE、RMSE、sMAPE（不用 MAPE，队列接近 0 会爆炸）。
- **Skill score** = `1 - MAE_model / MAE_persistence`；persistence = 用当前帧复制 H 步。
- 分位数：pinball loss、CRPS、覆盖率（PICP）、区间宽度。
- 反事实：动作排序准确率、单调性违反率（例如“给某方向绿灯，其队列预测应下降”）。
- 分层：低/中/高拥堵；空载帧单独统计。
- 推理延迟：batch=1 / batch=64 的 ms。

### 3.4 统计

- 跨 seeds：mean±std；95% bootstrap CI。
- 两组对比：Welch t-test（不等方差）；同一 eval seed 用 paired test。
- 多条件：Holm/Bonferroni 校正。
- 效应量：Cohen's d；不要只报 p 值。
- 报告 n、缺失 run、失败原因。

---

## 4. 实验登记（registry）

`experiments/registry.yaml` 是唯一台账；每次 run 追加一条。

```yaml
- run_id: E03__CoTV_1x6grid__ga_acp_obs__h3__s42__20261215-1030
  exp_id: E03
  status: finished          # planned | running | finished | failed | aborted
  hypothesis: "GA-ACP concat 优于 CoTV 与无条件 iTransformer"
  scenario: CoTV_1x6grid
  method: ga_acp_obs
  seed: 42
  git_sha: <sha>
  git_branch: exp/E03
  dirty: false
  config: configs/experiments/E03.yaml
  config_hash: <sha256>
  started: 2026-12-15T10:30:00+08:00
  finished: 2026-12-15T12:12:00+08:00
  duration_min: 102
  artifacts: artifacts/runs/<run_id>/
  metrics:
    delay_mean: null
    att_mean: null
    ttc_per_km: null
    completion_rate: null
  eval_protocol: deterministic-20ep
  conclusion: ""
  tags: [major1, frozen, 1x6]
```

`results/<run_id>/summary.json` 存机器可读结果；`results/leaderboard.csv` 由 `scripts/analyze.py` 生成。

---

## 5. Runbook

### 5.1 跑之前

- [ ] `git status` 干净（或确认 dirty 并保存 diff）。
- [ ] config 已提交/快照；`seeds`、`num_steps`、`env_vars` 正确。
- [ ] predictor ckpt 存在且 `strict` 加载测试通过。
- [ ] 磁盘 ≥ 20GB；`~/ray_results` 旧结果已清理/归档。
- [ ] 评估 seeds 固定，未复用训练 seeds。

### 5.2 跑之中

- [ ] 记录开始时间、GPU/CPU、worker 数。
- [ ] 监控 `train.log` 与 TensorBoard；异常早停。
- [ ] 不中途改代码；要改就新 run。

### 5.3 跑之后

- [ ] 定位 Ray 结果目录，复制 `progress.csv`/`result.json` 到 run dir。
- [ ] 跑独立评估（20 episodes），写 `summary.json`。
- [ ] 更新 registry；写结论（支持/不支持假设）。
- [ ] 保留 baseline 输出；清理只针对临时文件。
- [ ] 备份 ckpt + summary 到 `artifacts/backup/` 或外部盘。

---

## 6. 算力与时间预算（单卡 5070 Ti + 15 SUMO workers）

| 任务 | 估计 | 备注 |
|---|---|---|
| 1×1 PPO 150 iter | 25–40 min | 15 workers |
| 1×6 PPO 150 iter | 90–110 min | 15 workers |
| predictor 训练 40 epochs | 5–15 min | GPU，1×6 数据 |
| 独立评估 20 episodes | 10–20 min | 依场景 |
| W3 1×1（4 条件×3 seeds） | ~7 h | 过夜 |
| W4 1×1（4 条件×3 seeds） | ~7 h | 过夜 |
| W5 1×6（4 条件×3 seeds） | ~20 h | 2–3 晚 |
| W6 消融/鲁棒性 | ~15 h | 1×1 为主 |

**总预算约 50–60 小时机器时间**，分散在 3–4 周；不要并行跑 1×1 和 1×6（SUMO CPU 会互相拖慢）。

---

## 7. 结果分析模板（每完成一组）

1. **假设**：这组实验验证 H?。
2. **主表**：条件 × 指标，mean±std，显著性标记。
3. **学习曲线**：3 seeds 均值 + CI。
4. **机制**：zero/shuffled/oracle 对比，说明收益来源。
5. **失败案例**：哪些 seed/场景崩了，为什么。
6. **结论**：支持/不支持/部分支持；下一步。
7. **写入**：`results/<run_id>/summary.json`、`04_EXPERIMENTS.md` 的“结果索引”、论文第 5 章。

---

## 8. 如果结果是负的（必须提前想好）

- **预测好、控制不提升**：论文重心转为“预测–控制关系分析 + 可信评估”；用 oracle/zero/shuffled 解释“为什么预测没转化为收益”（分布错位、误差累积、策略已隐含预测）。
- **控制略好但不显著**：增加 seeds/场景；报告效应量与 CI；把 lookahead 降级为“分析性贡献”，PBRS/风险作为主贡献。
- **完全失败**：保底故事 = “CoTV 的可复现评估 + 预测增强的系统性实证 + 负结果归因”；仍可满足硕士论文工作量，但创新性弱，需在讨论章诚实说明。
