# 当前状态（Current State）

> 更新：2026-12-07
> 本文件只保留“现在为真”的信息；历史见 `08_PROGRESS.md`，决策理由见 `09_DECISIONS.md`。

## 1. 一句话状态

方案与文档体系已落地；**尚未开始 P0 代码修复**。当前处于“第 0 周：管线修复 + 基线可信化”的起点。
当前分支 `main`；P0 提交范围 `5e3f383..8c418bd`（提交描述已改为中文），上一基线 `ebf1787`。

## 2. 用户已确认的关键约束

| 项目 | 结论 | 记录时间 |
|---|---|---|
| 成果目标 | **仅硕士毕业论文**（不要求期刊/会议投稿） | 2026-12-07 |
| 可用时间 | **1–2 个月写初稿 + 1 个月完善**（总 12 周）；按 8 周初稿 + 4 周完善排期 | 2026-12-07 |
| 开发环境 | PyCharm + conda；全部仿真在 Linux 上运行 | 2026-12-07 |
| 工具配置 | 允许创建项目级 `.claude/commands` 与 `.mcp.json`（不动全局） | 2026-12-07 |
| 研究方向 | 交通流预测 + 多智能体控制；CoTV + iTransformer + GNN | 2026-12-07 |

## 3. 论文主张（当前版本）

- **大创新 1（GA-ACP）**：图增强的动作条件时空预测器。
- **大创新 2（PFCC）**：预测驱动的前瞻协同控制（frozen predictor + lookahead + PBRS + 风险惩罚）。
- **小创新**：two-branch、PBRS 不变性、分位数/CVaR 风险接口、反事实数据采集、混合渗透率鲁棒性、评估协议。
- 详细论证、RQ/H、章节、排期、go/no-go：`01_THESIS.md`。

## 4. 当前阶段与下一步

**阶段**：P0 — 管线修复 + 基线可信化（第 1 周；**1×1 seed42 baseline 与原文对比已完成**，seed43 重跑中，1×6 待跑，2026-12-07）。

**已完成（2026-12-07，均有 smoke 证据）**：

- [x] **P0-1 数据窗口**：新增 `src/cotvts/predictors/dataset.py`（唯一窗口实现），collect 改为“先存轨迹再切窗”；`test_dataset_window.py` 7 项通过；1×1 smoke：361 帧 → 332 窗口，`Y[i,0] == X[i+1,-1]` 误差 0。
- [x] **P0-2 ckpt 加载**：`apply_predictor_ckpt` 使用 `net_state/revin_state` + `strict=True` + C 校验；`test_ckpt_roundtrip.py` 4 项通过（含真实 1×1 ckpt）。
- [x] **P0-3 冻结**：`ITS_TRAIN_PRED=0` 时 `net.eval()`；主实验走离线 ckpt；per-worker 保存仍未做（P1）。
- [x] **P0-4 特征**：选最近车（position 降序）、固定车道顺序、TL→边映射兼容 grid/SumoNetwork、变长 padding；Dublin 变长仍会显式报错（P2）。
- [x] **P0-5 独立评估**：新增 `scripts/evaluate.py`：`explore=False`、固定 seeds、逐 episode 独立 env、tripinfo/SSM 解析、mean±std；1×6 smoke 成功（seed 1001：ATT 65.88、delay 8.45、TTC<3 222）。
- [x] **P0-6 配置**：`base_len` 动态、`ITS_H_USED` 默认统一为 3、seed 统一（`SEED`/`SUMO_SEED`）；config 与 train_ppo1 的重复注册仍未清理（P1）。
- [x] **P0-7 动作采样**：collect 按 TL/CAV 分别用 `action_space_tl/av`，不再把同一个 Discrete 动作发给所有 agent。
- [x] **P0-8 shaping**：移除硬编码 `alpha=0.05`，改用 `ITS_SHAPING_ALPHA`；公式仍是密度启发式，PBRS 在创新点中重做。
- [x] **新发现并修复**：wrapper 的 `_x_cpu = pin_memory()` 是 `__init__` 时的一次性拷贝，填 `_x_np` 后不更新 → 预测 NaN；改为共享内存后修复。
- [x] **工程**：11 个单测通过；1 次 1-iteration PPO（ITS 冻结）跑通；runner 端到端跑通并写入 registry。

**下一步 3 件事（按顺序）**：

1. [进行中] **E00 CoTV 1×1**：seed42 完成（20-episode eval）；seed43 第一次在 iter17 因 TraCI 连接失败中断，已记录 aborted 并重跑；seed44 待跑。完成后汇总 3-seed mean±std。
2. 跑 **E00 1×6 3 seeds**，与原文 1×6 CoTV 对比（65.56 / 8.70 / 7.27 / 169.19 / 68.28）。
3. **FixedTime 已可用**；补 MaxPressure，并扫 cycle 30/60/90；然后进入 GA-ACP（图+动作条件）。

## 5. 最近一次可信实验

| 项 | 值 |
|---|---|
| run | **E00 CoTV 1×1 seed42**（`E00__CoTV_grid__none__hna__s42__20261207-1548`） |
| 训练 | 150 iter，11.44 min，1.62M env steps，reward -272.42 |
| 评估 | 20 episodes，seeds 1001–1020，`explore=False` |
| 结果 | ATT **48.78 ± 0.42**；Delay **7.87 ± 0.42（论文口径）**；Fuel **8.46 ± 0.12**；CO₂ **196.76 ± 2.88**；TTC **32.35 ± 6.70** |
| 判断 | 与原文 CoTV 1×1（48.42 / 7.50 / 8.44 / 196.42 / 30.11）差 0.2–7.4%，**复现可信**；3 seeds/1×6 待补 |
| 证据 | `experiments/registry.yaml`；`results/<run_id>/eval/eval_summary.json`；`papers/CoTV_reproduction_comparison.md` |

**历史负结果（不可用作论文结论）**：2025-12-16 1×6 ITS H=1 online training + shaping 0.05，相比上游 CoTV 行程时间 +5.8%、延误 +45.4%、TTC×3.3；旧 npz/旧 ckpt 标签错误，已废弃。

> P0 smoke（2026-12-07）不是论文结果：1-iteration PPO、1-episode 评估，仅用于验证管线。正式数字以 `experiments/registry.yaml` 中 150-iteration + 20-episode 的 run 为准。

**CoTV 原文复现对比（1×1，2026-12-07）**：

- 本项目 E00 seed42：ATT 48.78、Delay **7.87（论文口径：duration−routeLength/v*；SUMO timeLoss=5.48）**、Fuel 8.46、CO₂ 196.76、TTC 32.35。
- 原文 CoTV（正式版 Table III，p.10509，18 episodes；DOI 10.1109/TITS.2023.3276416）：48.42 / 7.50 / 8.44 / 196.42 / 30.11；与 arXiv v2 数值逐项一致。
- 结论：五项指标差 0.2–7.4%，**复现可信**；Delay 必须用论文口径，不能拿 SUMO timeLoss 5.48 与原文 7.50 直接比。
- 详见 `papers/CoTV_reproduction_comparison.md`；正式版 PDF：`papers/CoTV_2023_TITS_published.pdf`。

## 6. 已知阻塞 / 风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| 1–2 个月排期极紧 | 两个大创新点可能做不完 | 8 周冲刺 + 4 周保底；每周 go/no-go；优先 1×1/1×6，砍 Dublin/1km |
| baseline 在 Ray 2.9 下 import 失败 | 无法做 PressLight/GLOSA 对比 | 先只保留 CoTV + FixedTime/MaxPressure；其余列为“非必需” |
| 单卡 16GB + SUMO CPU 瓶颈 | 1×6 一次约 100 分钟 | 实验排队过夜；1×1 快速迭代；3 seeds 而非 5 |
| 现有 ITS 集成为负收益 | 论文主线可能被质疑 | 先做 zero/shuffled/oracle 三控，确认“预测信息”本身是否有价值 |
| 文献中 2026 论文/DOI 可能未核实 | 引用错误 | 所有引用走 `/paper-read` 核验元数据；未核实标注，不进论文 |

## 7. 关键文件位置

- 项目分析（P0 清单）：`../项目分析结论.md`
- 论文方案：`01_THESIS.md`
- 实验矩阵：`04_EXPERIMENTS.md`
- git/实验管理：`05_GIT.md`
- 持久化协议：`06_CONTEXT.md`
- 工具链：`07_TOOLCHAIN.md`
- 决策记录：`09_DECISIONS.md`
- 创新点池：`10_IDEAS.md`
- 端到端科研流程：`11_WORKFLOW.md`
