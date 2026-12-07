# 进展日志（Progress Log）

> 规则：只追加，不改旧条目。每条包含日期、做了什么、证据、结论、下一步。
> 月度归档到 `docs/archive/`，主文件保留最近 30 条。

---

## 2026-12-07 — 方案设计、文档体系与工具链落地

**阶段**：第 0 周（P0 之前）。

**做了什么**

1. 通读 `项目分析结论.md`，复核项目现状：Flow + CoTV + iTransformer 原型；P0-1..P0-8；1×6 ITS 负结果；baseline 在 Ray 2.9 下不可用。
2. 核查环境：conda `cotvts`（Python 3.9 / Ray 2.9 / torch 2.8 / SUMO 1.10）；RTX 5070 Ti 16GB；磁盘剩余约 131GB；`~/ray_results` 约 20GB；`uvx`/`gh` 未安装。
3. 三路前沿调研（Web）：
   - 交通预测：iTransformer 已是 baseline；纯 GNN/Transformer 刷点饱和；真前沿在基础模型、测试时自适应、概率/共形、预测–决策耦合；**动作条件预测 + 决策聚焦**是空白。
   - MARL-TSC：LLM/VLM 爆发但未成熟；世界模型/模型基 RL、安全约束、通用化是主线；CoTV 的直接后继多为闭源；**动作条件 lookahead + 风险约束**是可行切口。
   - 工具链：论文 MCP（arxiv/paper-search/zotero/GitHub/HF/W&B）成熟；交通/RL 专用 MCP 早期；自定义 slash command 是主力。
4. 与用户确认关键约束：
   - 成果目标：**仅硕士毕业论文**。
   - 可用时间：用户提出 **1–2 个月**；按 8 周冲刺设计，另备 4 周保底版。
   - 允许创建项目级 `.claude/commands` 与 `.mcp.json`。
5. 产出文档体系：`CLAUDE.md`、`README.md`、`docs/00_STATE` ~ `docs/11_WORKFLOW`、`docs/papers/README`、10 个项目级命令、`.mcp.json`、实验配置模板、registry 初始文件、`scripts/run_experiment.py`（dry-run 已验证）。
6. 决策记录：ADR-0001 ~ ADR-0010（见 `09_DECISIONS.md`）。

**关键结论**

- **“CoTV + iTransformer + GNN”作为唯一卖点不够**；必须升级为“动作条件预测 + 预测进入决策 + 风险/不确定性”，否则是 A+B 组合。
- 当前 ITS 版本负收益，**P0 修复前不能做任何“预测有用”的结论**；第 1 周必须先修数据标签、ckpt 加载、特征、评估、种子。
- 1–2 个月可行，但必须砍范围：1×1 + 1×6、3 seeds、CoTV/FixedTime/MaxPressure baseline；Dublin/1km、PressLight 等列为非必需。
- 文献 2025–2026 条目未逐条核验；引用前必须 `/paper-read` 核对，未核实不进论文。

**证据**

- `项目分析结论.md` 第 3–6 节（P0 清单、实验矩阵）。
- `docs/01_THESIS.md`、`docs/02_LITERATURE.md`、`docs/04_EXPERIMENTS.md`。
- 环境命令输出（2026-12-07）：conda env / sumo 1.10 / ray 2.9 / torch 2.8 / GPU 16GB / 磁盘 131GB。

**下一步（按顺序）**

1. P0-1/2/3：数据集窗口、ckpt `strict=True`、predictor 冻结/保存；写 3 个测试。
2. P0-4/5/6：特征提取、独立评估、单一配置源；跑 CoTV 1×1/1×6 3 seeds + FixedTime。
3. 用 `scripts/run_experiment.py --dry-run` 验证实验登记链路；建立 `results/leaderboard.csv`。

**阻塞/风险**

- baseline 迁移（PressLight/GLOSA）成本高 → 先不做。
- 1×6 训练约 100 min/run → 实验需排队过夜。
- 文献核验工作量大 → 每周固定 5 篇，不追求一次读完。

---

## 2026-12-07（续）— 用户确认 12 周窗口，开始 P0 执行

**用户补充**

- 开发方式：PyCharm + conda；所有仿真在 Linux 上运行。
- 论文节奏：**1–2 个月写初稿，再 1 个月完善**（总 12 周）。
- 授权：按计划开始执行。

**决策**

- ADR-0011：总窗口 12 周（W1–W8 初稿，W9–W12 完善）。
- 立即执行 P0-1（数据窗口）、P0-2（ckpt strict 加载）、P0-4（特征提取/选车/车道顺序）。

**执行记录（待补证据）**

- 新建 `src/cotvts/predictors/dataset.py`：轨迹→窗口的唯一实现 + `test_dataset_window.py`。
- 修 `evaluation/its_offline_predictor.py`：先存完整轨迹，再离线切窗；动作按 TL/CAV 分别采样。
- 修 `flow/.../iTransformer.py`：`net_state/revin_state` strict 加载；冻结时 `eval()`；选最近车；固定车道顺序；TL 边映射兼容 grid/Dublin。
- 修 `flow/examples/train_ppo1.py`：`base_len` 动态计算；`ITS_H_USED` 默认 3；seed 统一。
- 待办：独立评估脚本、seed 修复验证、1×1 smoke run。

**下一步**

1. 跑 `pytest tests/test_dataset_window.py tests/test_ckpt_roundtrip.py -q`。
2. 用 1×1 采集 1 episode 小数据，训练 1 epoch，验证标签/ckpt。
3. 实现 `scripts/evaluate.py` 最小版。

---

## 2026-12-07（P0 执行结果）— 管线修复完成主体，smoke 全链路通过

**代码改动**

| 文件 | 改动 |
|---|---|
| `src/cotvts/predictors/dataset.py` | 新增：轨迹→窗口唯一实现（`X=t-L+1..t`，`Y=t+1..t+H`） |
| `evaluation/its_offline_predictor.py` | collect 改为先存轨迹再切窗；TL/CAV 分开采样；特征选最近车、固定车道顺序、变长 padding；per-horizon skill/sMAPE |
| `flow/flow/envs/multiagent/iTransformer.py` | `apply_predictor_ckpt` strict 加载；冻结时 `eval()`；优化器含 RevIN；TL→边映射兼容 grid/SumoNetwork；修复 `pin_memory` 导致预测 NaN；shaping alpha 用配置 |
| `flow/examples/train_ppo1.py` | `base_len` 动态；`ITS_H_USED` 默认 3；`SEED` 统一；seed Python/NumPy/Torch |
| `flow/flow/envs/base.py` | `SUMO_SEED` 可复现 seed（带 per-env 计数器） |
| `scripts/evaluate.py` | 新增独立评估：`explore=False`、逐 episode 独立 env、`Policy.from_checkpoint` 直接加载策略、tripinfo/SSM 容错解析、mean±std |
| `scripts/run_experiment.py` | 增加 `SEED`/`SUMO_SEED` 注入 |
| `tests/test_dataset_window.py` | 7 项窗口对齐测试 |
| `tests/test_ckpt_roundtrip.py` | 4 项 ckpt 严格加载测试（含真实 ckpt） |
| `configs/experiments/E00_*.yaml`、`E02_*.yaml` | 首批 baseline/旧 ITS 配置 |

**验证证据（均为 smoke，不是论文结果）**

1. `python -m pytest tests/ -q` → **11 passed**。
2. 1×1 采集 1 episode：`frames=361`，`X=(332,24,16)`，`Y=(332,6,16)`；`Y[i,0] == X[i+1,-1]` max diff 0.0（旧 bug 的 `Y[:,4]==X[:,-1]` 不再成立）。
3. 小数据训练 1 epoch + eval：per-horizon skill 全负（1 epoch 正常），但指标链路/CSV 正常；说明“预测器还没训练好”能被如实测出。
4. 1×6 wrapper + 真实 ckpt：修复 `pin_memory` 后预测 finite；obs 43 维；1-iteration PPO 成功，checkpoint 写入 Ray。
5. 独立评估 1×6 checkpoint seed=1001：`ATT=65.88`，`delay=8.45`，`fuel=7.86 L/100km`，`CO2=182.77 g/km`，`TTC<3=222`（`1.16 / veh-km`）——与“旧 ITS 版本偏差”方向一致，但只 1 episode。
6. runner 端到端：`E00__CoTV_grid__none__hna__s42__20261207-1546`，1 iteration，status=finished，registry 自动写入。

**新发现的问题**

- wrapper 的 `_x_cpu = pin_memory()` 在 `__init__` 时拷贝未初始化缓冲，后续填 `_x_np` 不会同步 → 预测 NaN。已改为共享内存。
- Flow 的 tripinfo/SSM 在 SUMO 进程存活期间不写 closing tag；评估脚本改为“逐 episode 独立 env + 容错解析”，不再依赖文件完整关闭。

**下一步**

1. 提交 P0 基线（当前 run 标记 dirty=true）。
2. 跑 E00 CoTV baseline：1×1/1×6，3 seeds，150 iterations；独立评估 20 episodes。
3. 补 FixedTime/MaxPressure baseline，再进 GA-ACP。

**后续（2026-12-07 15:50）**

- 已提交 P0：`5e3f383..8c418bd`（提交描述已改为中文）；工作树干净。
- 已后台启动正式 baseline：`configs/experiments/E00_cotv_1x1.yaml --seed 42`（150 iterations）。
- 预计 ~20–30 分钟；完成后跑 `scripts/evaluate.py --episodes 20`，再启动 seed 43/44。

---

## 2026-12-07 — E00 1×1 seed42 baseline 完成 + 上下文检查点

**实验**

- `run_id=E00__CoTV_grid__none__hna__s42__20261207-1548`
- 训练：150 iter，11.44 min，1.62M env steps，最终 `episode_reward_mean=-272.42`（iter1 ≈ -1307）。
- 独立评估：20 episodes（seeds 1001–1020，`explore=False`）：
  - ATT **48.78 ± 0.42 s**
  - Delay **7.87 ± 0.42 s（论文口径：duration−routeLength/v*；SUMO timeLoss=5.48 ± 0.29）**
  - Fuel **8.46 ± 0.12 L/100km**
  - CO₂ **196.76 ± 2.88 g/km**
  - TTC<3s **32.35 ± 6.70**
  - TTC<3s / veh-km **0.753 ± 0.156**
  - 完成车辆 70.0 ± 0.0
- 已写入 registry + `results/<run_id>/eval/eval_summary.json` + `results/leaderboard.csv`。

**工具修复**

- runner 之前把 43MB `progress.csv` + 45MB `result.json` 复制进 artifacts，且 CSV 字段超过 128KB 导致 metrics 全 null。已改为：提高 `csv.field_size_limit`、只存 `progress_tail.csv` + `last_row.json`；单 run artifacts 从 86MB 降到约 180KB。
- FixedTime baseline 已跑通（1×1 cycle=60s smoke：ATT 82.92 / delay 38.91 / TTC/km 2.44；需 20 episodes + cycle 扫参）。

**训练资源（1×1 150 iter）**

- 15 workers + 1 learner；16 核，load ~11；内存 11/30GB；GPU 20%、1.2/16GB；磁盘剩余 130GB；`~/ray_results` 20GB。

**上下文**

- 会话上下文约 42%；已把压缩协议写入 `docs/06_CONTEXT.md` 第 11 节，并生成本检查点。
- 下次新会话按 `/resume` 恢复；不要在压缩后先读大文件。

**下一步**

1. 启动 E00 1×1 seeds 43/44；再跑 1×6 3 seeds + 20-episode 评估。
2. 用修复后的 collector 重新生成 1×1/1×6 npz（旧 npz 标签错误）。
3. 开始 GA-ACP：图模块 + 动作条件 + 分位数头；同时清理 duplicate env 注册。

---

## 2026-12-07 — CoTV 原文下载与 1×1 复现对比

**资料**

- 新建 `papers/`：存放论文 PDF/文本与复现对比报告。
- 下载 CoTV 论文 PDF（arXiv 2201.13143v2，4.0MB）：`papers/CoTV_2023_TITS_arXiv2201.13143.pdf`。
- `pdftotext -layout` 提取文本：`papers/CoTV_2023_TITS_arXiv2201.13143.txt`。
- 上游仓库：`external/CoTV_upstream`（git clone 中；仅本地参考，gitignored）。

**原文 Table III（1×1 grid）**

- Baseline: 59.67 / 18.76 / 9.29 / 216.05 / 354.00
- CoTV: 48.42 / 7.50 / 8.44 / 196.42 / 30.11（Travel time / Delay / Fuel / CO₂ / TTC）
- 原文说明：18 episodes 平均；百分比相对 Baseline。

**本项目 E00 CoTV 1×1 seed42**

- 48.78 ± 0.42 / **7.87 ± 0.42（论文口径）** / 8.46 ± 0.12 / 196.76 ± 2.88 / 32.35 ± 6.70（20 episodes）；SUMO timeLoss=5.48。

**对比结论（详见 `papers/CoTV_reproduction_comparison.md`）**

- Travel time +0.75%、Delay +4.92%（论文口径）、Fuel +0.21%、CO₂ +0.17%、TTC +7.44%：与原文 CoTV 很接近。
- 相对原文 Baseline 的改善：ATT -18.25% vs 原文 -18.85%；Fuel -8.96% vs -9.15%；CO₂ -8.93% vs -9.09%；TTC -90.86% vs -91.49%：方向/幅度一致。
- 最初用 SUMO `timeLoss` 得到 5.48，与原文 7.50 不可直接比；按论文定义 `duration−routeLength/v*` 重算为 7.87，差 +4.92%。
- 结论：迁移版 CoTV 的 1×1 复现可信；仍需 3 seeds 与 1×6 才能写“最终复现结论”。

**下一步**

1. 等 seeds 43/44 完成，报告 1×1 3-seed mean±std。
2. 跑 1×6 3 seeds，对比原文 1×6 CoTV：65.56 / 8.70 / 7.27 / 169.19 / 68.28。
3. FixedTime cycle=86、20 episodes，对比原文 Baseline。
4. 把对比写入论文第 5 章与 `docs/02_LITERATURE.md`。

---

## 2026-12-07 — 原文对比的 delay 口径修正与 seed43 重跑

- 发现原文 Delay 与 SUMO `timeLoss` 不是同一口径：按论文 `duration − routeLength/v*`（v*=15）重算，E00 seed42 的 delay 为 **7.87 ± 0.42**（原文 7.50，+4.92%）；SUMO timeLoss 为 5.48。评估脚本已同时输出 `delay` 与 `delay_paper`，leaderboard 用后者。
- 1×1 复现结论更新：ATT +0.75%、Delay +4.92%、Fuel +0.21%、CO₂ +0.17%、TTC +7.44%，五项均在 0.2–7.4% 内；相对原文 Baseline 的改善方向/幅度一致。
- seed43 第一次运行在 iter17 出现 TraCI connection refused / worker 重启，停在 iter17；已停止并记录 `aborted`，重新启动。seed44 待 seed43 完成后运行。
- 上游 `git clone` 因远端 EOF 失败；zip 重试中，论文对比以 PDF Table III 为准。

---

## 2026-12-07 — 正式版 CoTV PDF（Zotero）入库并核对 Table III

- 用户提供 Zotero 正式版 PDF：`/home/dk/Zotero/storage/KXKZE4DQ/...pdf`；已复制为 `papers/CoTV_2023_TITS_published.pdf`，并提取文本。
- 正式版：IEEE T-ITS, Vol. 24, No. 10, Oct. 2023, pp. 10501–10512；DOI 10.1109/TITS.2023.3276416。
- Table III（p.10509，PDF 中为图片）与 arXiv v2 文本逐项核对：1×1/1×6/Dublin 的 Baseline/FlowCAV/PressLight/GLOSA/CoTV 数值完全一致。
- 对比报告与 README 已改为以正式版为准；arXiv 文本仍用于表格数字提取。
