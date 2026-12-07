# 文献地图与阅读协议（Literature）

> 更新：2026-12-07
> 调研方式：2026-12-07 三路 Web 检索（交通预测 / MARL-TSC / 工具链）+ 项目内既有知识。
> **重要**：2025–2026 条目的链接与 venue 来自自动检索，**未逐条人工核验**。引用前必须用 `/paper-read` 核对 DOI/arXiv/作者/venue；未核实的内容不得写进论文。

---

## 1. 技术路线图（2024–2026）

### 1.1 交通流/时空预测

| 路线 | 代表 | 2026 状态 | 对本论文 |
|---|---|---|---|
| 反转注意力 | iTransformer (ICLR'24) | 主流强 baseline，已非前沿 | **底座** |
| Patch/通道独立 | PatchTST (ICLR'23) | 强 baseline | 对比 |
| 多尺度/SSM | TimeMixer、S-Mamba、TimeMachine | 退居 baseline | 不使用 |
| 时空 GNN | STGCN/DCRNN/GraphWaveNet/MTGNN | 必修 baseline，已饱和 | 图模块的参照 |
| 自适应时空 Transformer | STAEformer (CIKM'23) | 必须打赢的强 baseline | 预测对比 |
| 图 Transformer/层次化 | PatchSTG (KDD'25)、GLMST (WWW'25) | 效率与新结构仍在推进 | 借鉴稀疏/层次化 |
| 时空基础模型 | UniST (KDD'24)、UrbanFM (KDD'26) | 数据/算力壁垒高 | 不追，只讨论 |
| LLM 预测 | ST-LLM、GPT4TFP | 2026 退潮，增益可疑 | 不碰 |
| 概率/扩散/共形 | DiffSTG、UrbanDiT、CONTINA | 校准与少步是重点 | **分位数/CVaR 接口** |
| 预测–决策耦合 | decision-focused、performative、world model | **近乎空白** | **主创新切口** |

**判断**：只换时序主干收益 <2%；瓶颈在空间建模、数据规模、以及“预测是否被决策使用”。本论文应把力气放在“动作条件 + 闭环使用”，而不是刷 PEMS 的 MAE。

### 1.2 MARL 信号控制 / CAV 协同

| 路线 | 代表（待核实） | 状态 | 对本论文 |
|---|---|---|---|
| 值分解/图协调 | CoLight (IJCAI'19)、PressLight (KDD'19)、MPLight (KDD'20)、CoSLight (KDD'24) | 主流 baseline | 对比/讨论 |
| 通用化/跨城市 | Unicorn (T-ITS'26)、X-Light (IJCAI'24)、CityLight (CIKM'25) | 主流 | 不追 |
| LLM/VLM 决策 | LLMLight (KDD'25)、CoLLMLight (ICLR'26)、Traffic-R1 (ACL'26)、VLMLight (NeurIPS'25) | 爆发但未成熟 | **不作主创新**，只讨论 |
| 世界模型/模型基 RL | AMM (ICAPS'26)、Predict-to-Generate (CIKM'26) | 早期 | **最接近的竞争线** |
| 安全约束 RL | MAPPO-LCE (JATS'25)、CFLight (KDD'26) | 上升 | 风险惩罚参照 |
| 离线 RL | DiffLight (NeurIPS'24)、OffLight | 小分支 | 预训练可选 |
| CAV + 信号 | CoTV (T-ITS'23)、Uni-Light (IJTST'26)、HONEST-CAV (IV'26) | 活跃 | **直接对话对象** |
| 混合渗透率 | UniTSA (TVT'24) 等 | 标准 sweep | 鲁棒性实验 |

**关键空白**：现有“预测增强 CoTV”多把预测当特征或启发式 shaping；**动作条件预测 + 前瞻决策 + 不确定性约束**在 CoTV 这类混合动作空间上几乎没人做。这就是本论文的立足点。

---

## 2. 必读锚点（已确认存在，优先精读）

| # | 论文 | venue/年 | 链接 | 读什么 |
|---|---|---|---|---|
| 1 | CoTV: Cooperative Control for Traffic Light Signals and CAVs | IEEE T-ITS 2023, 24(10):10501–10512, DOI 10.1109/TITS.2023.3276416 | arXiv:2201.13143；正式版 `papers/CoTV_2023_TITS_published.pdf`；代码 github.com/Guojyjy/CoTV；**对比见 `papers/CoTV_reproduction_comparison.md`** | 环境/动作/奖励/训练协议；复现基线 |
| 2 | iTransformer: Inverted Transformers Are Effective for Time Series Forecasting | ICLR 2024 | arXiv:2310.06625；代码 github.com/thuml/iTransformer | 变量 token、反转注意力；对齐官方实现 |
| 3 | PatchTST | ICLR 2023 | arXiv:2211.14730 | patch/通道独立；强 baseline |
| 4 | STAEformer | CIKM 2023 | arXiv:2308.10425 | 自适应时空嵌入；必比 baseline |
| 5 | Graph WaveNet | IJCAI 2019 | arXiv:1906.00121 | 自适应邻接；图模块参照 |
| 6 | DCRNN | ICLR 2018 | arXiv:1707.01926 | 扩散卷积；时空 GNN 起点 |
| 7 | STGCN | IJCAI 2018 | arXiv:1709.04875 | 图卷积+门控时序 |
| 8 | CoLight | IJCAI 2019 | arXiv:1905.11927 | 图注意力协调 |
| 9 | PressLight | KDD 2019 | arXiv:1905.11927 附近（核实） | pressure reward；baseline |
| 10 | MPLight | KDD 2020 | arXiv:1905.11927 附近（核实） | 压力+协调 |
| 11 | Ng, Harada, Russell: Policy Invariance Under Reward Transformations | ICML 1999 | 经典 PBRS | **PBRS 理论依据** |
| 12 | DreamerV3 / TD-MPC2 | Nature 2025 / ICLR 2024 | 核实 | 世界模型/lookahead 参照 |

> 注：CoLight/PressLight/MPLight 的 arXiv 编号相近，引用前务必核对；不要凭记忆写。

---

## 3. 2025–2026 候选清单（**待核实**，按主题分组）

> 使用方式：先跑 `/paper-read <arxiv-id|url>`，核验元数据并写 `docs/papers/<id>.md`；核验通过后再进论文参考文献。

### 3.1 预测侧

| 论文 | venue/年（待核实） | 一句话 | 与本论文关系 |
|---|---|---|---|
| FutureLight | PVLDB 2026 | 未来路径数据+信号感知仿真器注入 RL-TSC | 最直接对照：预测如何进控制 |
| PatchSTG | KDD 2025 | KDTree 空间 patch + 双注意力，O(N·S) | 图/效率 baseline |
| UrbanFM | KDD 2026 | 十亿级 WorldST + 极简注意力 + EvalST | 基础模型趋势，讨论用 |
| ST-TTC | NeurIPS 2025 | 测试时频域校准，抗分布漂移 | 在线自适应参照 |
| CONTINA | TR-C 2026 | 自适应分位数共形，覆盖率保证 | 不确定性接口 |
| UrbanDiT | NeurIPS 2025 | 扩散 Transformer + 统一掩码任务 | 概率预测参照 |
| UniST | KDD 2024 | 通用掩码预训练 + 时空 prompt | 基础模型起点 |
| FactoST | NeurIPS 2025 | 时间预训练 + 轻量空间适配 | 轻量迁移 |
| STRAP | NeurIPS 2025 | 时空模式检索增强，抗漂移 | 跨场景 |
| USTBench | ICLR 2026 | LLM 城市 agent 四维基准 | 冷静剂/讨论 |
| Chronos-2 | 2025 | 通用 TSFM，多变量/协变量 | 微调候选（不推荐主线） |

### 3.2 控制侧

| 论文 | venue/年（待核实） | 一句话 | 与本论文关系 |
|---|---|---|---|
| Uni-Light | IJTST 2026 | 单 agent 多维动作+无效动作掩码，显式对比 CoTV | 最直接后继 |
| TR-C 2026 冲击波 | TR-C 2026 | 冲击波排队预测到达，建议速度作 shaping | 预测增强 CoTV 模板 |
| HONEST-CAV | IEEE IV 2026 | 分层 VDN + SPaT 预测驱动 CAV | 分层替代联合动作 |
| AMM | ICAPS 2026 | 观测适配+元学习潜在动力学+滚动规划 | lookahead/世界模型最近 |
| Predict-to-Generate | CIKM 2026 | 扩散世界模型 + 动作条件潜在动态 | 与“动作条件”最接近 |
| LLMLight | KDD 2025 | LLM 选相位 | 讨论/对比 |
| CoLLMLight | ICLR 2026 | 时空图+复杂度感知+异步 LLM 协作 | 多路口 LLM |
| Traffic-R1 | ACL 2026 | 3B Qwen 专家 + RL 微调 | 边缘部署 LLM |
| VLMLight | NeurIPS 2025 | VLM+LLM 元控制，PPO/深思切换 | 多模态/安全 |
| Unicorn | T-ITS 2026 | 统一表示+路口特化+对比学习 | 通用 MARL SOTA |
| CoSLight | KDD 2024 | 协作对象选择与控制联合学习 | 图协调 baseline |
| X-Light | IJCAI 2024 | Transformer-on-Transformer 元 MARL | 迁移 baseline |
| DiffLight | NeurIPS 2024 | 部分奖励条件扩散，离线 TSC | 离线/生成 |
| MAPPO-LCE | JATS 2025 | MAPPO+Lagrange 成本估计 | 安全约束参照 |
| CFLight | KDD 2026 | 反事实安全 RL | 安全参照 |
| Proactive-XLight | TMC 2025 | 概率预测+不确定性+当前–未来权衡 | 不确定性模板 |
| UniTSA | TVT 2024 | junction matrix 统一 V2X + LoRA | CAV 感知基线 |

---

## 4. 数据集与 benchmark

| 类型 | 数据集 | 用途 | 注意 |
|---|---|---|---|
| 公开预测 | METR-LA、PEMS-BAY | sanity check | 已饱和，不主刷 |
| 公开预测 | PEMS03/04/07/08 | 对比 | PEMS04 有 307/207 节点两种前处理，split 不统一 |
| 大规模 | LargeST | 基础模型/大规模 | 单卡压力大 |
| 新榜 | EvalST（待核实） | zero/few-shot | 2026 新榜，引用前核实 |
| 仿真 | SUMO/Flow（本项目） | 闭环控制 | 秒级决策 vs 5 min 预测粒度不匹配 |
| 仿真 | CityFlow | TSC 通用 | 本项目不用，讨论用 |

**本论文不需要刷公开预测榜**；预测实验在自有 SUMO 数据上做，公开数据集只作为“方法可迁移性”的补充（若时间允许）。

---

## 5. 审稿人/答辩最常问的问题

1. 提升来自预测，还是来自更大网络/额外计算？（→ zero/shuffled/oracle 三控）
2. 预测器真的比 persistence 好吗？skill score 多少？（→ P1）
3. baseline 是否同算力、同超参、同评估协议？（→ 统一 runner）
4. 换种子/换场景还成立吗？（→ 3 seeds + 1×1/1×6）
5. 预测误差如何影响控制？有“精度–收益”曲线吗？（→ E8/E9）
6. reward shaping 会改变最优策略吗？（→ PBRS 证明）
7. 安全性有改善吗？TTC 是否按 exposure 归一化？（→ 每车公里冲突率）
8. 多路口可扩展吗？attention/lookahead 复杂度如何？（→ 计算开销表）
9. 为什么不用 LLM/基础模型？（→ 讨论：算力、延迟、复现；本论文聚焦闭环决策）

---

## 6. 阅读协议（每周 5 篇，2 小时/篇）

1. `/lit-scan <主题>`：多源检索、去重、Top10 + gap map。
2. 选 5 篇 → `/paper-read <id>`：写入 `docs/papers/<year>-<firstauthor>-<slug>.md`。
3. 每篇必须填：问题、假设、方法、数据、指标、实验缺陷、与 CoTV/GA-ACP/PFCC 的关系、可复现性、3 个可借鉴点、1 个可攻击点。
4. 每周更新 `02_LITERATURE.md` 的“已读/待读”状态与 `10_IDEAS.md`。
5. 引用前核对：标题、作者、venue、年份、DOI/arXiv、页码；**五要素缺一不可**。

### 单篇笔记模板

见 `docs/papers/README.md`。

---

## 7. 相关工作（第 2 章）写作提纲

1. **交通流预测**：统计模型 → 深度学习 → 时空 GNN → Transformer/iTransformer → 概率/基础模型；落脚到“无条件预测的局限”。
2. **信号控制与 MARL**：固定配时 → 强化学习 → 图协调 → 多智能体 → CAV 协同（CoTV）；落脚到“预测如何进入控制”。
3. **动作条件预测与世界模型**：model-based RL、lookahead、decision-focused learning；落脚到“反事实预测的决策价值”。
4. **奖励塑形与安全约束**：PBRS、CMDP/Lagrangian、CVaR；落脚到“预测不确定性的风险接口”。
5. **小结**：三个 gap（G1/G2/G3）→ 本论文的两个创新点。

---

## 8. 引用核验清单（写论文前逐条过）

- [ ] 每个引用有 DOI 或 arXiv ID。
- [ ] venue/年份与官方页面一致（不是博客/二手综述）。
- [ ] 作者顺序正确。
- [ ] 引用的数字/结论能在原文定位（页码/表号）。
- [ ] 2026 年论文标注检索日期；预印本注明 “preprint”。
- [ ] 不引用无法访问的论文作为关键证据。
