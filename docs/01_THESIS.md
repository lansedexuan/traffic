# 论文主方案（Thesis Plan）

> 更新：2026-12-07
> 定位：**仅硕士毕业论文**；可用窗口 1–2 个月，按 **8 周冲刺版** 设计，附 4 周保底版与 4 个月扩展版。
> 一句话：把“预测拼进观测”升级为“**为决策而预测**”——预测器动作条件化、控制端前瞻化、风险显式化。

---

## 1. 题目与贡献表述

**候选题目**

- 《面向信号灯–网联车协同控制的动作条件时空预测与前瞻决策方法研究》
- 《预测驱动的信号灯–CAV 多智能体协同控制：从动作条件预测到风险感知决策》

**贡献（绪论可直接改写）**

1. 提出 **GA-ACP**：图增强的动作条件时空预测器，把路口拓扑、信号相位与 CAV 动作纳入统一预测框架，输出多 horizon 分位数预测，回答“若采取某动作，未来会怎样”。
2. 提出 **PFCC**：预测驱动的前瞻协同控制框架，用冻结预测器做候选动作 lookahead，结合 potential-based reward shaping 与不确定性风险惩罚，在不改变最优策略的前提下加速学习并提升安全性。
3. 构建可复现的实验协议与消融体系，系统回答“预测在什么条件下、以何种接口，才能真正提升闭环控制”。

> 诚实定位：**“iTransformer + GNN”本身不是 2026 年的前沿卖点**，它只是实现载体。论文的新颖性必须落在“动作条件/反事实”和“预测如何进入决策”上；否则会被评为 A+B 组合。

---

## 2. 问题、Gap 与研究问题

### 2.1 现有工作的三个 Gap

| Gap | 现状 | 后果 |
|---|---|---|
| **G1 预测是无条件的** | iTransformer/PatchTST/STAEformer 等只做 `P(未来|历史)`，不输入信号相位/CAV 动作 | 无法回答“切换相位会怎样”，预测对控制只是额外特征 |
| **G2 预测与控制松耦合** | 多数工作把预测拼到观测或做启发式 shaping | 预测误差不进入决策风险；网络容量与预测信息无法区分 |
| **G3 闭环不确定性缺失** | 预测论文报 MAE/CRPS，控制论文报延误；很少把预测不确定性传到安全约束 | 需求突变/混合渗透率下性能与安全无保证 |

### 2.2 研究问题

- **RQ1（预测）**：动作条件 + 图结构能否让预测器在相同数据下更准，并且更能区分不同候选动作的未来？
- **RQ2（决策）**：把动作条件预测用于 lookahead/候选评估，能否比“拼接预测特征”带来更大控制收益？
- **RQ3（机制）**：收益来自预测信息、网络容量，还是额外计算？用 zero/shuffled/oracle 三控区分。
- **RQ4（风险）**：预测不确定性用于 CVaR/风险惩罚，能否在需求突变与混合渗透率下降低 TTC 冲突而不显著牺牲效率？
- **RQ5（边界）**：预测 horizon、预测精度、渗透率如何影响控制收益？给出“何时值得预测”的经验规律。

### 2.3 假设

- **H1**：动作条件预测在 6 s horizon 的 skill score 比无条件 iTransformer 高 ≥5%，反事实动作排序准确率显著更高。
- **H2**：frozen GA-ACP + lookahead 在 1×1/1×6 上比 CoTV 降低平均延误 ≥10%，且优于“拼接预测”版本。
- **H3**：收益不能由网络容量解释：zero-pred/shuffled-pred 与 real-pred 有显著差距。
- **H4**：PBRS 不改变最优策略，且比无 shaping 收敛更快（达到相同性能所需 env steps 更少）。
- **H5**：不确定性风险惩罚在需求突变下降低 TTC<3 s 冲突率，效率损失 <5%。

---

## 3. 大创新点 1：GA-ACP（图增强动作条件预测）

### 3.1 形式化

- 历史：`X_{t-L+1:t} ∈ R^{L×C}`，C 为变量数（1×6 时 96 = 6 路口 × 16 特征）。
- 图：`G=(V,E)`，V 为路口/车道 token，E 来自 SUMO 路网（距离、车道数、限速）；支持动态边（CAV 轨迹邻接）。
- 动作上下文：`A_{t+1:t+H}`，信号相位 one-hot（每路口 4 相）+ 最近 CAV 加速度/位置。
- 目标：`P(X_{t+1:t+H} | X_{t-L+1:t}, G, A_{t+1:t+H})`，输出 H 个 horizon × C 个变量的分位数 `{q=0.1,0.5,0.9}`。

### 3.2 结构（4 个模块）

1. **变量 token 化**：沿用 iTransformer，把每个变量（车道特征）作为 token，而非时间步。
2. **图混合**：按路口分组 token，用 GAT/GCN 在路口间传消息；残差连接；邻接矩阵由 SUMO 网络导出，支持 mask 变长进口道。
3. **动作条件**：动作序列经小 GRU/Transformer 编码，用 FiLM（`γ(a), β(a)`）调制 token，或与 token 做 cross-attention；未来每个 horizon 都可条件化。
4. **多 horizon 分位数头**：H 个 horizon embedding + 分位数输出；变量加权损失，避免 distance 量级主导。

### 3.3 训练数据（关键）

- **行为策略多样化**：CoTV checkpoint + ε-greedy + 随机相位/随机 CAV 动作，覆盖反事实动作空间。
- **反事实对（加分项）**：同一 SUMO 状态用 `saveState/loadState` 或同种子重放，分叉执行不同相位 H 步，得到配对样本；若工程成本高，降级为“记录动作的条件预测”，反事实排序只在小规模分支数据上评估。
- **标签修正**：`X=t-L+1..t`，`Y=t+1..t+H`（当前代码是错的，见 `项目分析结论.md` P0-1）。

### 3.4 损失

```
L = Σ_h Σ_c w_c · QuantileLoss(y, ŷ_q)
  + λ_g · GraphSmoothness(pred, A)
  + λ_p · PersistenceResidualLoss   # 预测残差而非绝对值，帮助优化
```

`w_c` 按变量尺度归一化；distance 不再主导。

### 3.5 预测侧实验

| 编号 | 内容 | 对比 |
|---|---|---|
| P1 | 修数据 + iTransformer baseline | persistence / historical mean / LSTM |
| P2 | + 图混合 | iTransformer、STAEformer（若时间允许） |
| P3 | + 动作条件 | P2（无动作） |
| P4 | + 分位数 | 点预测 + Gaussian NLL |
| P5 | 反事实排序 | 动作扰动下预测的排序准确率 / 单调性 |
| P6 | 跨需求/渗透率 | 训练分布外测试 |

指标：每 horizon/变量的 MAE、RMSE、sMAPE；skill score `1 - MAE_model/MAE_persistence`；CRPS/覆盖率；反事实排序准确率；推理延迟。

---

## 4. 大创新点 2：PFCC（预测驱动的前瞻协同控制）

### 4.1 框架

在每个 TL 决策步：

1. PPO 策略给出 `π_i(a|s)`，取 top-k 候选相位（k=2–3）。
2. 对每个候选，构造未来 H 步动作序列（保持/切换），用冻结 GA-ACP 预测未来状态。
3. 计算替代代价：
   ```
   J(a_i) = Σ_h [ w_q·queue_h + w_d·delay_h + w_s·Risk_h + w_u·Uncertainty_h ]
   Risk_h  = CVaR_α(TTC_h) 或预测队列上尾风险
   ```
4. 综合打分：`S(a_i) = log π_i(a_i|s) + α·(-J(a_i)/scale)`，取 argmax（或 softmax 采样）。
5. 训练时以概率 p 使用 lookahead，避免训练/推理分布错位；评估时始终启用。

### 4.2 三个组成部分

| 组件 | 作用 | 理论/实现 |
|---|---|---|
| **Lookahead** | 把预测变成“候选动作评估”，而非额外 obs | 无需可微仿真；模型前向 k×H 次，成本可控 |
| **PBRS** | 用预测拥堵构造势函数，加速学习且不改变最优策略 | `r' = r + γΦ(s') - Φ(s)`，`Φ(s) = -Σ queue_i(s)`；Ng et al. 1999 |
| **风险惩罚** | 把预测不确定性传到安全约束 | 分位数 → CVaR；加 penalty 或 Lagrangian 约束 |

### 4.3 控制侧实验

| 编号 | 条件 | 目的 |
|---|---|---|
| E0 | CoTV baseline | 基线 |
| E1 | CoTV + two-branch + zero pred | 架构控制 |
| E2 | CoTV + frozen iTransformer concat | 预测信息（旧方案） |
| E3 | CoTV + frozen GA-ACP concat | 新预测器 |
| E4 | CoTV + GA-ACP lookahead | 前瞻决策 |
| E5 | E4 + PBRS | 加速/稳定性 |
| E6 | CoTV + oracle future | 完美预测上界 |
| E7 | CoTV + shuffled/noise pred | 信息控制 |
| E8 | E4 with H=1/3/6 | horizon 敏感性 |
| E9 | E4 with uncertainty penalty | 风险 |
| E10 | E4 at CAV penetration 0.5 | 混合交通 |
| E11 | E4 on Dublin/1km | 泛化（非必需） |
| E12 | E2 + PBRS only | 隔离 shaping 贡献 |

主实验场景：1×1（快速迭代）+ 1×6（主结果）；3 seeds（42/43/44），150 iterations，相同 PPO 超参。Dublin/1km 仅在时间允许时做 1 seed pilot。

---

## 5. 小创新点（4 个，写进论文但不必单独成章）

1. **Two-branch 策略**：当前状态分支 + 预测状态分支，解耦特征尺度；作为架构消融。
2. **PBRS 策略不变性**：给出 forecast-based potential 的定义与不变性证明（引用 Ng et al. 1999），并用实验验证。
3. **分位数/CVaR 风险接口**：把预测不确定性转成可执行的安全惩罚；在需求突变下评估。
4. **反事实数据采集协议**：SUMO 状态分叉/同种子重放，生成动作条件配对样本；作为数据层贡献。
5. （工程）**可复现评估协议**：独立评估、固定种子、persistence baseline、统计检验；作为实验章的一部分。

---

## 6. 主张–证据矩阵（写作时逐条填）

| Claim | 证据来源 | 状态 |
|---|---|---|
| C1 GA-ACP 6 s skill 比 persistence 高 ≥15%，比 iTransformer 高 ≥5% | P1–P3 | 待做 |
| C2 动作条件提升反事实排序准确率 | P5 | 待做 |
| C3 GA-ACP + lookahead 比 CoTV 降延误 ≥10% | E3/E4 | 待做 |
| C4 收益非网络容量：real vs zero/shuffled 显著 | E1/E7 | 待做 |
| C5 风险惩罚在需求突变下降 TTC 冲突，效率损失 <5% | E9 | 待做 |
| C6 PBRS 加速收敛且不改变最优策略 | E5/E12 + 理论 | 待做 |
| C7 混合渗透率 0.5 下仍优于 baseline | E10 | 待做 |

> 论文只写有证据的 claim；负结果写进“讨论/局限”，不要硬拗。

---

## 7. 章节大纲

1. **绪论**：背景、问题、RQ、贡献、组织结构。
2. **相关理论与研究现状**：交通流预测（iTransformer/GNN/概率/基础模型）、MARL 信号控制（CoTV/图 RL/世界模型/安全 RL）、动作条件预测与 decision-focused learning、PBRS。
3. **GA-ACP 预测模型**：问题定义、图构建、动作条件、分位数、训练、离线实验（P1–P6）。
4. **PFCC 协同控制**：框架、lookahead、PBRS、风险惩罚、训练、闭环实验（E0–E12）。
5. **实验设计与结果分析**：协议、主结果、消融、鲁棒性、计算开销、案例研究。
6. **总结与展望**：贡献、局限、未来（decision-focused、基础模型、LLM 协调）。

---

## 8. 排期

### 8.0 总窗口：12 周（用户 2026-12-07 确认）

- **W1–W8**：实验 + **初稿**（按 8 周冲刺版执行）。
- **W9–W12**：补实验、完善论文、图表/答辩准备（1 个月）。
- 如果初稿提前完成，W9–W12 用于补 seeds、Dublin/混合渗透率、统计稳健性。

### 8.1 8 周冲刺版（默认）

| 周 | 目标 | 交付物 | Gate |
|---|---|---|---|
| W1 | P0 修复 + 基线可信化 | 3 个单测通过；CoTV 1×1/1×6 3 seeds；FixedTime 评估；`results/leaderboard.csv` | G0 |
| W2 | GA-ACP v1（图+动作+分位数） | 新数据集 + ckpt + P1–P3 离线结果 | G1 |
| W3 | GA-ACP 消融 + 集成 CoTV | E0/E1/E2/E3（1×1，3 seeds）；第 3 章初稿 | G2 |
| W4 | PFCC v1（lookahead + PBRS） | E4/E5/E12（1×1，3 seeds）；第 4 章初稿 | G3 |
| W5 | 1×6 主实验 | E0/E2/E3/E4（1×6，3 seeds）；E7 控制实验 | — |
| W6 | 消融 + 鲁棒性 + 统计 | E8/E9/E10；统计检验/图；第 5 章 | G4 |
| W7 | 论文整合 | 全文初稿；内部评审；补缺实验 | — |
| W8 | 初稿完成 | 初稿、图表、复现包 | — |
| W9–W12 | 完善（1 个月） | 补 seeds/场景/统计；终稿、PPT、答辩 | — |

**关键**：W1 不完成，不进入模型开发；W3 若 oracle 都无正向信号，立即切换到“预测+风险”故事，不硬做 lookahead。

### 8.2 4 周保底版（若时间只剩 1 个月）

- W1：P0 + baseline（1×1/1×6 各 3 seeds）。
- W2：GA-ACP（图+动作）离线；集成 E2/E3（1×1 3 seeds）。
- W3：PFCC-lite（PBRS + 简单 lookahead）；E4/E5（1×1 3 seeds）；1×6 各 1 seed pilot。
- W4：写作 + 1×6 补 2 seeds（如算力允许）。
- 论文主张降级：主结果 1×1 + 1×6 pilot；Dublin/混合渗透率进“局限”。

### 8.3 4 个月扩展版

- 5 seeds；补 PressLight/GLOSA/FlowCAV（Ray 2.9 迁移）；Dublin/1km；混合渗透率 0.25/0.5/0.75；online predictor vs frozen；decision-focused 小规模验证；可冲一区期刊。

---

## 9. Go / No-Go Gates

| Gate | 时间 | 通过标准 | 不通过怎么办 |
|---|---|---|---|
| **G0 管线可信** | W1 末 | 标签窗口正确、ckpt strict 加载、3 seeds baseline 可复现、评估独立 | 停止模型工作，继续修 |
| **G1 预测有效** | W2 末 | 6 s skill ≥15% vs persistence；≥5% vs iTransformer；训练/验证曲线正常 | 简化模型；检查特征/数据；必要时只做图或只做动作条件 |
| **G2 预测可用** | W3 末 | frozen 预测 concat 不劣于 CoTV 5% 以上；oracle 有正向信号 | 放弃 lookahead 主线，转“预测+风险/评估”故事 |
| **G3 控制有效** | W4 末 | 1×1 上延误或 TTC 至少一项显著改善（3 seeds） | 保留 concat+PBRS；lookahead 作为负结果分析 |
| **G4 主结果成立** | W6 末 | 1×6 上方向一致；消融支持 claim | 论文范围收缩到 1×1 + 1×6 pilot，强化分析章 |

---

## 10. 风险与 Fallback

| 风险 | 概率 | Fallback |
|---|---|---|
| 动作条件数据覆盖不足 | 高 | 只用记录动作；反事实只在小子集评估；把“数据协议”写成贡献 |
| 图结构无增益 | 中 | 图作为消融；主模型 = iTransformer + 动作条件 + 分位数 |
| Lookahead 不稳定/太慢 | 中 | 降级为 PBRS + 风险惩罚；lookahead 只做 k=2、H=3 |
| 1×6 训练太慢 | 高 | 主结果 1×1；1×6 只做 3 seeds × 3 条件 |
| 预测提升但控制不提升 | 中 | 论文重心转向“预测–控制关系分析 + 可信评估”，仍可毕业 |
| 文献引用未核实 | 中 | 所有引用走 `/paper-read`；未核实不进论文 |

---

## 11. 对“iTransformer + GNN 能否跟进主流”的判断

- **能作为载体，不能作为唯一卖点**。iTransformer 是 ICLR 2024 的主流工作，到 2026 年已是强 baseline；纯“iTransformer + GNN”容易被看成组合创新。
- 2025–2026 的前沿主线是：时空基础模型/跨场景泛化、LLM/VLM 决策、世界模型/决策聚焦、安全与不确定性、效率。硕士论文不必追 LLM（算力/复现风险高），但应占住 **“动作条件世界模型 + 前瞻决策 + 风险”** 这条与 CoTV 天然契合的线。
- 论文的差异化一句话：**别人预测未来，我们预测“动作之后的未来”，并让这个预测在闭环里可验证、可约束、可解释。**
