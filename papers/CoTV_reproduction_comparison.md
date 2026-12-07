# CoTV 原文结果 vs 本项目复现（1×1 grid）

> 更新：2026-12-07
> 论文：CoTV, **IEEE T-ITS, Vol. 24, No. 10, Oct. 2023, pp. 10501–10512；DOI 10.1109/TITS.2023.3276416**
> 正式版原文：`papers/CoTV_2023_TITS_published.pdf`（Table III 在 p.10509，PDF 中为图片）；文本：`papers/CoTV_2023_TITS_published.txt`
> arXiv 版：`papers/CoTV_2023_TITS_arXiv2201.13143.pdf` / `.txt`（Table III 数值与正式版逐项核对一致）
> 上游代码：GitHub `Guojyjy/CoTV`（`git clone` 因远端 EOF 失败，正在 zip 重试；结果对比以正式版 Table III 为准，本地 `flow/` 已有 CoTV 代码）
> 本项目 run：`E00__CoTV_grid__none__hna__s42__20261207-1548`

## 1. 原文 Table III（1×1 grid，100% CAV）

原文说明：所有数值为 **18 episodes 平均**；百分比相对 Baseline。数值来源：正式版 Table III（p.10509），并与 arXiv v2 文本逐项核对一致。

| Method | Travel time (s) | Delay (s) | Fuel (l/100km) | CO₂ (g/km) | TTC |
|---|---:|---:|---:|---:|---:|
| Baseline（fixed-time） | 59.67 | 18.76 | 9.29 | 216.05 | 354.00 |
| FlowCAV | 87.23 (+46.19%) | 46.32 (+146.91%) | 12.98 (+39.72%) | 302.02 (+39.79%) | 694.22 (+96.11%) |
| PressLight | 49.81 (-16.52%) | 8.90 (-52.56%) | 8.64 (-7.00%) | 201.00 (-6.97%) | 51.61 (-85.42%) |
| GLOSA | 50.95 (-14.61%) | 10.03 (-46.54%) | 8.65 (-6.89%) | 201.34 (-6.81%) | 65.83 (-81.40%) |
| **CoTV** | **48.42 (-18.85%)** | **7.50 (-60.02%)** | **8.44 (-9.15%)** | **196.42 (-9.09%)** | **30.11 (-91.49%)** |

## 2. 本项目 E00 CoTV 1×1 结果

- 训练：150 iterations，15 workers，1.62M env steps，11.44 min；`episode_reward_mean=-272.42`。
- 评估：`scripts/evaluate.py`，`explore=False`，20 episodes（seeds 1001–1020），逐 episode 独立 env。
- 评估摘要：`results/E00__CoTV_grid__none__hna__s42__20261207-1548/eval/eval_summary.json`

| 指标 | mean ± std |
|---|---:|
| Travel time (ATT) | **48.78 ± 0.42 s** |
| Delay（论文定义：duration − routeLength/v*） | **7.87 ± 0.42 s** |
| Delay（SUMO `timeLoss`，旧口径） | 5.48 ± 0.29 s |
| Fuel | **8.46 ± 0.12 l/100km** |
| CO₂ | **196.76 ± 2.88 g/km** |
| TTC<3s | **32.35 ± 6.70** |
| TTC<3s / veh-km | **0.753 ± 0.156** |
| 完成车辆 | 70.0 ± 0.0 |

## 3. 对比（本项目 seed42 vs 原文 CoTV）

| 指标 | 原文 CoTV | 本项目 | 差值（本项目−原文） | 原文 CoTV vs Baseline | 本项目 vs 原文 Baseline |
|---|---:|---:|---:|---:|---:|
| Travel time | 48.42 | 48.78 | **+0.36 s (+0.75%)** | -18.85% | **-18.25%** |
| Delay（论文定义） | 7.50 | 7.87 | **+0.37 s (+4.92%)** | -60.02% | **-58.06%** |
| Fuel | 8.44 | 8.46 | **+0.02 (+0.21%)** | -9.15% | **-8.96%** |
| CO₂ | 196.42 | 196.76 | **+0.34 (+0.17%)** | -9.09% | **-8.93%** |
| TTC<3s | 30.11 | 32.35 | **+2.24 (+7.44%)** | -91.49% | **-90.86%** |

**解读**：

- **五项指标全部接近原文 CoTV**：ATT +0.75%、Delay +4.92%、Fuel +0.21%、CO₂ +0.17%、TTC +7.44%。
- **相对 Baseline 的改善幅度也高度一致**：ATT -18.25% vs 原文 -18.85%；Delay -58.06% vs -60.02%；Fuel -8.96% vs -9.15%；CO₂ -8.93% vs -9.09%；TTC -90.86% vs -91.49%。这说明本项目的 CoTV 训练/评估管线已经复现了原文的主要结论方向。
- **Delay 口径是关键**：最初报告的 5.48 是 SUMO `timeLoss`；按论文定义 `duration − routeLength/v*`（v*=15）重算是 7.87 ± 0.42，与原文 7.50 只差 +4.92%。因此 **不应把 5.48 与原文 7.50 直接比较**。
- 原文是 18 episodes 平均；本项目是 20 episodes、固定 seeds；训练框架/网络不同（见第 4 节）。
- 因此：**ATT/Delay/Fuel/CO₂/TTC 都可以作为“复现成功”的强证据**；仍需 3 seeds 和 1×6 才能写“最终复现结论”。

## 4. 协议差异（写论文/答辩必须说明）

| 项 | 原文 | 本项目 |
|---|---|---|
| 训练框架 | TensorFlow PPO（上游 CoTV） | Torch PPO + Ray 2.9（迁移版） |
| 并行 episodes | 18 | 15 workers |
| 网络 | 上游配置 fcnet `[32,64,32]`（据仓库/分析文档） | fcnet `[64,64,64]` |
| 训练迭代 | 150 | 150 |
| 评估 episodes | 18（论文平均） | 20（seeds 1001–1020） |
| 评估策略 | 论文未说明 `explore` | `explore=False`，固定 seeds |
| SUMO | 论文版本未注明 | SUMO 1.10 |
| 场景 | 1×1 grid，70 车（Table I） | 1×1 grid，70 车（当前仓库 `CoTV_grid.py`） |
| Delay 定义 | travel time − ideal travel time | 同时报告：论文定义 `duration−routeLength/v*` 与 SUMO `timeLoss`；对比用前者 |

> 结论：这是“**迁移版 CoTV 的可信复现**”，不是逐位复刻；数字接近说明管线正确，但论文中应把差异写清楚。

## 5. 原文其他场景的 CoTV / Baseline（供后续 1×6/Dublin 对比）

| 场景 | Method | Travel time | Delay | Fuel | CO₂ | TTC |
|---|---|---:|---:|---:|---:|---:|
| 1×6 grid | Baseline | 89.99 | 33.13 | 9.54 | 221.97 | 1724.94 |
| 1×6 grid | **CoTV** | **65.56** | **8.70** | **7.27** | **169.19** | **68.28** |
| Dublin | Baseline | 59.33 | 29.17 | 10.98 | 255.53 | 1212.67 |
| Dublin | **CoTV** | **41.76** | **11.48** | **7.97** | **185.42** | **195.94** |

**下一步**：跑 E00 1×6 3 seeds，按同一评估协议对比 1×6 的 65.56 / 8.70 / 7.27 / 169.19 / 68.28；再决定是否需要 Dublin。

## 6. 待办

1. E00 1×1 seeds 43/44（运行中）→ 报告 3-seed mean±std。
2. E00 1×6 seeds 42/43/44 → 与原文 1×6 CoTV 对比。
3. FixedTime 20 episodes + cycle 86（原文 Baseline 的 40+3+40+3≈86s）→ 与原文 Baseline 59.67/18.76/9.29/216.05/354.00 对比。
4. 统一 delay 公式/自由流时间后，再决定是否报告 delay 的相对改善。
5. 把本文对比写入 `docs/02_LITERATURE.md` 的 CoTV 条目与论文第 5 章。
