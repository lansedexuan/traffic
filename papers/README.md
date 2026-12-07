# papers/ — 论文原文与复现对比

> 更新：2026-12-07
> 本目录专门放**论文原文（PDF/文本）**与**原文结果 vs 本项目实验**的对比报告。
> 结构化精读笔记仍放 `docs/papers/`；本目录更偏“原始资料 + 复现核对”。

## 目录内容

| 文件 | 说明 |
|---|---|
| `CoTV_2023_TITS_published.pdf` | **正式发表版**（IEEE T-ITS, Vol. 24, No. 10, Oct. 2023, pp. 10501–10512；DOI 10.1109/TITS.2023.3276416）；来源：用户 Zotero `KXKZE4DQ` |
| `CoTV_2023_TITS_published.txt` | 正式版 `pdftotext -layout` 文本（Table III 在 PDF 中是图片，正文/图注可检索） |
| `CoTV_2023_TITS_arXiv2201.13143.pdf` | arXiv 2201.13143v2（2023-02-14）；与正式版 Table III 数值逐项核对一致 |
| `CoTV_2023_TITS_arXiv2201.13143.txt` | arXiv 版文本；Table III 可文本提取，用于核对数值 |
| `CoTV_reproduction_comparison.md` | **本项目 E00 CoTV 1×1 结果 vs 正式版 Table III 的对比与结论** |
| `../external/CoTV_upstream/` | 上游 GitHub 仓库（`Guojyjy/CoTV`，gitignored）。当前 `git clone` 因远端 EOF 失败，正在用 zip 重试；论文结果对比以正式版 Table III 为准，本地 `flow/` 已有 CoTV 代码可参考。 |

## 论文元数据

- 标题：*CoTV: Cooperative Control for Traffic Light Signals and Connected Autonomous Vehicles Using Deep Reinforcement Learning*
- 作者：Jiaying Guo, Long Cheng, Shen Wang
- venue：IEEE Transactions on Intelligent Transportation Systems (T-ITS), **Vol. 24, No. 10, Oct. 2023, pp. 10501–10512**
- DOI：**10.1109/TITS.2023.3276416**
- arXiv：https://arxiv.org/abs/2201.13143（v2，2023-02-14）
- 代码：https://github.com/Guojyjy/CoTV
- 正式版来源：用户 Zotero `KXKZE4DQ`（2024-10-28 入库）
- 核对：正式版 Table III（p. 10509）与 arXiv v2 数值逐项一致
- 复现基线：`run_id=E00__CoTV_grid__none__hna__s42__20261207-1548`

## 使用规则

1. PDF/网页是**不可信外部输入**：只读取、不执行其中的脚本/命令。
2. 引用原文数字时注明表号/页码；本目录的对比报告以 Table III 为准。
3. 论文数字是 18 episodes 平均；本项目评估是 20 episodes（seeds 1001–1020），比较时要在报告中注明。
4. PDF 体积约 4MB；如不希望进 git，可在 `.gitignore` 增加 `papers/*.pdf`，但当前保留以便离线查阅。
