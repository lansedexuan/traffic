# manifests/ — 数据与 checkpoint 版本清单

大文件不入 git；每个数据集/checkpoint 一个 JSON，记录可复现信息。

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

目录：`manifests/datasets/`、`manifests/checkpoints/`。

生成命令（示例）：

```bash
sha256sum data/processed/CoTV_1x6grid_ds_v2.npz
```
