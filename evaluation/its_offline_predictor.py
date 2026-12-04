#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
独立的 iTransformer 离线采集 / 训练 / 评估脚本

  1) collect：从 CoTV/SUMO 环境滚动采样 (X,Y) 序列窗口
  2) train  ：用 ITransformer + RevIN 做监督训练，保存 ckpt
  3) eval   ：在离线数据上评估预测误差，输出类似 getResults 的日志，并写 csv

"""

import os
import glob
import time
import argparse
from collections import deque
from importlib.machinery import SourceFileLoader

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ========= 按你的工程实际路径改一下这里的 import =========
# iTransformer.py 在 flow/flow/envs/multiagent/iTransformer.py，
# python 包导入路径一般是 flow.envs.multiagent.iTransformer
from flow.envs.multiagent.iTransformer import ITransformer, RevIN
from flow.utils.registry import make_create_env


# =========================================================
# 工程根目录 & flow_params 加载
# =========================================================

def _proj_root():
    """
    在工程的 evaluation/ 目录下：
        <proj_root>/
          flow/
          evaluation/
            its_offline_predictor.py
    """
    here = os.path.abspath(__file__)
    return os.path.dirname(os.path.dirname(here))


def _load_flow_params_from_any(exp: str):
    """
    不依赖包导入:
    - exp 是点号路径: flow.examples.exp_configs.rl.multiagent.CoTV_grid
    - exp 是裸名: CoTV_grid
    - exp 直接是某个 xxx.py
    返回模块中的 flow_params
    """
    root = _proj_root()

    # 1) 用户直接给了 .py
    if exp.endswith(".py"):
        exp_file = exp if os.path.isabs(exp) else os.path.join(root, exp)
        if not os.path.isfile(exp_file):
            raise FileNotFoundError(f"exp file not found: {exp_file}")
        mod = SourceFileLoader(os.path.splitext(os.path.basename(exp_file))[0], exp_file).load_module()
        fp = getattr(mod, "flow_params", None)
        if fp is None:
            raise RuntimeError(f"'flow_params' not found in {exp_file}")
        return fp

    # 2) 点号路径 → 文件路径
    if "." in exp:
        rel_path = exp.replace(".", "/") + ".py"
        exp_file = os.path.join(root, rel_path)
        if os.path.isfile(exp_file):
            mod = SourceFileLoader(os.path.splitext(os.path.basename(exp_file))[0], exp_file).load_module()
            fp = getattr(mod, "flow_params", None)
            if fp is None:
                raise RuntimeError(f"'flow_params' not found in {exp_file}")
            return fp
        # 失败则降级到裸名搜索

    # 3) 裸名搜索
    patt = os.path.join(root, "**", f"{exp}.py")
    matches = glob.glob(patt, recursive=True)
    if not matches:
        raise FileNotFoundError(f"Cannot locate '{exp}.py' under project: {root}")
    exp_file = matches[0]
    mod = SourceFileLoader(os.path.splitext(os.path.basename(exp_file))[0], exp_file).load_module()
    fp = getattr(mod, "flow_params", None)
    if fp is None:
        raise RuntimeError(f"'flow_params' not found in {exp_file}")
    return fp


# =========================================================
# 特征提取：对齐你 wrapper 里的 _get_real_features
# =========================================================

def get_real_features(env, tl_ids, node_mapping, queue_thresh_m: float = 10.0) -> np.ndarray:
    """
    从 SUMO 环境中直接取 16 维真实物理特征（每个 TL）：
        dens: 车辆数
        speed: m/s
        queue: 排队车数（剩余距离 < queue_thresh_m）
        dist: 剩余距离均值（米）
    返回：
        feat: shape = (len(tl_ids) * C_pa,)
        其中 C_pa = 4 * num_local_edges
    """
    L = env.num_local_edges     # 每个 TL 的进口道数
    M = env.num_observed        # 每个进口道最多观察的车辆数

    out = []

    for aid in tl_ids:
        tl_id_num = int(aid.split("center")[1])
        in_edges = node_mapping[tl_id_num][1][:L]

        lane_feats = []

        for edge in in_edges:
            vehs = env.k.vehicle.get_ids_by_edge(edge)
            edge_len = env.k.network.edge_length(edge)

            # dens: 直接用车数
            veh_count = len(vehs)
            dens = float(veh_count)

            # 最近 M 辆
            vehs_sorted = sorted(
                vehs,
                key=lambda vid: env.k.vehicle.get_position(vid)
            )[:M]

            # speed: m/s
            if len(vehs_sorted) > 0:
                speeds = [env.k.vehicle.get_speed(vid) for vid in vehs_sorted]
                sp = float(np.mean(speeds))
            else:
                sp = 0.0

            # 剩余距离 + 排队车数
            if len(vehs_sorted) > 0 and edge_len > 1e-6:
                dists = [edge_len - env.k.vehicle.get_position(vid) for vid in vehs_sorted]
                if len(dists) > 0:
                    dist_mean = float(np.mean(dists))
                    flags = (np.array(dists) < queue_thresh_m).astype(np.float32)
                    queue_len = float(flags.sum())
                else:
                    dist_mean = edge_len
                    queue_len = 0.0
            else:
                dist_mean = edge_len if edge_len > 0 else 0.0
                queue_len = 0.0

            lane_feats.append((dens, sp, queue_len, dist_mean))

        # 按 dens 排序
        lane_feats.sort(key=lambda x: x[0], reverse=True)

        tl_vec = []
        for (dens, sp, q, dist) in lane_feats:
            tl_vec += [dens, sp, q, dist]

        out.append(np.array(tl_vec, dtype=np.float32))

    feat = np.concatenate(out, axis=0).astype(np.float32)
    return feat


# =========================================================
# 1) 采集 (X,Y) 窗口（collect）
# =========================================================

def collect_windows_real(exp_config: str, episodes: int, L: int, H: int,
                         out_path: str, skip: int = 1):
    """
    用真实物理特征采集 (X,Y)：
    - X:(N, L, C_total)
    - Y:(N, H, C_total)
    C_total = (#TL * C_pa)，其中 C_pa = 4 * num_local_edges
    """
    flow_params = _load_flow_params_from_any(exp_config)
    print("[collect] make_create_env ...", time.strftime("%H:%M:%S"))
    create_env, _ = make_create_env(params=flow_params, version=0)
    print("[collect] creating env ...", time.strftime("%H:%M:%S"))
    t0 = time.time()
    env = create_env()
    print(f"[collect] env created in {time.time() - t0:.2f}s")

    X_list, Y_list = [], []

    for ep in range(episodes):
        print(f"[collect] episode {ep+1}/{episodes}")
        ret = env.reset()
        obs = ret[0] if isinstance(ret, tuple) else ret

        # TL agent 列表：优先 "center"
        cand = [aid for aid in obs.keys() if "center" in aid]
        tl_ids = sorted(cand) if cand else sorted([aid for aid in obs.keys() if "." not in aid])
        if len(tl_ids) == 0:
            tl_ids = sorted(list(obs.keys()))
        A = len(tl_ids)

        node_mapping = getattr(env.network, "node_mapping", None)
        if node_mapping is None:
            raise RuntimeError("env.network.node_mapping is None, 请检查 CoTV 场景网络构建")

        # reset 时刻的真实特征
        feat0 = get_real_features(env, tl_ids, node_mapping)   # (A * C_pa,)
        C_total = feat0.shape[0]
        C_pa = C_total // A

        # 历史缓存
        per_agent_hist = {aid: deque(maxlen=L) for aid in tl_ids}
        # 预填 L 帧
        for idx, aid in enumerate(tl_ids):
            v0 = feat0[idx * C_pa:(idx + 1) * C_pa]
            for _ in range(L):
                per_agent_hist[aid].append(v0.copy())

        fut_q = deque(maxlen=H)
        done_all = False
        step_cnt = 0
        max_inner_iters = int(getattr(env, "horizon", 720) * 2 // max(1, skip))

        while not done_all and step_cnt < max_inner_iters:
            step_cnt += 1

            # 当前帧的真实特征（t 时刻）
            feat_t = get_real_features(env, tl_ids, node_mapping)
            for idx, aid in enumerate(tl_ids):
                v = feat_t[idx * C_pa:(idx + 1) * C_pa]
                per_agent_hist[aid].append(v)

            # 随机动作推进 skip 步
            if hasattr(env.action_space, "spaces"):
                actions = {}
                ctl_keys = set(env.action_space.spaces.keys())
                for k in (obs.keys() if isinstance(obs, dict) else []):
                    if k in ctl_keys:
                        actions[k] = env.action_space.spaces[k].sample()
                if not actions and ctl_keys:
                    any_k = next(iter(ctl_keys))
                    actions[any_k] = env.action_space.spaces[any_k].sample()
            else:
                a = env.action_space.sample()
                actions = {k: a for k in (obs.keys() if isinstance(obs, dict) else [])}

            obs_next = None
            done = None
            for _s in range(max(1, skip)):
                step_ret = env.step(actions)
                if len(step_ret) == 4:
                    obs_next, _, done, _ = step_ret
                elif len(step_ret) == 5:
                    obs_next, _, terminated, truncated, _ = step_ret
                    if isinstance(terminated, dict):
                        done = {
                            k: bool(terminated.get(k, False) or truncated.get(k, False))
                            for k in terminated.keys()
                        }
                    else:
                        done = bool(terminated or truncated)
                else:
                    raise RuntimeError(f"Unexpected step() return length: {len(step_ret)}")
                if (isinstance(done, dict) and any(done.values())) or (not isinstance(done, dict) and done):
                    break

            done_all = all(done.values()) if isinstance(done, dict) else bool(done)

            # skip 后的未来特征 frame (t+skip 时刻)
            feat_fut = get_real_features(env, tl_ids, node_mapping)
            fut_q.append(feat_fut.copy())

            # 满足窗口长度 & 未来长度 → 产出一个样本
            if all(len(per_agent_hist[aid]) == L for aid in tl_ids) and len(fut_q) == H:
                frames = []
                for t_idx in range(L):
                    row = [per_agent_hist[aid][t_idx] for aid in tl_ids]
                    frames.append(np.concatenate(row, axis=0))
                X = np.stack(frames, axis=0)          # (L, C_total)
                Y = np.stack(list(fut_q), axis=0)     # (H, C_total)
                X_list.append(X.astype(np.float32))
                Y_list.append(Y.astype(np.float32))

            obs = obs_next

    env.close()

    if len(X_list) == 0:
        raise RuntimeError("No samples collected. Check env/episodes/L/H/skip.")

    dirn = os.path.dirname(out_path)
    if dirn:
        os.makedirs(dirn, exist_ok=True)

    X_arr = np.stack(X_list, axis=0)  # (N, L, C_total)
    Y_arr = np.stack(Y_list, axis=0)  # (N, H, C_total)
    np.savez_compressed(out_path, X=X_arr, Y=Y_arr,
                        L=L, H=H, C=X_arr.shape[-1],
                        C_per_agent=X_arr.shape[-1] // A)
    print(f"\n✅ [collect_real done] X:{X_arr.shape} Y:{Y_arr.shape} saved -> {out_path}")


# =========================================================
# 2) 监督训练（train）
# =========================================================

class _SeqDataset(Dataset):
    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.X = torch.from_numpy(X)  # (N, L, C)
        self.Y = torch.from_numpy(Y)  # (N, H, C)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return self.X[i], self.Y[i]


def train_predictor_real(data_path: str, ckpt_path: str,
                         d_model=128, heads=8, layers=4, dropout=0.1,
                         epochs=10, bs=64, lr=1e-3, wd=1e-4, seed=42,
                         device: str = None):
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    D = np.load(data_path)
    X, Y = D["X"], D["Y"]  # (N, L, C_total), (N, H, C_total)
    L = int(D["L"]); H = int(D["H"]); C_total = int(D["C"])
    C_pa = int(D["C_per_agent"]) if "C_per_agent" in D.files else None

    print(f"[train] dataset: X={X.shape}, Y={Y.shape}, L={L}, H={H}, C_total={C_total}, C_pa={C_pa}")

    ds = _SeqDataset(X, Y)
    dl = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True)

    net = ITransformer(
        input_dim=C_total,
        past_len=L,
        pred_horizon=H,
        d_model=d_model,
        n_heads=heads,
        num_layers=layers,
        dropout=dropout,
    ).to(device)

    revin = RevIN(C_total).to(device)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    crit = nn.L1Loss()

    net.train()
    for ep in range(1, epochs + 1):
        tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)

            x_norm = revin(xb, 'norm')
            y_norm = net(x_norm)              # (B, H, C)
            y_pred = revin(y_norm, 'denorm')  # (B, H, C)

            loss = crit(y_pred, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

            tot += loss.item() * xb.size(0)

        print(f"[train] ep{ep:02d} loss={tot/len(ds):.6f}")

    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save(
        {
            "net_state": net.state_dict(),
            "revin_state": revin.state_dict(),
            "meta": dict(
                C=C_total,
                L=L,
                H=H,
                d_model=d_model,
                heads=heads,
                layers=layers,
                dropout=dropout,
                C_per_agent=C_pa,
            ),
        },
        ckpt_path,
    )
    print(f"[train] saved -> {ckpt_path}")


# =========================================================
# 3) 离线评估（eval）
# =========================================================

def eval_predictor_real(data_path: str, ckpt_path: str,
                        scen: str, output_offline_dir: str = "output_offline",
                        bs: int = 256, device: str = None):
    """
    在离线数据上评估预测效果：
    - 打印整体 MAE / RMSE / MAPE
    - 打印 [density, speed, queue, dist] 四类变量 MAE / RMSE / bias
    - 日志写到: output_offline/<scen>/loss_data/
    """
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    D = np.load(data_path)
    X, Y = D["X"], D["Y"]
    L = int(D["L"]); H = int(D["H"]); C_total = int(D["C"])
    C_pa = int(D["C_per_agent"]) if "C_per_agent" in D.files else None

    ds = _SeqDataset(X, Y)
    dl = DataLoader(ds, batch_size=bs, shuffle=False)

    ckpt = torch.load(ckpt_path, map_location=device)
    meta = ckpt.get("meta", {})
    C_meta = int(meta.get("C", C_total))
    L_meta = int(meta.get("L", L))
    H_meta = int(meta.get("H", H))
    d_model = int(meta.get("d_model", 128))
    heads = int(meta.get("heads", 8))
    layers = int(meta.get("layers", 4))
    dropout = float(meta.get("dropout", 0.1))

    assert C_meta == C_total, f"C mismatch: data={C_total}, ckpt={C_meta}"
    assert L_meta == L and H_meta == H, f"L/H mismatch: data={L,H}, ckpt={L_meta,H_meta}"

    net = ITransformer(
        input_dim=C_total,
        past_len=L,
        pred_horizon=H,
        d_model=d_model,
        n_heads=heads,
        num_layers=layers,
        dropout=dropout,
    ).to(device)
    net_state = ckpt.get("net_state", ckpt.get("model", {}))
    net.load_state_dict(net_state)
    net.eval()

    revin = RevIN(C_total).to(device)
    if "revin_state" in ckpt:
        revin.load_state_dict(ckpt["revin_state"])

    y_true_all = []
    y_pred_all = []

    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)

            x_norm = revin(xb, 'norm')
            y_norm = net(x_norm)
            y_pred = revin(y_norm, 'denorm')

            y_true_all.append(yb.cpu().numpy())
            y_pred_all.append(y_pred.cpu().numpy())

    y_true_all = np.concatenate(y_true_all, axis=0)  # (N,H,C)
    y_pred_all = np.concatenate(y_pred_all, axis=0)  # (N,H,C)

    err = y_pred_all - y_true_all
    abs_err = np.abs(err)
    sq_err = err ** 2

    # Overall
    per_sample_mae = abs_err.reshape(abs_err.shape[0], -1).mean(axis=1)
    L1_mean = per_sample_mae.mean()
    L1_std = per_sample_mae.std()

    mae_recalc = abs_err.mean()
    RMSE = np.sqrt(sq_err.mean())
    MAPE = (abs_err / (np.abs(y_true_all) + 1e-6)).mean() * 100.0
    y_true_mean = y_true_all.mean()
    y_pred_mean = y_pred_all.mean()

    # Per-variable: dens, speed, queue, dist
    assert C_total % 4 == 0, "C_total 必须是 4 的倍数，按 [dens,speed,queue,dist] 展开"
    yt_flat = y_true_all.reshape(-1, C_total)
    yp_flat = y_pred_all.reshape(-1, C_total)

    per_var_stats = []
    names = ["density", "speed", "queue", "dist"]
    for i, name in enumerate(names):
        idxs = np.arange(i, C_total, 4)
        true_v = yt_flat[:, idxs]
        pred_v = yp_flat[:, idxs]
        err_v = pred_v - true_v

        mae_v = np.abs(err_v).mean()
        per_sample_mae_v = np.abs(err_v).reshape(err_v.shape[0], -1).mean(axis=1)
        mae_v_std = per_sample_mae_v.std()
        rmse_v = np.sqrt((err_v ** 2).mean())
        true_mean_v = true_v.mean()
        pred_mean_v = pred_v.mean()
        bias_v = pred_mean_v - true_mean_v

        per_var_stats.append((name, mae_v, mae_v_std, rmse_v, true_mean_v, pred_mean_v, bias_v))

    # ===== 打印：风格对齐 getResults 的 streaming log =====
    print("\n=== iTransformer Offline Prediction (Dataset) ===")
    print(">>> Overall (all variables pooled together)")
    print(f"Samples:           {y_true_all.shape[0]}")
    print(f"L1 loss (mean):    {L1_mean:.6f} ± {L1_std:.6f}")
    print(f"MAE(mean from log):{L1_mean:.6f} ± {L1_std:.6f}")
    print(f"MAE(recalc):       {mae_recalc:.6f}")
    print(f"RMSE:              {RMSE:.6f}")
    print(f"MAPE:              {MAPE:.2f}%")
    print(f"y_true_mean={y_true_mean:.4f}, y_pred_mean={y_pred_mean:.4f}\n")

    print(">>> Per-variable metrics (pooled over time & lanes)")
    for (name, mae_v, mae_v_std, rmse_v, tm, pm, bias_v) in per_var_stats:
        print(f"{name}: MAE={mae_v:.6f}±{mae_v_std:.6f}, "
              f"RMSE_mean={rmse_v:.6f}, "
              f"true_mean={tm:.4f}, pred_mean={pm:.4f}, bias={bias_v:.6f}")

    # ===== 写 csv 到 output_offline/<scen>/loss_data/ =====
    from datetime import datetime
    scen_dir = os.path.join(output_offline_dir, scen, "loss_data")
    os.makedirs(scen_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")

    overall_csv = os.path.join(scen_dir, f"loss_metrics_offline_{ts}.csv")
    detail_csv = os.path.join(scen_dir, f"loss_detail_metrics_offline_{ts}.csv")

    with open(overall_csv, "w") as f:
        f.write("samples,L1_mean,L1_std,MAE_recalc,RMSE,MAPE,y_true_mean,y_pred_mean\n")
        f.write(f"{y_true_all.shape[0]},{L1_mean:.6f},{L1_std:.6f},"
                f"{mae_recalc:.6f},{RMSE:.6f},{MAPE:.6f},"
                f"{y_true_mean:.6f},{y_pred_mean:.6f}\n")

    with open(detail_csv, "w") as f:
        f.write("var,MAE,MAE_std,RMSE,true_mean,pred_mean,bias\n")
        for (name, mae_v, mae_v_std, rmse_v, tm, pm, bias_v) in per_var_stats:
            f.write(f"{name},{mae_v:.6f},{mae_v_std:.6f},"
                    f"{rmse_v:.6f},{tm:.6f},{pm:.6f},{bias_v:.6f}\n")

    print(f"[ITS][Eval] Overall metrics saved -> {overall_csv}")
    print(f"[ITS][Eval] Per-variable metrics saved -> {detail_csv}")


# =========================================================
# main：三个子命令 collect / train / eval
# =========================================================

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    # collect
    p_collect = sub.add_parser("collect")
    p_collect.add_argument("exp", type=str,
                           help="exp name, e.g., flow.examples.exp_configs.rl.multiagent.CoTV_grid / CoTV_1x1grid")
    p_collect.add_argument("--episodes", type=int, default=10)
    p_collect.add_argument("--L", type=int, default=24)
    p_collect.add_argument("--H", type=int, default=6)
    p_collect.add_argument("--skip", type=int, default=2)
    p_collect.add_argument("--out", type=str,
                           default="checkpoints/its_offline/CoTV_1x1grid_ds.npz")

    # train
    p_train = sub.add_parser("train")
    p_train.add_argument("--data", type=str, required=True)
    p_train.add_argument("--ckpt", type=str,
                         default="checkpoints/its_offline/CoTV_1x1grid.pt")
    p_train.add_argument("--epochs", type=int, default=20)
    p_train.add_argument("--bs", type=int, default=64)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--d_model", type=int, default=128)
    p_train.add_argument("--heads", type=int, default=8)
    p_train.add_argument("--layers", type=int, default=4)
    p_train.add_argument("--dropout", type=float, default=0.1)

    # eval
    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--data", type=str, required=True)
    p_eval.add_argument("--ckpt", type=str, required=True)
    p_eval.add_argument("--scen", type=str, required=True,
                        help="场景名，如 CoTV_1x1grid")
    p_eval.add_argument("--output_offline_dir", type=str,
                        default="output_offline")
    p_eval.add_argument("--bs", type=int, default=256)

    args = parser.parse_args()

    if args.cmd == "collect":
        collect_windows_real(
            args.exp, args.episodes, args.L, args.H,
            out_path=args.out, skip=args.skip
        )
    elif args.cmd == "train":
        train_predictor_real(
            args.data, args.ckpt,
            d_model=args.d_model, heads=args.heads, layers=args.layers,
            dropout=args.dropout, epochs=args.epochs,
            bs=args.bs, lr=args.lr
        )
    elif args.cmd == "eval":
        eval_predictor_real(
            args.data, args.ckpt,
            scen=args.scen,
            output_offline_dir=args.output_offline_dir,
            bs=args.bs
        )


if __name__ == "__main__":
    main()
