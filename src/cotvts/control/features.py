"""SUMO feature extraction shared by PFCC inference/collection code.

Kept independent of Flow imports so it can be unit-tested with a small fake
environment.  The layout matches the offline collector:
per TL agent, for each incoming edge ``[density, speed, queue, dist]``.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def resolve_tl_ids(env, obs) -> list[str]:
    tl_ids = []
    try:
        tl_ids = [
            str(t) for t in env.k.traffic_light.get_ids()
            if str(t) in obs
        ]
    except Exception:
        tl_ids = []
    if not tl_ids:
        tl_ids = sorted([str(k) for k in obs if "center" in str(k)])
    if not tl_ids:
        tl_ids = sorted([str(k) for k in obs if "." not in str(k)])
    if not tl_ids:
        tl_ids = sorted([str(k) for k in obs])
    return tl_ids


def build_tl_edge_map(env, tl_ids: Sequence[str]) -> dict:
    mapping = getattr(env, "mapping_inc", None)
    if isinstance(mapping, dict):
        raw = mapping
    else:
        nm = getattr(env.network, "node_mapping", None)
        if isinstance(nm, dict):
            raw = nm
        elif isinstance(nm, (list, tuple)) and len(nm) > 0 and all(
            isinstance(x, (list, tuple)) and len(x) == 2 for x in nm
        ):
            raw = {k: v for k, v in nm}
        elif isinstance(nm, (list, tuple)) and len(nm) == 4 and isinstance(nm[0], dict):
            raw = nm[0]
        else:
            raise RuntimeError(
                "Cannot interpret env.network.node_mapping for TL edge mapping; "
                "expected grid list, SumoNetwork 4-tuple, or dict."
            )

    try:
        edge_set = set(env.k.network.get_edge_list())
    except Exception:
        edge_set = set()

    def _normalize_edge(name):
        name = str(name)
        if not edge_set or name in edge_set:
            return name
        candidate = name.rsplit("_", 1)[0]
        return candidate if candidate in edge_set else name

    edge_map = {}
    for tl in tl_ids:
        edges = raw.get(tl, raw.get(str(tl), []))
        edge_map[str(tl)] = [_normalize_edge(e) for e in edges]

    if not any(edge_map.values()):
        raise RuntimeError(
            f"TL edge map is empty for tl_ids={tl_ids}; check network.node_mapping."
        )
    return edge_map


def get_real_features(
    env,
    tl_ids: Sequence[str],
    edge_map: dict,
    num_local_edges: int,
    c_per_agent: Optional[int] = None,
    num_observed: Optional[int] = None,
    queue_thresh_m: float = 10.0,
) -> np.ndarray:
    c_pa = int(c_per_agent or 4 * num_local_edges)
    n_edges = int(num_local_edges)
    if c_pa < 4 * n_edges:
        raise RuntimeError(
            f"c_per_agent={c_pa} < 4*num_local_edges={4 * n_edges}"
        )
    m_obs = int(num_observed if num_observed is not None
                else getattr(env, "num_observed", 1))

    out = []
    for aid in tl_ids:
        in_edges = edge_map.get(str(aid), [])[:n_edges]
        lane_feats = []
        for edge in in_edges:
            try:
                vehs = env.k.vehicle.get_ids_by_edge(edge)
            except Exception:
                vehs = []
            try:
                edge_len = float(env.k.network.edge_length(edge))
            except Exception:
                edge_len = 0.0

            dens = float(len(vehs))
            vehs_sorted = sorted(
                vehs,
                key=lambda vid: env.k.vehicle.get_position(vid),
                reverse=True,
            )[:m_obs]

            if vehs_sorted:
                sp = float(np.mean([
                    env.k.vehicle.get_speed(vid) for vid in vehs_sorted
                ]))
            else:
                sp = 0.0

            if vehs_sorted and edge_len > 1e-6:
                dists = [
                    edge_len - env.k.vehicle.get_position(vid)
                    for vid in vehs_sorted
                ]
                dist_mean = float(np.mean(dists))
                queue_len = float(
                    (np.asarray(dists) < queue_thresh_m).sum()
                )
            else:
                dist_mean = edge_len if edge_len > 0 else 0.0
                queue_len = 0.0
            lane_feats.append((dens, sp, queue_len, dist_mean))

        while len(lane_feats) < n_edges:
            lane_feats.append((0.0, 0.0, 0.0, 0.0))

        tl_vec = []
        for feats in lane_feats:
            tl_vec += list(feats)
        if len(tl_vec) < c_pa:
            tl_vec += [0.0] * (c_pa - len(tl_vec))
        out.append(np.asarray(tl_vec[:c_pa], dtype=np.float32))

    return np.concatenate(out, axis=0).astype(np.float32)
