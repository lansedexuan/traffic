"""Parity tests: offline collector and runtime feature extraction must agree.

The collector (evaluation/its_offline_predictor.py) and runtime
(cotvts.control.features) used to be separate implementations; drift caused
silent layout mismatches.  These tests pin the contract.
"""
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cotvts.control.features import (
    build_tl_edge_map as runtime_edge_map,
    get_real_features as runtime_features,
)

ROOT = Path(__file__).resolve().parents[1]
mod = SourceFileLoader(
    "its_offline_predictor_parity",
    str(ROOT / "evaluation" / "its_offline_predictor.py"),
).load_module()


class _Network:
    def get_edge_list(self):
        return ["e0", "e1"]

    def edge_length(self, edge):
        return 100.0


class _Vehicle:
    def get_ids_by_edge(self, edge):
        return []

    def get_position(self, vid):
        return 0.0

    def get_speed(self, vid):
        return 0.0


class _TL:
    def get_state(self, aid):
        return "GrGr"

    def get_phase(self, aid):
        return 3


class _Env:
    num_observed = 1
    num_local_edges = 1

    def __init__(self):
        self.mapping_inc = {"tl0": ["e0", "e1"]}
        self.k = SimpleNamespace(
            network=_Network(), vehicle=_Vehicle(), traffic_light=_TL(),
        )


def test_edge_map_parity():
    env = _Env()
    a = runtime_edge_map(env, ["tl0"])
    b = mod._build_tl_edge_map(env, ["tl0"])
    assert a == b


def test_features_parity_single_and_multi_observed():
    env = _Env()
    edge_map = {"tl0": ["e0"]}
    for num_observed in (1, 4):
        a = runtime_features(
            env, ["tl0"], edge_map, 1, c_per_agent=5,
            num_observed=num_observed,
        )
        b = mod.get_real_features(
            env, ["tl0"], edge_map, 1, c_per_agent=5,
            num_observed=num_observed,
        )
        np.testing.assert_allclose(a, b, rtol=0, atol=0)
