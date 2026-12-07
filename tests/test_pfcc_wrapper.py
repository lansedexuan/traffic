"""PFCCWrapper smoke test with a fake SUMO-like env and fake runtime."""
from types import SimpleNamespace

import numpy as np

from cotvts.control.pfcc_wrapper import PFCCWrapper


class _FakeRuntime:
    def __init__(self):
        self.config = SimpleNamespace(
            n_tl=1, c_per_tl=4, horizon=3, n_actions=2,
            quantiles=(0.1, 0.5, 0.9),
        )

    def predict(self, x, actions):
        b = x.shape[0]
        return (
            np.zeros((b, 3, 4), dtype=np.float32),
            np.zeros((b, 3, 4, 3), dtype=np.float32),
        )

    def queue_indices(self):
        return [2]

    def congestion_potential_per_tl(self, x, actions, horizon_weights=None):
        return np.zeros((x.shape[0], 1), dtype=np.float32)


class _FakeNetwork:
    node_mapping = [("center0", ["e0"])]

    def __init__(self):
        self._edges = ["e0"]

    def get_edge_list(self):
        return list(self._edges)

    def edge_length(self, edge):
        return 100.0


class _FakeKernel:
    def __init__(self):
        self.network = _FakeNetwork()
        self.vehicle = self
        self.traffic_light = SimpleNamespace(get_ids=lambda: ["center0"])

    def get_ids_by_edge(self, edge):
        return []


class _FakeEnv:
    num_observed = 1
    num_local_edges = 1

    def __init__(self):
        self.k = _FakeKernel()
        self.mapping_inc = {"center0": ["e0"]}
        self.last_actions = None

    def reset(self, **kwargs):
        return {"center0": np.zeros(1, np.float32)}, {}

    def step(self, action):
        self.last_actions = dict(action)
        obs = {"center0": np.zeros(1, np.float32)}
        return obs, {"center0": 1.0}, {"center0": False}, \
            {"center0": False}, {}


def test_wrapper_uses_lookahead_and_returns_five_tuple():
    env = _FakeEnv()
    w = PFCCWrapper(env, runtime=_FakeRuntime(), lookahead=True, history_len=4)
    out = w.reset()
    assert isinstance(out, tuple)
    ret = w.step({"center0": 0})
    assert len(ret) == 5
    assert env.last_actions["center0"] in (0, 1)
    assert ret[1]["center0"] == 1.0  # zero potential -> zero shaping


def test_wrapper_can_disable_pbrs():
    env = _FakeEnv()
    w = PFCCWrapper(env, runtime=_FakeRuntime(), lookahead=False,
                    pbrs=False, history_len=4)
    w.reset()
    ret = w.step({"center0": 0})
    assert ret[1]["center0"] == 1.0


def test_wrapper_can_disable_lookahead():
    env = _FakeEnv()
    w = PFCCWrapper(env, runtime=_FakeRuntime(), lookahead=False, history_len=4)
    w.reset()
    w.step({"center0": 1})
    assert env.last_actions["center0"] == 1
