"""Unit test for the collector's compact action vector."""
import numpy as np

from evaluation.its_offline_predictor import _action_vector


def test_action_vector_layout():
    actions = {
        "center0": 1,
        "center1": 0,
        "cav0": np.array([0.5], dtype=np.float32),
        "cav1": np.array([-0.5], dtype=np.float32),
    }
    vec = _action_vector(actions, ["center0", "center1"], {"center0", "center1"})
    np.testing.assert_array_equal(vec, np.array([1.0, 0.0, 0.0], np.float32))


def test_action_vector_no_cav():
    actions = {"center0": 0}
    vec = _action_vector(actions, ["center0"], {"center0"})
    np.testing.assert_array_equal(vec, np.array([0.0, 0.0], np.float32))
