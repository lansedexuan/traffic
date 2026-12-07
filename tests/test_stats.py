"""Unit test for paired evaluation statistics."""
from scripts.stats import paired_stats


def test_paired_stats_aligns_seeds_and_direction():
    a = {1001: {"delay_paper": 10.0}, 1002: {"delay_paper": 12.0},
         1003: {"delay_paper": 14.0}}
    b = {1001: {"delay_paper": 9.0}, 1002: {"delay_paper": 11.0},
         1003: {"delay_paper": 13.0}}
    r = paired_stats(a, b, "delay_paper", n_boot=200)
    assert r["n"] == 3
    assert r["mean_diff"] == -1.0
    assert r["relative_pct"] < 0
    assert r["better"] == 3 and r["worse"] == 0
    assert r["ci95_low"] <= -1.0 <= r["ci95_high"]
