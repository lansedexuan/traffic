"""Tests for the tolerant SUMO output parsing used by scripts/evaluate.py.

SUMO keeps tripinfo/ssm files open while the process is alive, so the closing
root tag may be missing when we parse. The parser must still extract complete
per-vehicle entries.
"""
from pathlib import Path

from scripts.evaluate import count_ttc_conflicts, parse_queue, parse_tripinfo


TRIPINFO = """<?xml version="1.0" encoding="UTF-8"?>
<tripinfos>
  <tripinfo id="v0" depart="0" arrival="10" duration="10" routeLength="100"
            timeLoss="2" waitingTime="1" departDelay="0.5"><emissions fuel_abs="1000" CO2_abs="2500"/></tripinfo>
  <tripinfo id="v1" depart="0" arrival="20" duration="20" routeLength="200"
            timeLoss="4" waitingTime="3" departDelay="1.5"><emissions fuel_abs="2000" CO2_abs="5000"/></tripinfo>
</tripinfos>
"""


def test_parse_tripinfo_complete(tmp_path: Path):
    path = tmp_path / "tripinfo.xml"
    path.write_text(TRIPINFO, encoding="utf-8")
    out = parse_tripinfo(path)
    assert out["n"] == 2
    assert out["att"] == 15.0
    assert out["delay"] == 3.0
    # paper-style delay: duration - routeLength/15
    # (10-100/15 + 20-200/15)/2 = 5.0
    assert out["delay_paper"] == 5.0
    # fuel: 3000 ml over 300 m -> 1000 L/100km? 3000/(300/100)=1000
    assert out["fuel_l100km"] == 1000.0
    assert out["co2_g_per_km"] == 7500 / 300
    assert out["awt"] == 2.0
    assert out["depart_delay"] == 1.0


def test_parse_tripinfo_missing_closing_tag(tmp_path: Path):
    path = tmp_path / "tripinfo_truncated.xml"
    text = TRIPINFO.replace("</tripinfos>", "")
    path.write_text(text, encoding="utf-8")
    out = parse_tripinfo(path)
    assert out["n"] == 2
    assert out["att"] == 15.0


def test_count_ttc_from_partial_ssm(tmp_path: Path):
    path = tmp_path / "ssm.xml"
    path.write_text(
        """<SSMLog>
        <conflict ego="v0"><TTCSpan values="NA 1.5 5.0"/></conflict>
        <conflict ego="v1"><TTCSpan values="2.9 10.0"/></conflict>
        """,
        encoding="utf-8",
    )
    # 1.5 + 2.9 are <= 3.0
    assert count_ttc_conflicts(path, threshold=3.0) == 2
    assert count_ttc_conflicts(path, threshold=6.0) == 3


def test_parse_queue_metrics(tmp_path: Path):
    path = tmp_path / "queue.xml"
    path.write_text(
        """<queue-export>
        <step time="0">
          <lanes>
            <lane id="a" queueing_time="2.0" queueing_length="1.0"
                  queueing_length_experimental="4.0"/>
            <lane id="b" queueing_time="4.0" queueing_length="3.0"
                  queueing_length_experimental="8.0"/>
          </lanes>
        </step>
        </queue-export>""",
        encoding="utf-8",
    )
    out = parse_queue(path)
    assert out["aql_m"] == 2.0
    assert out["aql_m_exp"] == 6.0
    assert out["aql_m_zero_incl"] == 2.0
    assert out["aql_m_exp_zero_incl"] == 6.0
    assert out["queue_time_mean"] == 3.0


def test_parse_queue_zero_includes_empty_timesteps(tmp_path: Path):
    path = tmp_path / "queue_empty_step.xml"
    path.write_text(
        """<queue-export>
        <data timestep="0">
          <lanes>
            <lane id="a" queueing_time="2.0" queueing_length="1.0"
                  queueing_length_experimental="4.0"/>
            <lane id="b" queueing_time="4.0" queueing_length="3.0"
                  queueing_length_experimental="8.0"/>
          </lanes>
        </data>
        <data timestep="1"><lanes/></data>
        </queue-export>""",
        encoding="utf-8",
    )
    out = parse_queue(path)
    assert out["aql_m"] == 2.0            # conditional mean
    assert out["aql_m_zero_incl"] == 1.0  # (1+3)/(2 steps * 2 lanes)
    assert out["aql_m_exp_zero_incl"] == 3.0
    assert out["queue_lanes"] == 2
    assert out["queue_timesteps"] == 2
