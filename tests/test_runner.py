"""Unit tests for experiment-runner hygiene helpers."""
from pathlib import Path

from scripts.run_experiment import _archive_checkpoint, _unique_run_id


def test_unique_run_id_avoids_overwrite(tmp_path: Path):
    base = "E00__CoTV_grid__none__hna__s42__20261207-120000"
    (tmp_path / base).mkdir()
    assert _unique_run_id(base, tmp_path) == base + "-r2"
    (tmp_path / (base + "-r2")).mkdir()
    assert _unique_run_id(base, tmp_path) == base + "-r3"


def test_archive_checkpoint_copies_final_checkpoint(tmp_path: Path):
    trial = tmp_path / "trial"
    trial.mkdir()
    progress = trial / "progress.csv"
    progress.write_text("training_iteration\n1\n", encoding="utf-8")
    for idx in (0, 3):
        ck = trial / f"checkpoint_{idx:06d}"
        ck.mkdir()
        (ck / "state.txt").write_text(str(idx), encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    info = _archive_checkpoint(progress, run_dir)
    assert info is not None
    assert (run_dir / "checkpoint" / "state.txt").read_text() == "3"
    assert len(info["sha256"]) == 64
