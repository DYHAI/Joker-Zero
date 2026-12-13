"""Tests for the curriculum-aware training dashboard reader."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
SERVER_PATH = ROOT / "scripts" / "training_dashboard" / "server.py"
DASHBOARD_STATIC = ROOT / "scripts" / "training_dashboard" / "static"


def _load_dashboard_server() -> ModuleType:
    spec = importlib.util.spec_from_file_location("training_dashboard_server", SERVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_curriculum(run_dir: Path) -> None:
    run_dir.mkdir(parents=True)
    config = {
        "decisions_per_update": 40_000,
        "total_budget": 30_000_000,
        "stages": [
            {"name": "white", "total_steps": 10_000_000},
            {"name": "red", "total_steps": 20_000_000},
            {"name": "green", "total_steps": 30_000_000},
        ],
    }
    (run_dir / "curriculum_config.json").write_text(json.dumps(config), encoding="utf-8")


def _write_stage(run_dir: Path, name: str, rows: list[dict]) -> None:
    stage_dir = run_dir / "stages" / name
    stage_dir.mkdir(parents=True)
    (stage_dir / "metrics.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_snapshot_keeps_global_history_and_uses_stage_local_progress(tmp_path: Path) -> None:
    server = _load_dashboard_server()
    run_dir = tmp_path / "run"
    _write_curriculum(run_dir)
    _write_stage(
        run_dir,
        "01-white",
        [
            {"update": 1, "step": 40_000, "train_mean_ante": 1.0},
            {"update": 250, "step": 10_000_000, "train_mean_ante": 4.0},
        ],
    )
    _write_stage(
        run_dir,
        "02-red",
        [
            {
                "update": 1,
                "step": 10_040_000,
                "train_mean_ante": 3.8,
                "train_win_rate": 0.01,
                "train_mean_rounds": 10.0,
                "train_mean_final_score": 123_456.0,
                "train_max_score_observed": 250_000.0,
                "token_active_mean": 44.5,
                "token_active_p95": 63.0,
                "token_active_max": 70.0,
                "token_bucket_mean": 62.0,
                "token_bucket_max": 80.0,
            }
        ],
    )

    snapshot = server.TrainingReader(run_dir).snapshot()

    assert snapshot["stage"]["index"] == 2
    assert snapshot["stage"]["step"] == 40_000
    assert snapshot["stage"]["target_step"] == 10_000_000
    assert snapshot["stage"]["cumulative_target_step"] == 20_000_000
    assert snapshot["stage"]["progress_pct"] == 0.4
    assert snapshot["training"]["step"] == 10_040_000
    assert snapshot["training"]["update"] == 251
    assert snapshot["training"]["stage_update"] == 1
    assert snapshot["training"]["token_active_mean"] == 44.5
    assert snapshot["training"]["token_bucket_max"] == 80.0
    assert snapshot["training"]["max_score"] == 250_000.0
    assert snapshot["training"]["final_score"] == 123_456.0
    assert snapshot["history"][-1]["token_bucket_mean"] == 62.0
    assert snapshot["history"][-1]["max_score"] == 250_000.0
    assert snapshot["history"][-1]["final_score"] == 123_456.0
    assert [row["step"] for row in snapshot["history"]] == [
        40_000,
        10_000_000,
        10_040_000,
    ]
    assert [row["stage_label"] for row in snapshot["history"]] == ["White", "White", "Red"]
    assert snapshot["stage_spans"] == [
        {
            "index": 1,
            "name": "white",
            "label": "White",
            "start_step": 0.0,
            "end_step": 10_000_000.0,
            "budget": 10_000_000.0,
            "started": True,
            "current": False,
        },
        {
            "index": 2,
            "name": "red",
            "label": "Red",
            "start_step": 10_000_000.0,
            "end_step": 20_000_000.0,
            "budget": 10_000_000.0,
            "started": True,
            "current": True,
        },
    ]


def test_snapshot_switches_atomically_to_empty_new_stage(tmp_path: Path) -> None:
    server = _load_dashboard_server()
    run_dir = tmp_path / "run"
    _write_curriculum(run_dir)
    _write_stage(
        run_dir,
        "01-white",
        [{"update": 250, "step": 10_000_000, "train_mean_ante": 4.0}],
    )
    _write_stage(run_dir, "02-red", [])

    snapshot = server.TrainingReader(run_dir).snapshot()

    assert snapshot["stage"]["index"] == 2
    assert snapshot["stage"]["step"] == 0
    assert snapshot["stage"]["target_step"] == 10_000_000
    assert snapshot["stage"]["progress_pct"] == 0
    assert snapshot["training"]["step"] == 10_000_000
    assert snapshot["training"]["update"] == 250
    assert [row["stage_label"] for row in snapshot["history"]] == ["White"]


def test_snapshot_reloads_curriculum_budget_after_file_update(tmp_path: Path) -> None:
    server = _load_dashboard_server()
    run_dir = tmp_path / "run"
    _write_curriculum(run_dir)
    _write_stage(
        run_dir,
        "01-white",
        [{"update": 250, "step": 10_000_000, "train_mean_ante": 4.0}],
    )
    reader = server.TrainingReader(run_dir)
    assert reader.snapshot()["training"]["total_target"] == 30_000_000

    config_path = run_dir / "curriculum_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["total_budget"] = 60_000_000
    config_path.write_text(json.dumps(config), encoding="utf-8")

    snapshot = reader.snapshot()
    assert snapshot["training"]["total_target"] == 60_000_000
    assert snapshot["training"]["progress_pct"] == pytest.approx(100.0 / 6.0)


def test_dashboard_static_includes_realtime_token_chart() -> None:
    html = (DASHBOARD_STATIC / "index.html").read_text(encoding="utf-8")
    javascript = (DASHBOARD_STATIC / "app.js").read_text(encoding="utf-8")
    stylesheet = (DASHBOARD_STATIC / "style.css").read_text(encoding="utf-8")
    assert 'id="tokenChart"' in html
    assert 'id="tokenChartValue"' in html
    assert 'id="maxScoreChart"' in html
    assert 'id="maxScoreValue"' in html
    assert 'id="finalScoreChart"' in html
    assert 'id="finalScoreValue"' in html
    assert 'class="chart-legend"' in html
    assert "token_active_mean" in javascript
    assert "token_bucket_max" in javascript
    assert "secondarySeries" in javascript
    assert "max_score" in javascript
    assert "final_score" in javascript
    assert "function filteredSeries" in javascript
    assert "FILTER_ALPHA = 0.08" in javascript
    assert "filteredSeries(anteSeries)" in javascript
    assert "filteredSeries(winSeries)" in javascript
    assert "filteredSeries(rndSeries)" in javascript
    assert "filteredSeries(maxScoreSeries)" in javascript
    assert "secondaryFilteredSeries" in javascript
    assert "EMA 滤波" in html
    assert "实线：EMA 滤波" in html
    assert ".line-chart .filtered-line" in stylesheet
    assert "stroke-dasharray: 5 5" in stylesheet
