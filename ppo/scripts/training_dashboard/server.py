#!/usr/bin/env python3
"""Live browser dashboard for Joker-Zero curriculum runs."""

from __future__ import annotations

import argparse
import http.server
import json
import math
import os
import re
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

STATIC_DIR = Path(__file__).resolve().parent / "static"
PARAM_RE = re.compile(r"\((?P<count>[\d,]+)\s+params\)")
STAGE_RE = re.compile(r"^(?P<index>\d+)-(?P<name>[a-z0-9_-]+)$")
MAX_HISTORY_POINTS = 1_200


def finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for raw in handle:
                line = raw.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    except OSError:
        return []
    return rows


def _parse_jsonl_bytes(data: bytes) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in data.splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


class MetricsStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        # (inode, size, mtime_ns, rows, consumed_byte_offset)
        self._cache: dict[
            Path, tuple[int, int, int, list[dict[str, Any]], int]
        ] = {}

    def read(self, path: Path) -> list[dict[str, Any]]:
        try:
            stat = path.stat()
        except OSError:
            return []
        with self._lock:
            cached = self._cache.get(path)
            if cached is not None:
                inode, size, mtime_ns, rows, offset = cached
                if (inode, size, mtime_ns) == (stat.st_ino, stat.st_size, stat.st_mtime_ns):
                    return rows
                if (
                    inode == stat.st_ino
                    and stat.st_size > size
                    and stat.st_mtime_ns >= mtime_ns
                ):
                    try:
                        with path.open("rb") as handle:
                            handle.seek(offset)
                            appended = handle.read(stat.st_size - offset)
                    except OSError:
                        return rows
                    complete = appended.rfind(b"\n") + 1
                    if complete > 0:
                        rows.extend(_parse_jsonl_bytes(appended[:complete]))
                        offset += complete
                    self._cache[path] = (
                        stat.st_ino,
                        stat.st_size,
                        stat.st_mtime_ns,
                        rows,
                        offset,
                    )
                    return rows

            rows = read_jsonl(path)
            offset = stat.st_size
            self._cache[path] = (
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                rows,
                offset,
            )
            return rows


def _downsample_history(
    rows: list[dict[str, Any]], max_points: int = MAX_HISTORY_POINTS
) -> list[dict[str, Any]]:
    """Keep stage/evaluation/peak milestones and uniformly sample the rest."""
    if len(rows) <= max_points:
        return rows

    mandatory: set[int] = {0, len(rows) - 1}
    groups: dict[int, list[int]] = {}
    for index, row in enumerate(rows):
        stage_index = int(row.get("stage_index") or 0)
        groups.setdefault(stage_index, []).append(index)
        if any(
            finite_float(row.get(key)) is not None
            for key in ("eval_ante", "eval_win_rate", "eval_rounds")
        ):
            mandatory.add(index)

    running_max = float("-inf")
    for index, row in enumerate(rows):
        observed = finite_float(row.get("max_score_observed"))
        if observed is not None and observed > running_max:
            running_max = observed
            mandatory.add(index)

    for indices in groups.values():
        mandatory.add(indices[0])
        mandatory.add(indices[-1])

    mandatory = set(sorted(mandatory)[:max_points])
    remaining = max(0, max_points - len(mandatory))
    available_by_stage = {
        stage_index: [index for index in indices if index not in mandatory]
        for stage_index, indices in groups.items()
    }
    total_available = sum(len(indices) for indices in available_by_stage.values())
    selected = set(mandatory)

    if remaining > 0 and total_available > 0:
        allocations: list[tuple[int, int]] = []
        for stage_index, indices in available_by_stage.items():
            allocation = int(remaining * len(indices) / total_available)
            allocations.append((stage_index, allocation))

        for stage_index, allocation in allocations:
            indices = available_by_stage[stage_index]
            if not indices or allocation <= 0:
                continue
            if allocation == 1:
                selected.add(indices[len(indices) // 2])
                continue
            for slot in range(allocation):
                position = round(slot * (len(indices) - 1) / (allocation - 1))
                selected.add(indices[position])

    return [rows[index] for index in sorted(selected)[:max_points]]


class TrainingReader:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir.resolve()
        self.curriculum_path = self.run_dir / "curriculum_config.json"
        self.curriculum: dict[str, Any] = {}
        self._curriculum_signature: tuple[int, int] | None = None
        self._curriculum_lock = threading.Lock()
        self._parameter_count_cache: int | None = None
        self.store = MetricsStore()

    def _refresh_curriculum(self) -> dict[str, Any]:
        try:
            stat = self.curriculum_path.stat()
            signature = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            signature = None
        with self._curriculum_lock:
            if signature != self._curriculum_signature:
                self.curriculum = read_json(self.curriculum_path)
                self._curriculum_signature = signature
            return self.curriculum

    def _stage_rows(self) -> list[dict[str, Any]]:
        stages_root = self.run_dir / "stages"
        if not stages_root.is_dir():
            return []
        configured = self._refresh_curriculum().get("stages", [])
        configured = configured if isinstance(configured, list) else []
        stages: list[dict[str, Any]] = []
        for stage_dir in sorted(stages_root.iterdir()):
            if not stage_dir.is_dir():
                continue
            match = STAGE_RE.match(stage_dir.name)
            if match is None:
                continue
            index = int(match.group("index"))
            stage_name = match.group("name")
            metrics_path = stage_dir / "metrics.jsonl"
            rows = self.store.read(metrics_path)
            stage_cfg = read_json(stage_dir / "config.json")
            config_row = (
                configured[index - 1]
                if index - 1 < len(configured) and isinstance(configured[index - 1], dict)
                else {}
            )
            target = finite_float(config_row.get("total_steps"))
            if target is None:
                target = finite_float(stage_cfg.get("total_steps"))
            latest = rows[-1] if rows else {}
            latest_step = finite_float(latest.get("step"))
            try:
                updated_at = metrics_path.stat().st_mtime
            except OSError:
                updated_at = stage_dir.stat().st_mtime
            stages.append(
                {
                    "index": index,
                    "name": stage_name,
                    "label": stage_name.replace("_", " ").title(),
                    "dir": stage_dir,
                    "rows": rows,
                    "latest": latest,
                    "latest_step": latest_step,
                    "target": target,
                    "updated_at": updated_at,
                    "config": stage_cfg,
                }
            )
        return stages

    def _parameter_count(self) -> int | None:
        if self._parameter_count_cache is not None:
            return self._parameter_count_cache
        log_path = self.run_dir.parent / f"{self.run_dir.name}.log"
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        match = PARAM_RE.search(text)
        if match is None:
            return None
        try:
            self._parameter_count_cache = int(match.group("count").replace(",", ""))
            return self._parameter_count_cache
        except ValueError:
            return None

    def snapshot(self) -> dict[str, Any]:
        curriculum = self._refresh_curriculum()
        stages = self._stage_rows()
        if not stages:
            return {
                "run": self.run_dir.name,
                "status": "waiting",
                "error": "no stage metrics found",
            }

        ordered_stages = sorted(stages, key=lambda item: item["index"])
        progress_origin = finite_float(curriculum.get("progress_start_step")) or 0.0
        previous_target = progress_origin
        for candidate in ordered_stages:
            configured_target = finite_float(candidate["target"])
            stage_end = (
                configured_target
                if configured_target is not None and configured_target >= previous_target
                else previous_target
            )
            candidate["stage_start"] = previous_target
            candidate["stage_end"] = stage_end
            candidate["stage_budget"] = max(0.0, stage_end - previous_target)
            previous_target = stage_end

        # Curriculum stages are sequential, so the highest stage directory is current. This
        # avoids briefly falling back to a recently updated prior stage during transitions.
        stage = ordered_stages[-1]
        previous_target = float(stage["stage_start"])
        target = float(stage["stage_end"])
        stage_budget = float(stage["stage_budget"])

        rows = stage["rows"]
        latest = rows[-1] if rows else {}
        latest_step = finite_float(latest.get("step"))
        if latest_step is None:
            latest_step = stage["latest_step"]
        global_step = latest_step or previous_target
        display_step = max(0.0, global_step - progress_origin)
        total_target = finite_float(curriculum.get("total_budget"))
        progress_target = finite_float(curriculum.get("progress_target_step"))
        if progress_target is not None:
            total_target = max(0.0, progress_target - progress_origin)
        elif total_target is None:
            total_target = max(0.0, target - progress_origin)
        completion_step = (
            progress_target
            if progress_target is not None
            else total_target + progress_origin
            if total_target is not None
            else None
        )
        decisions_per_update = finite_float(curriculum.get("decisions_per_update"))
        global_update = (
            math.floor(display_step / decisions_per_update)
            if display_step is not None
            and decisions_per_update is not None
            and decisions_per_update > 0
            else None
        )

        recent_sps = [
            value
            for row in rows[-8:]
            if (value := finite_float(row.get("sps"))) is not None and value > 0
        ]
        mean_sps = sum(recent_sps) / len(recent_sps) if recent_sps else None
        now = time.time()
        status = "live" if now - stage["updated_at"] <= 180.0 else "stale"
        if completion_step is not None and global_step >= completion_step:
            status = "complete"

        model_experiment = read_json(stage["dir"] / "model_experiment.json")
        model_config = model_experiment.get("model_config", {})
        if not isinstance(model_config, dict):
            model_config = {}
        n_layers = finite_float(model_config.get("n_layers"))
        model_class = str(model_experiment.get("model_class") or "")
        model_name = (
            "Joker-Zero-Flash-Inf"
            if model_class == "JokerZeroFlashInfNet"
            else "Joker-Zero-Flash"
            if model_class == "JokerZeroFlashNet"
            else "Joker-Zero"
        )

        history = []
        for candidate in ordered_stages:
            stage_start = float(candidate["stage_start"])
            for row in candidate["rows"]:
                step = finite_float(row.get("step"))
                if step is None:
                    continue
                history.append(
                    {
                        "step": step,
                        "stage_step": max(0.0, step - stage_start),
                        "stage_index": candidate["index"],
                        "stage_name": candidate["name"],
                        "stage_label": candidate["label"],
                        "update": finite_float(row.get("update")),
                        "ante": finite_float(row.get("train_mean_ante")),
                        "win_rate": finite_float(row.get("train_win_rate")),
                        "rounds": finite_float(row.get("train_mean_rounds")),
                        "final_score": finite_float(row.get("train_mean_final_score")),
                        "max_score_observed": finite_float(
                            row.get("train_max_score_observed")
                        ),
                        "token_active_mean": finite_float(row.get("token_active_mean")),
                        "token_active_max": finite_float(row.get("token_active_max")),
                        "token_bucket_mean": finite_float(row.get("token_bucket_mean")),
                        "token_bucket_max": finite_float(row.get("token_bucket_max")),
                        "token_required_bucket_max": finite_float(
                            row.get("token_required_bucket_max")
                        ),
                        "eval_ante": finite_float(row.get("eval_mean_ante")),
                        "eval_win_rate": finite_float(row.get("eval_win_rate")),
                        "eval_rounds": finite_float(row.get("eval_mean_rounds")),
                    }
                )
        history.sort(key=lambda row: (row["step"], row["stage_index"], row["update"] or 0))
        running_max_score = 0.0
        for row in history:
            observed = row.get("max_score_observed")
            if observed is not None:
                running_max_score = max(running_max_score, observed)
            row["max_score"] = running_max_score
        history_total_points = len(history)
        history = _downsample_history(history)
        if progress_origin > 0.0:
            for row in history:
                row["absolute_step"] = row["step"]
                row["step"] = max(0.0, row["step"] - progress_origin)

        stage_spans = [
            {
                "index": candidate["index"],
                "name": candidate["name"],
                "label": candidate["label"],
                "start_step": max(0.0, candidate["stage_start"] - progress_origin),
                "end_step": max(0.0, candidate["stage_end"] - progress_origin),
                "budget": candidate["stage_budget"],
                "started": bool(candidate["rows"]),
                "current": candidate["index"] == stage["index"],
            }
            for candidate in ordered_stages
        ]

        return {
            "run": self.run_dir.name,
            "status": status,
            "updated_at": stage["updated_at"],
            "stage": {
                "index": stage["index"],
                "name": stage["name"],
                "label": stage["label"],
                "step": global_step - previous_target if global_step is not None else None,
                "start_step": max(0.0, previous_target - progress_origin),
                "target_step": stage_budget,
                "cumulative_target_step": max(0.0, target - progress_origin),
                "progress_pct": (
                    100.0 * (global_step - previous_target) / stage_budget
                    if global_step is not None
                    and stage_budget > 0
                    else None
                ),
            },
            "training": {
                "step": display_step,
                "total_target": total_target,
                "progress_pct": (
                    100.0 * display_step / total_target
                    if display_step is not None and total_target and total_target > 0
                    else None
                ),
                "update": global_update,
                "stage_update": finite_float(latest.get("update")),
                "sps": finite_float(latest.get("sps")),
                "steps_per_minute": mean_sps * 60.0 if mean_sps is not None else None,
                "ante": finite_float(latest.get("train_mean_ante")),
                "win_rate": finite_float(latest.get("train_win_rate")),
                "rounds": finite_float(latest.get("train_mean_rounds")),
                "final_score": finite_float(latest.get("train_mean_final_score")),
                "max_score": running_max_score,
                "kl": finite_float(latest.get("approx_kl")),
                "token_active_mean": finite_float(latest.get("token_active_mean")),
                "token_active_p95": finite_float(latest.get("token_active_p95")),
                "token_active_max": finite_float(latest.get("token_active_max")),
                "token_bucket_mean": finite_float(latest.get("token_bucket_mean")),
                "token_bucket_max": finite_float(latest.get("token_bucket_max")),
                "token_required_bucket_max": finite_float(
                    latest.get("token_required_bucket_max")
                ),
            },
            "model": {
                "parameters": self._parameter_count(),
                "layers": int(n_layers) if n_layers is not None else None,
                "name": model_name,
            },
            "stage_spans": stage_spans,
            "history_total_points": history_total_points,
            "history_returned_points": len(history),
            "history": history,
        }


def _read_proc_cpu() -> tuple[int, int] | None:
    try:
        parts = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0].split()[1:]
        values = [int(part) for part in parts]
    except (OSError, ValueError, IndexError):
        return None
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return sum(values), idle


def _read_energy(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _read_cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "CPU"


class ResourceSampler:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir.resolve()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._lock = threading.Lock()
        self._snapshot: dict[str, Any] = {
            "gpu": None,
            "cpu": {
                "name": _read_cpu_name(),
                "utilization_pct": None,
                "trainer_process_pct": None,
                "power_w": None,
                "logical_cores": os.cpu_count(),
            },
            "timestamp": time.time(),
        }
        self._previous_cpu: tuple[float, int, int] | None = None
        self._previous_energy: tuple[float, int] | None = None
        self._energy_path = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
        self._energy_range_path = Path("/sys/class/powercap/intel-rapl:0/max_energy_range_uj")
        self._trainer_pid: int | None = None
        self._next_pid_scan = 0.0

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._snapshot))

    def _loop(self) -> None:
        while not self._stop.wait(1.0):
            self._refresh()

    def _find_trainer_pid(self) -> int | None:
        if self._trainer_pid is not None:
            try:
                os.kill(self._trainer_pid, 0)
                return self._trainer_pid
            except OSError:
                self._trainer_pid = None
        now = time.monotonic()
        if now < self._next_pid_scan:
            return None
        self._next_pid_scan = now + 10.0
        needle = self.run_dir.name
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                argv = [
                    part.decode("utf-8", errors="replace")
                    for part in (entry / "cmdline").read_bytes().split(b"\0")
                    if part
                ]
            except OSError:
                continue
            if not argv or "python" not in Path(argv[0]).name:
                continue
            curriculum_runner = any(
                arg in {
                    "prnt.Six_Tranformer_Rep.curriculum",
                    "prnt.Joker_Zero_Flash.curriculum",
                    "prnt.Joker_Zero_Flash_Inf.curriculum",
                    "prnt.Joker_Zero_Flash_Inf.blue_curriculum",
                }
                for arg in argv
            )
            if any(needle in arg for arg in argv) and curriculum_runner:
                self._trainer_pid = int(entry.name)
                return self._trainer_pid
        return None

    def _read_trainer_ticks(self) -> tuple[int, int] | None:
        pid = self._find_trainer_pid()
        if pid is None:
            return None
        try:
            raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            tail = raw.rsplit(")", 1)[1].split()
            return int(tail[11]), int(tail[12])
        except (OSError, ValueError, IndexError):
            self._trainer_pid = None
            return None

    @staticmethod
    def _parse_gpu_number(raw: str) -> float | None:
        try:
            value = float(raw)
        except ValueError:
            return None
        return value if math.isfinite(value) else None

    def _query_gpu(self) -> dict[str, Any] | None:
        command = [
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        line = completed.stdout.strip().splitlines()[0] if completed.stdout.strip() else ""
        parts = [part.strip() for part in line.split(",")]
        if completed.returncode != 0 or len(parts) < 7:
            return None
        memory_used = self._parse_gpu_number(parts[2])
        memory_total = self._parse_gpu_number(parts[3])
        return {
            "name": parts[0],
            "utilization_pct": self._parse_gpu_number(parts[1]),
            "memory_used_mb": memory_used,
            "memory_total_mb": memory_total,
            "memory_pct": (
                100.0 * memory_used / memory_total
                if memory_used is not None and memory_total and memory_total > 0
                else None
            ),
            "power_w": self._parse_gpu_number(parts[4]),
            "power_limit_w": self._parse_gpu_number(parts[5]),
            "temperature_c": self._parse_gpu_number(parts[6]),
        }

    def _refresh(self) -> None:
        now = time.monotonic()
        cpu = self._snapshot.get("cpu", {})

        proc_cpu = _read_proc_cpu()
        if proc_cpu is not None:
            if self._previous_cpu is not None:
                prev_time, prev_total, prev_idle = self._previous_cpu
                elapsed = max(now - prev_time, 1e-9)
                total_delta = proc_cpu[0] - prev_total
                idle_delta = proc_cpu[1] - prev_idle
                cpu["utilization_pct"] = max(
                    0.0,
                    min(100.0, 100.0 * (total_delta - idle_delta) / max(total_delta, 1)),
                )
                trainer_ticks = self._read_trainer_ticks()
                if trainer_ticks is not None:
                    ticks = sum(trainer_ticks)
                    previous_ticks = getattr(self, "_previous_trainer_ticks", None)
                    if previous_ticks is not None:
                        cpu["trainer_process_pct"] = max(
                            0.0,
                            100.0
                            * (ticks - previous_ticks)
                            / (os.sysconf("SC_CLK_TCK") * elapsed),
                        )
                    self._previous_trainer_ticks = ticks
            self._previous_cpu = (now, proc_cpu[0], proc_cpu[1])

        energy = _read_energy(self._energy_path)
        if energy is not None:
            if self._previous_energy is not None:
                previous_time, previous_energy = self._previous_energy
                delta = energy - previous_energy
                max_energy = _read_energy(self._energy_range_path)
                if delta < 0 and max_energy is not None:
                    delta += max_energy
                elapsed = max(now - previous_time, 1e-9)
                cpu["power_w"] = max(0.0, delta / 1_000_000.0 / elapsed)
            self._previous_energy = (now, energy)

        cpu["name"] = cpu.get("name") or _read_cpu_name()
        cpu["logical_cores"] = os.cpu_count()
        gpu = self._query_gpu()
        with self._lock:
            self._snapshot = {
                "gpu": gpu,
                "cpu": cpu,
                "timestamp": time.time(),
            }


class DashboardServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        reader: TrainingReader,
        resources: ResourceSampler,
    ) -> None:
        self.reader = reader
        self.resources = resources
        super().__init__(address, DashboardHandler)


class DashboardHandler(http.server.BaseHTTPRequestHandler):
    server: DashboardServer

    def do_GET(self) -> None:  # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        if path == "/api/training":
            payload = self.server.reader.snapshot()
            payload["system"] = self.server.resources.snapshot()
            self._send_json(payload)
            return
        if path == "/api/health":
            self._send_json({"ok": True, "timestamp": time.time()})
            return
        if path in ("/", "/index.html"):
            self._send_static("index.html")
            return
        if path.startswith("/static/"):
            name = urllib.parse.unquote(path.removeprefix("/static/"))
            self._send_static(name)
            return
        self._send_json({"error": "not found"}, status=404)

    def _send_static(self, name: str) -> None:
        relative = Path(name)
        if (
            not name
            or relative.is_absolute()
            or ".." in relative.parts
            or any(part.startswith(".") for part in relative.parts)
        ):
            self._send_json({"error": "invalid path"}, status=400)
            return
        static_root = STATIC_DIR.resolve()
        path = (static_root / relative).resolve()
        if not path.is_relative_to(static_root) or not path.is_file():
            self._send_json({"error": "not found"}, status=404)
            return
        content_type = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".svg": "image/svg+xml",
            ".woff2": "font/woff2",
        }.get(path.suffix, "application/octet-stream")
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: Any, *, status: int = 200) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("runs/Six_Tranformer_Rep-v7-20261210"),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8772)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"run directory does not exist: {run_dir}")
    reader = TrainingReader(run_dir)
    resources = ResourceSampler(run_dir)
    resources.start()
    server = DashboardServer((args.host, args.port), reader, resources)
    display_host = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    print(
        f"Training dashboard: http://{display_host}:{args.port} (run={run_dir})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        resources.stop()
        server.server_close()


if __name__ == "__main__":
    main()
