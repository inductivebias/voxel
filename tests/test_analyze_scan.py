"""Unit tests for scripts/analyze_scan.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_scan as sa  # type: ignore[import-not-found]


def _make_scan(path: Path, expected: int = 25, dt_s: float = 0.01, **kw: Any) -> Path:
    z_step, spike_s, pos, d = kw.get("z_step", 1.0), kw.get("spike_s", 0.0), kw.get("pos", True), kw.get("d", 1.0)

    def pts(step_s: float) -> list[dict[str, Any]]:
        t = 0.0
        return [
            {"frame": i, "time_s": (t := t + (step_s + (spike_s if i in (1, expected - 1) else 0.0) if i else 0.0))}
            | ({"position": i * (z_step or 1.0) * d} if pos else {})
            for i in range(expected)
        ]

    frames = {"cam_a": pts(dt_s)} | ({"cam_b": pts(kw["dt2_s"])} if "dt2_s" in kw else {})
    if (pos5 := kw.get("pos5")) is not None:
        frames["cam_a"][5]["position"] = pos5
    plan = {"division": {"cycles": expected}} | ({"z_step": z_step} if z_step is not None else {})
    if "window" in kw:
        plan["window"] = kw["window"]
    mc = kw.get("counts", {k: len(v) for k, v in frames.items()})
    rb = {"marker_counts": mc, "worst_reversal": {"distance": kw["rev"]} if kw.get("rev") else None}
    rec = {"frames": frames, "violations": kw.get("violations", []), "warnings": kw.get("warnings", []), "readback": rb}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**plan, "recorded": rec} if kw.get("top") else {"plan": plan, "recorded": rec}))
    return path


def _run(path: Path, expected: int = 25, dt_s: float = 0.01, **kw: Any) -> dict[str, Any]:
    return sa.analyze_scan_file(_make_scan(path, expected, dt_s, **kw))


def _pick(d: dict[str, Any], *keys: str) -> list[Any]:
    return [d[k] for k in keys]


def _ap(d: dict[str, Any], *keys: str) -> Any:
    return pytest.approx([d[k] for k in keys])


def test_metrics_and_violations(tmp_path: Path) -> None:
    clean = _run(tmp_path / "scan.json", spike_s=0.004)
    assert clean["passed"] is True
    assert _pick(clean, "expected_frames", "recorded_frames", "dropped_frames", "extra_frames") == [25, 25, 0, 0]
    assert _pick(clean, "errors", "warnings") == [[], []]
    assert _ap(clean, "min_dt_ms", "max_dt_ms", "median_dt_ms", "p05_dt_ms", "dt_span_ms") == [10, 14, 10, 10, 4]
    assert clean["p95_dt_ms"] == pytest.approx(13.4, abs=0.5)
    assert clean["steady_state_dt_std_ms"] < clean["dt_std_ms"]
    assert _ap(clean, "steady_state_dt_std_ms", "max_spacing_error", "worst_reversal_distance") == [0, 0, 0]

    bad = _run(tmp_path / "bad/scan.json", counts={"cam_a": 27}, violations=["w", "err"], warnings=["w"], rev=0.25)
    assert _pick(bad, "passed", "extra_frames", "dropped_frames", "errors", "warnings") == [False, 2, 0, ["err"], ["w"]]
    assert bad["worst_reversal_distance"] == pytest.approx(0.25)

    drop = _run(tmp_path / "drop/scan.json", counts={"cam_a": 25, "cam_b": 22})
    assert _pick(drop, "passed", "recorded_frames", "dropped_frames") == [False, 22, 3]

    failed = _run(tmp_path / "scan_failure.json")
    assert _pick(failed, "passed", "errors", "dropped_frames", "extra_frames") == [False, [], 0, 0]


def test_multi_marker_window_and_reversals(tmp_path: Path) -> None:
    multi = _run(tmp_path / "scan.json", dt_s=0.01, dt2_s=0.015)
    assert _ap(multi, "min_dt_ms", "max_dt_ms", "median_dt_ms", "dt_span_ms", "dt_std_ms") == [10, 15, 12.5, 0, 0]

    no_pos = _run(tmp_path / "nopos/scan.json", 10, z_step=None, window=[10.0, 0.0], top=True, pos=False)
    assert no_pos["max_spacing_error"] is None

    neg = _run(tmp_path / "neg/scan.json", 10, z_step=None, window=[10.0, 0.0], top=True, d=-1.0, pos5=-3.2)
    assert _ap(neg, "worst_reversal_distance", "max_spacing_error") == [0.8, 1.8]

    pos = _run(tmp_path / "pos/scan.json", 10, z_step=1.0, rev=0.3, d=1.0, pos5=3.4)
    assert pos["worst_reversal_distance"] == pytest.approx(0.6)


def test_validation_errors(tmp_path: Path) -> None:
    (empty := tmp_path / "scan.json").write_text('{"plan":{"division":{"cycles":5}},"recorded":{"frames":{}}}')
    with pytest.raises(ValueError, match="No recorded frames"):
        sa.analyze_scan_file(empty)

    (s := tmp_path / "s.json").write_text(
        '{"plan":{"division":{"cycles":1}},"recorded":{"frames":{"a":[{"time_s":0}]}}}'
    )
    with pytest.raises(ValueError, match="Insufficient frame timestamps"):
        sa.analyze_scan_file(s)


def test_cli_json_summary_and_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ok = _make_scan(tmp_path / "run_ok/scan.json")
    _make_scan(tmp_path / "run_bad/scan_failure.json", warnings=["minor warning"])

    assert sa.main([str(ok), "--json", "--check"]) == 0
    assert _pick(json.loads(capsys.readouterr().out), "passed", "file") == [True, str(ok)]

    assert sa.main([str(tmp_path), str(ok), "--json"]) == 0
    assert [m["passed"] for m in json.loads(capsys.readouterr().out)] == [False, True]

    assert sa.main([str(tmp_path / "run_bad"), "--check"]) == 1
    bad_out = capsys.readouterr().out
    assert "[FAIL]" in bad_out
    assert "warnings (1): minor warning" in bad_out

    assert sa.main([str(ok), "--check"]) == 0
    assert "[PASS]" in capsys.readouterr().out

    (empty_dir := tmp_path / "empty_dir").mkdir()
    for p in (tmp_path / "missing", empty_dir):
        assert sa.main([str(p)]) == 1
        assert "error:" in capsys.readouterr().err
