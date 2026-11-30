#!/usr/bin/env python3
"""Stage-agnostic analyzer for ``scan.json`` / ``scan_failure.json``."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

SCAN_FILENAMES = ("scan.json", "scan_failure.json")


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _max_reversal(positions: list[float]) -> float:
    sign = 1.0 if positions[-1] >= positions[0] else -1.0
    peak, worst = positions[0] * sign, 0.0
    for pos in positions[1:]:
        p = pos * sign
        if p > peak:
            peak = p
        elif peak - p > worst:
            worst = peak - p
    return worst


def analyze_scan_file(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    plan = data.get("plan", data)
    expected = int(plan["division"]["cycles"])
    recorded = data.get("recorded") or {}
    frames_map: dict[str, list[dict[str, Any]]] = recorded.get("frames") or {}
    if not frames_map:
        raise ValueError(f"No recorded frames found in {path}")

    z, w = plan.get("z_step"), plan.get("window")
    spacing: float | None = (
        float(z)
        if z and float(z) > 0
        else ((abs(float(w[1]) - float(w[0])) / expected or None) if w and len(w) == 2 and expected > 0 else None)
    )
    readback = recorded.get("readback") or {}
    marker_counts = readback.get("marker_counts") or {}
    warnings = [str(x) for x in (recorded.get("warnings") or ())]
    warning_set = set(warnings)
    errors = [str(v) for v in (recorded.get("violations") or ()) if str(v) not in warning_set]
    counts = [int(marker_counts.get(m, len(frames_map.get(m, ())))) for m in set(frames_map) | set(marker_counts)]
    dropped, extra = max(0, expected - min(counts)), max(0, max(counts) - expected)
    worst_reversal = max(0.0, float((readback.get("worst_reversal") or {}).get("distance") or 0.0))

    per_marker: list[tuple[float, ...]] = []
    spacing_errs: list[float] = []
    for pts in frames_map.values():
        if len(pts) < 2:
            continue
        times = [float(p["time_s"]) for p in pts]
        dts = [(times[i + 1] - times[i]) * 1000.0 for i in range(len(times) - 1)]
        s_dts = sorted(dts)
        n = int(len(dts) * 0.05)
        steady = dts[n : len(dts) - n] if n > 0 and len(dts) - 2 * n >= 2 else dts
        if all("position" in p for p in pts):
            positions = [float(p["position"]) for p in pts]
            worst_reversal = max(worst_reversal, _max_reversal(positions))
            if spacing is not None:
                spacing_errs.append(
                    max(abs(abs(positions[i + 1] - positions[i]) - spacing) for i in range(len(positions) - 1))
                )
        lo, hi = s_dts[0], s_dts[-1]
        p05, med, p95 = _percentile(s_dts, 5.0), statistics.median(s_dts), _percentile(s_dts, 95.0)
        std = statistics.stdev(dts) if len(dts) > 1 else 0.0
        steady_std = statistics.stdev(steady) if len(steady) > 1 else 0.0
        per_marker.append((lo, p05, med, p95, hi, hi - lo, std, steady_std))
    if not per_marker:
        raise ValueError(f"Insufficient frame timestamps in {path}")

    return {
        "file": str(path),
        "expected_frames": expected,
        "recorded_frames": min(counts),
        "dropped_frames": dropped,
        "extra_frames": extra,
        "min_dt_ms": min(m[0] for m in per_marker),
        "p05_dt_ms": min(m[1] for m in per_marker),
        "median_dt_ms": statistics.median(m[2] for m in per_marker),
        "p95_dt_ms": max(m[3] for m in per_marker),
        "max_dt_ms": max(m[4] for m in per_marker),
        "dt_span_ms": max(m[5] for m in per_marker),
        "dt_std_ms": max(m[6] for m in per_marker),
        "steady_state_dt_std_ms": max(m[7] for m in per_marker),
        "max_spacing_error": max(spacing_errs) if spacing_errs else None,
        "worst_reversal_distance": worst_reversal,
        "errors": errors,
        "warnings": warnings,
        "passed": path.name == "scan.json" and not errors and dropped == 0 and extra == 0,
    }


def resolve_scan_paths(paths: list[Path]) -> list[Path]:
    seen: dict[Path, Path] = {}
    for path in (p.expanduser() for p in paths):
        if not path.exists():
            raise FileNotFoundError(f"Path not found: {path}")
        if path.is_file():
            found = [path]
        elif not (
            found := [p for n in SCAN_FILENAMES if (p := path / n).is_file()]
            or sorted(p for p in path.rglob("*.json") if p.name in SCAN_FILENAMES)
        ):
            raise FileNotFoundError(f"No scan.json or scan_failure.json found under {path}")
        for p in found:
            seen.setdefault(p.resolve(), p)
    return list(seen.values())


def format_summary(m: dict[str, Any]) -> str:
    sp = f"{m['max_spacing_error']:.4g}" if m["max_spacing_error"] is not None else "n/a"
    lines = [
        f"[{'PASS' if m['passed'] else 'FAIL'}] {m['file']}",
        (
            f"  frames: {m['recorded_frames']}/{m['expected_frames']}"
            f" (dropped={m['dropped_frames']}, extra={m['extra_frames']})"
        ),
        (
            f"  dt_ms: min={m['min_dt_ms']:.3f} p05={m['p05_dt_ms']:.3f} median={m['median_dt_ms']:.3f}"
            f" p95={m['p95_dt_ms']:.3f} max={m['max_dt_ms']:.3f} span={m['dt_span_ms']:.3f}"
            f" std={m['dt_std_ms']:.3f} steady_std={m['steady_state_dt_std_ms']:.3f}"
        ),
        f"  motion: max_spacing_err={sp} worst_reversal={m['worst_reversal_distance']:.4g}",
    ]
    for key in ("errors", "warnings"):
        if vals := m[key]:
            lines.append(f"  {key} ({len(vals)}): {'; '.join(vals)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="scan.json / scan_failure.json files or directories")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    parser.add_argument("--check", action="store_true", help="Exit 1 if any scan failed")
    args = parser.parse_args(argv)
    try:
        results = [analyze_scan_file(p) for p in resolve_scan_paths(args.paths)]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    out = (
        json.dumps(results[0] if len(results) == 1 else results, indent=2)
        if args.json
        else "\n".join(format_summary(r) for r in results)
    )
    print(out)
    return 1 if args.check and any(not r["passed"] for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
