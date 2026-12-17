"""Tests for ``vxl scout`` CLI argument parsing and instrument resolution."""

from pathlib import Path

from vxl.cli.main import build_parser
from vxl.cli.scout import resolve_instrument_home


def test_scout_parser_defaults() -> None:
    args = build_parser().parse_args(["scout", "full-setup-fast-cfx"])
    assert args.command == "scout"
    assert args.instrument == "full-setup-fast-cfx"
    assert args.x == [20000.0, 130000.0]
    assert args.y == [20000.0, 82000.0]
    assert args.y_step == 2000.0
    assert args.coarse_y_step == 6000.0
    assert args.adaptive is False
    assert args.speed == 25000.0
    assert args.accel == 30000.0
    assert args.z == [16000.0, 16620.4]
    assert args.save_plan is True


def test_resolve_instrument_home_direct_path(tmp_path: Path) -> None:
    inst = tmp_path / "demo.voxel"
    inst.mkdir()
    assert resolve_instrument_home(str(inst)) == inst.resolve()
