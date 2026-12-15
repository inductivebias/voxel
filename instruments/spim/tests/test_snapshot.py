"""Tests for laser-gated stationary snapshot capture."""

from pathlib import Path
from typing import Any

from ome_zarr_writer import ScaleLevel
from vxl_spim.instrument import Microscope

from vxl.instrument.folder import InstrumentFolder
from vxl.records import Records
from vxl.settings import MachineSettings
from vxl.system import System

from .support import simulated, template


async def test_snapshot_saves_tiff_and_returns_frame_metadata(config_data: dict[str, Any], tmp_path: Path) -> None:
    folder = InstrumentFolder.create(template(simulated(config_data)), "left", tmp_path)
    records = Records(tmp_path / "records.sqlite3", resolve_root=lambda _spec: tmp_path)
    system = System(MachineSettings(store=tmp_path / "data", scratch=tmp_path / "scratch", max_ram_fraction=0.1))
    m = Microscope(folder, records=records, system=system)
    await m.open()
    try:
        await m.update_writer_settings(max_level=ScaleLevel.L1, batch_frames=4)
        result = await m.snapshot(save_tiff=True)
        assert result["profile_id"] == "gfp"
        assert "gfp" in result["frames"]
        frame_info = result["frames"]["gfp"]
        assert frame_info["saved_path"] is not None
        assert Path(frame_info["saved_path"]).exists()
        assert frame_info["width"] > 0
        assert frame_info["height"] > 0

        no_tiff = await m.snapshot(save_tiff=False)
        assert no_tiff["frames"]["gfp"]["saved_path"] is None
    finally:
        await m.close()
