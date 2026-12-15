"""Tests for continuous encoder-paced sweep orchestration, target_frame_rate_hz planning, and GPU binning."""

from pathlib import Path
from typing import Any

import pytest
from ome_zarr_writer import ScaleLevel, WriterSettings
from vxl_spim.instrument import Microscope
from vxl_spim.plan import Planner
from vxl_spim.task import SPIMTask
from vxlib.vector import Transform, Vec3D

from vxl.devices.camera.area import AreaCameraController
from vxl.devices.camera.simulated.simulated import SimulatedCamera
from vxl.devices.signals.cards.simulated import SimulatedDaqmx
from vxl.devices.signals.generator.base import EdgeDivision, EdgePacing
from vxl.devices.signals.generator.simulated import SimulatedGenerator
from vxl.devices.signals.recording import SimulatedPositionRecorder
from vxl.instrument.folder import InstrumentFolder
from vxl.records import Operator, Records
from vxl.settings import MachineSettings
from vxl.system import System

from .support import simulated, template

ANA = Operator(id="local:ana", name="ana")


def test_planner_sweep_speed_uses_target_frame_rate_hz(config_data: dict[str, Any], tmp_path: Path) -> None:
    data = simulated(config_data)
    data["scan"] = {"axis": "z", "motion": "sweep", "pacer": "ao_main", "margin": "5 %"}
    data["default"]["profiles"]["gfp"]["target_frame_rate_hz"] = 5.0  # 200 ms/frame, slower than 100 ms timeline
    folder = InstrumentFolder.create(template(data), "left", tmp_path)
    config, state = folder.rig.model, folder.default.model
    assert config is not None
    assert state is not None
    profile = state.profiles["gfp"]
    planner = Planner(config, state, sensors={}, resolutions={})
    # spacing = 1.0 um, target_frame_rate_hz = 5.0 Hz -> speed = 5.0 um/s
    speed = planner._sweep_speed(profile, "gfp", 1.0)
    assert speed == pytest.approx(5.0)


async def test_open_image_handles_gpu_rectangular_binning(tmp_path: Path) -> None:
    cam = SimulatedCamera("cam")
    cam.update_roi(cam.roi.model_copy(update={"w": 64, "h": 64}))
    cam.gpu_bin_y = 2
    cam.gpu_bin_x = 4
    system = System(MachineSettings(store=tmp_path / "data", scratch=tmp_path / "scratch"))
    ctrl = AreaCameraController(cam, system=system)
    # Transform with unbinned shape gets scaled cleanly to (32, 16) matching raw_frame_{y,x}=(64, 64)
    tf = Transform.grid(shape=(4, 64, 64), step=Vec3D(z=1.0, y=0.5, x=0.5))
    from pathlib import PurePosixPath  # noqa: PLC0415

    from vxl.storage import StorageSpec  # noqa: PLC0415

    await ctrl.open_image(
        storage=StorageSpec(),
        subpath=PurePosixPath("binned.ome.zarr"),
        transform=tf,
        settings=WriterSettings(max_level=ScaleLevel.L1, batch_frames=4),
    )
    await ctrl.close_image()
    if ctrl._task is not None:
        await ctrl._task
    await ctrl.release_writer()
    await ctrl.close()


def test_continuous_edge_paced_sweep_helpers() -> None:
    hub = SimulatedDaqmx(num_ao=4, num_pfi=4, num_counters=2)
    gen = SimulatedGenerator("ao", hub=hub, edge_source="pfi1", edge_filter_us=1.0)
    assert gen.edge_pacing == EdgePacing(source="pfi1", filter_s=1e-6, window_source=None)
    rec = SimulatedPositionRecorder("rec", markers={"cam": "pfi2"}, encoder_a="pfi1")
    assert rec.markers == {"cam": "pfi2"}
    div = EdgeDivision(cycles=4, divider=10, initial_delay=2)
    assert div.cycles == 4


async def test_microscope_sweep_with_position_recorder(config_data: dict[str, Any], tmp_path: Path) -> None:
    data = simulated(config_data)
    data["scan"] = {"axis": "z", "motion": "sweep", "pacer": "z_axis", "margin": "5 %"}
    data["devices"]["z_axis"]["init"]["resolution"] = {"move": 0.1, "steps": 0.1, "pulses": 0.1}
    data["devices"]["ao_main"]["init"]["edge_source"] = "pfi1"
    data["devices"]["rec"] = {
        "target": "vxl.devices.signals.recording.SimulatedPositionRecorder",
        "init": {"markers": {"camera": "pfi2"}, "encoder_a": "pfi1"},
    }
    data["wiring"]["z_axis"] = {"z_pulse": {"pin": "ttl_out", "to": ["ao_main/pfi0"], "kind": "digital"}}
    data["default"]["task"] = {
        "overlap": {"x": "10 %", "y": "10 %"},
        "path": {"scan": {"z": "forward"}, "tiles": {"kind": "grid", "axes": [{"x": "forward"}, {"y": "forward"}]}},
        "iteration": "position_major",
    }
    data["default"]["profiles"]["gfp"]["spacing"] = 1.0
    folder = InstrumentFolder.create(template(data), "left", tmp_path)
    records = Records(tmp_path / "records.sqlite3", resolve_root=lambda _spec: tmp_path)
    system = System(MachineSettings(store=tmp_path / "data", scratch=tmp_path / "scratch", max_ram_fraction=0.1))
    m = Microscope(folder, records=records, system=system)
    await m.open()
    try:
        await m.update_writer_settings(max_level=ScaleLevel.L1, batch_frames=4)
        task = SPIMTask.complete(
            {
                "id": "sweep-rec",
                "region": {"outline": {"kind": "explicit_points", "points": [{"x": 0, "y": 0}]}, "bounds": [0, 3]},
                "profiles": ["gfp"],
            },
            m.view.value.state.task,
        )
        await m.add_task(task)
        acq_id = await m.start_acquisition(ANA, name="cont")
        await m._acquisition.task  # type: ignore[union-attr]
        stored = await m._records.acquisitions.get(acq_id)
        assert stored is not None
        assert stored.status == "completed"
        visit_dir = system.store / stored.folder / stored.visits[0].folder / "000000"
        assert (visit_dir / "scan.json").exists()
    finally:
        await m.close()
