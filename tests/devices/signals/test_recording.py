import numpy as np
import pytest
from rigup.config import DeviceConfig
from rigup.node import LocalNode

from vxl.devices.signals.recording import (
    PassAssociator,
    PositionRecorderHandle,
    RecorderArm,
    SimulatedPositionRecorder,
)


def _arm(**overrides) -> RecorderArm:
    defaults = {
        "origin": 0.0,
        "edge_spacing": 0.1,
        "frames": 3,
        "spacing": 0.5,
        "first_exposure": (0.1, 0.4),
        "speed": 10.0,
    }
    defaults.update(overrides)
    return RecorderArm(**defaults)


def test_pass_associator_validates_active_markers_and_associates_positions() -> None:
    arm = _arm(active_markers=["cam1"])
    assoc = PassAssociator(arm, ["cam1", "cam2"], rate_hz=10_000.0, filter_s=0.0, filter_clock_s=0.0)
    assoc.mark_motion(2)
    positions = np.array([0.0, 0.0, 0.0, 0.2, 0.7, 1.2, 1.5])
    counts = {
        "cam1": np.array([0, 0, 0, 1, 2, 3, 3]),
        "cam2": np.array([0, 0, 0, 0, 0, 0, 0]),  # inactive marker ignored
    }
    assoc.add_block(positions, counts)
    recorded = assoc.result({"sample_rate_hz": 10_000.0})
    assert not recorded.errors
    assert [f.position for f in recorded.frames["cam1"]] == [0.2, 0.7, 1.2]


def test_pass_associator_rejects_unknown_active_marker() -> None:
    with pytest.raises(ValueError, match="active markers"):
        PassAssociator(_arm(active_markers=["missing"]), ["cam1"], rate_hz=10_000.0, filter_s=0.0, filter_clock_s=0.0)


async def test_simulated_position_recorder_crosses_rig_node() -> None:
    node = LocalNode(node_id="rec-test")
    configs = {
        "rec": DeviceConfig(
            target="vxl.devices.signals.recording.SimulatedPositionRecorder",
            init={"markers": {"cam1": "pfi2"}, "encoder_a": "pfi1", "filter_us": 1.0},
        )
    }
    handles, errors = await node.build_devices(configs)
    assert errors == {}
    rec = PositionRecorderHandle.wrap(handles["rec"])
    try:
        assert await rec.state.get() == "idle"
        assert await rec.get_encoder_a() == "pfi1"
        assert await rec.get_filter_s() == pytest.approx(1e-6)
        await rec.arm(_arm())
        assert await rec.state.get() == "recording"
        await rec.mark_motion()
        passed = await rec.finish(timeout_s=2.0)
        assert len(passed.frames["cam1"]) == 3
        assert not passed.errors
        assert await rec.state.get() == "idle"
    finally:
        await node.close()


def test_simulated_position_recorder_missing_frames_raises() -> None:
    rec = SimulatedPositionRecorder("rec", markers={"cam1": "pfi2"}, missing_frames={"cam1": [1]})
    rec.arm(_arm())
    rec.mark_motion()
    with pytest.raises(ValueError, match="expected 3 exposures, recorded 2"):
        rec.finish(timeout_s=1.0)
