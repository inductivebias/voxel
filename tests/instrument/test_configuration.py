import re

import pytest
from pydantic import ValidationError

from vxl.hal import DetectionOptics, LensSpec
from vxl.instrument import Instrument
from vxl.instrument.config import ImagingProtocol, InstrumentConfig
from vxl.instrument.store import InstrumentStore


@pytest.mark.parametrize(("section", "kind"), [("channels", "Channel id"), ("profiles", "Profile id")])
def test_channel_and_profile_ids_are_safe_in_dataset_paths(
    instrument_config: InstrumentConfig, section: str, kind: str
) -> None:
    data = instrument_config.default.imaging.model_dump()
    data[section]["../escape"] = next(iter(data[section].values()))
    with pytest.raises(ValidationError, match=re.escape(f"{kind} '../escape' may use only")):
        ImagingProtocol.model_validate(data)


def test_channel_filters_use_discrete_axis_position_validation(instrument_config: InstrumentConfig) -> None:
    imaging = instrument_config.default.imaging
    channel = imaging.channels["gfp"].model_copy(update={"filters": {"fw_emission": "missing"}})
    imaging = imaging.model_copy(update={"channels": {**imaging.channels, "gfp": channel}})
    assert [(v.code, v.loc, v.msg) for v in imaging.hal_violations(instrument_config.hal, loc=("imaging",))] == [
        (
            "discrete_axis.position_missing",
            ("imaging", "channels", "gfp", "filters", "fw_emission"),
            "Position 'missing' is not configured for device 'fw_emission' (available: ['BP525', 'BP600', 'BP700']).",
        )
    ]


def test_channel_filters_must_exactly_cover_detection_filter_wheels(instrument_config: InstrumentConfig) -> None:
    imaging = instrument_config.default.imaging
    channel = imaging.channels["gfp"]

    def violations(filters):
        updated = imaging.model_copy(
            update={"channels": {**imaging.channels, "gfp": channel.model_copy(update={"filters": filters})}}
        )
        return [(v.code, v.loc) for v in updated.hal_violations(instrument_config.hal, loc=("imaging",))]

    assert violations({}) == [
        ("imaging.channel.filter.missing", ("imaging", "channels", "gfp", "filters", "fw_emission"))
    ]
    assert violations({**channel.filters, "illumination_side_selector": "left"}) == [
        ("imaging.channel.filter.unexpected", ("imaging", "channels", "gfp", "filters", "illumination_side_selector"))
    ]


def test_legacy_channel_laser_migrates_without_overriding_explicit_selection() -> None:
    data = {
        "channels": {"camera": {"detection": "camera_1", "illumination": "laser_488"}},
        "profiles": {
            "cw": {"channels": ["camera"], "z_step": 1},
            "explicit": {"channels": ["camera"], "z_step": 1, "lasers": {"laser_561": "software"}},
            "dark": {"channels": ["camera"], "z_step": 1, "lasers": {}},
        },
    }
    protocol = ImagingProtocol.model_validate(data)
    assert protocol.profiles["cw"].lasers == {"laser_488": "software"}
    assert protocol.profiles["explicit"].lasers == {"laser_561": "software"}
    assert protocol.profiles["dark"].lasers == {}
    assert "illumination" not in protocol.channels["camera"].model_dump()
    assert ImagingProtocol.model_validate(protocol.model_dump()) == protocol
    assert data["channels"]["camera"]["illumination"] == "laser_488"


async def test_telemetry_does_not_recompute_profile_geometry(
    opened_instrument: Instrument, monkeypatch: pytest.MonkeyPatch
) -> None:
    instrument = opened_instrument
    calls = []
    original = instrument._compute_profile_fovs

    def compute():
        calls.append(True)
        return original()

    monkeypatch.setattr(instrument.profile_fovs, "_fn", lambda _: compute())
    await instrument._device_props_updates.emit(("camera_1", {}))
    assert not calls
    prop = instrument._hal.cameras["camera_1"].pixel_size_um
    value = prop.value
    assert value is not None
    await prop._notify(value)
    assert calls


async def test_update_optics_persists_to_config_yaml_and_resamples_fov(
    opened_instrument: Instrument,
) -> None:
    instrument = opened_instrument
    optics = DetectionOptics(
        relay_magnification=0.984,
        o3="olympus_20x",
        objectives={
            "olympus_20x": LensSpec(label="Olympus 20x 1.0NA", focal_length_mm=9.0, na=1.0, nominal_magnification=20.0),
            "nikon_25x": LensSpec(label="Nikon 25x 1.1NA", focal_length_mm=8.0, na=1.1, nominal_magnification=25.0),
        },
        tube_lenses={
            "mamiya_300": LensSpec(label="Mamiya 300mm f2.8", focal_length_mm=300.0),
            "mamiya_200": LensSpec(label="Mamiya 200mm f2.8", focal_length_mm=200.0),
        },
    )
    seeded = instrument.hardware_config.model_copy(
        update={
            "optics": optics,
            "detection": {
                cam_id: det.model_copy(update={"tube_lens": "mamiya_300"})
                for cam_id, det in instrument.hardware_config.detection.items()
            },
        }
    )
    updated_seed = await instrument._store.update_hal(seeded)
    instrument._hal.update_topology(updated_seed)
    await instrument.profile_fovs.refresh()
    await instrument.fov.get()

    fov_300 = instrument.fov.cache
    assert fov_300 is not None
    assert instrument.hardware_config.detection["camera_1"].magnification == pytest.approx(0.984 * 300.0 / 9.0)

    # Switch camera_1 to 200mm tube lens -> magnification scales by 2/3, FOV scales by 3/2.
    await instrument.update_optics(tube_lenses={"camera_1": "mamiya_200"})
    assert instrument.hardware_config.detection["camera_1"].tube_lens == "mamiya_200"
    assert instrument.hardware_config.detection["camera_1"].magnification == pytest.approx(0.984 * 200.0 / 9.0)
    fov_200 = instrument.fov.cache
    assert fov_200 is not None
    assert fov_200[0] == pytest.approx(fov_300[0] * 1.5, rel=1e-4)
    assert fov_200[1] == pytest.approx(fov_300[1] * 1.5, rel=1e-4)

    # Switch O3 objective -> recalculates magnification for all cameras with tube_lens.
    await instrument.update_optics(o3="nikon_25x")
    assert instrument.hardware_config.detection["camera_1"].magnification == pytest.approx(0.984 * 200.0 / 8.0)
    meta = instrument._camera_optics_metadata("camera_1")
    assert meta["tube_lens"] == "mamiya_200"
    assert meta["o3"] == "nikon_25x"
    assert meta["magnification"] == pytest.approx(0.984 * 200.0 / 8.0)

    # Hardware snapshot written into AcquisitionManifest reflects updated optics & derived magnification.
    hw_snapshot = instrument._hal.topology.model_dump(mode="json")
    assert hw_snapshot["optics"]["o3"] == "nikon_25x"
    assert hw_snapshot["detection"]["camera_1"]["tube_lens"] == "mamiya_200"
    assert hw_snapshot["detection"]["camera_1"]["magnification"] == pytest.approx(0.984 * 200.0 / 8.0)

    # Persisted to config.yaml and survives reload.
    reloaded = InstrumentStore.load(instrument.path)
    assert reloaded.config.hal.optics is not None
    assert reloaded.config.hal.optics.o3 == "nikon_25x"
    assert reloaded.config.hal.detection["camera_1"].tube_lens == "mamiya_200"
    assert reloaded.config.hal.detection["camera_1"].magnification == pytest.approx(0.984 * 200.0 / 8.0)
