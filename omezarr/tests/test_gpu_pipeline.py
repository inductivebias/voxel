"""Unit and integration tests for GPU/CPU spatial preprocessing, sizing, and GPU OME-Zarr writer."""

import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import tensorstore as ts
from ome_zarr_writer import (
    BinningMode,
    Compression,
    DownscaleType,
    Dtype,
    Local,
    OMEZarrWriter,
    PreFilterType,
    PreprocessConfig,
    ScaleLevel,
    UIVec3D,
    UVec3D,
    WriterConfig,
    filter_and_bin_2d,
    filter_and_bin_volume,
    vram_fits_batch,
)
from ome_zarr_writer.array import ArrayWriter
from ome_zarr_writer.array.gpu import GPUArrayWriter, _has_nvcomp, _parse_array_meta, max_batch_chunks_for
from ome_zarr_writer.array.ts import TSArrayWriter
from ome_zarr_writer.dataset import Zarr3ArrayMeta
from ome_zarr_writer.pyramid_gpu import is_gpu_available, pyramids_3d_gpu
from ome_zarr_writer.sizing import gpu_workspace_bytes, per_slot_bytes
from ome_zarr_writer.slot import _gpu_worker_slot
from ome_zarr_writer.writer import DatasetWriter, Ring


def _write_stack(tmp_path: Path, name: str, cfg: WriterConfig, vol: np.ndarray, *, backend=None) -> Path:
    writer = OMEZarrWriter(slots=2, backend=backend)
    try:
        ds = writer.begin_stack(cfg, Local(target=tmp_path / name))
        target = Path(ds.target)
        for z in range(vol.shape[0]):
            with writer.new_frame() as dst:
                dst[...] = vol[z]
        writer.end_stack()
        return target
    finally:
        writer.close()


def _read_level(target: Path, level: int = 0) -> np.ndarray:
    arr = ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": str(target / str(level))}}).result()
    return np.asarray(arr[0].read().result())


# ---------------------------------------------------------------------------
# Sizing, batch chunk capping & worker lock
# ---------------------------------------------------------------------------


def test_sizing_gpu_vs_cpu_and_vram_fit():
    batch = UIVec3D(z=64, y=256, x=256)
    shard = UIVec3D(z=64, y=128, x=128)
    cpu_slot = per_slot_bytes(batch, ScaleLevel.L3, Dtype.UINT16, use_gpu=False)
    gpu_slot = per_slot_bytes(batch, ScaleLevel.L3, Dtype.UINT16, use_gpu=True, shard_shape=shard)
    assert gpu_slot > 0
    assert cpu_slot > 0

    needed = gpu_workspace_bytes(batch, ScaleLevel.L3, Dtype.UINT16, shard_shape=shard)
    assert needed > 0
    assert vram_fits_batch(batch, ScaleLevel.L3, Dtype.UINT16, free_vram_bytes=needed * 2, shard_shape=shard)
    assert not vram_fits_batch(batch, ScaleLevel.L3, Dtype.UINT16, free_vram_bytes=needed // 2, shard_shape=shard)
    assert not vram_fits_batch(batch, ScaleLevel.L3, Dtype.UINT16, free_vram_bytes=0, shard_shape=shard)
    assert max_batch_chunks_for(64 * 64 * 64 * 2, 100000) <= 32768


def test_gpu_worker_slot_bounds_concurrency():
    active = 0
    max_seen = 0
    lock = threading.Lock()

    def _hold():
        nonlocal active, max_seen
        with _gpu_worker_slot():
            with lock:
                active += 1
                max_seen = max(max_seen, active)
            time.sleep(0.03)
            with lock:
                active -= 1

    threads = [threading.Thread(target=_hold) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert 1 <= max_seen <= 2


# ---------------------------------------------------------------------------
# Spatial pre-filtering & rectangular binning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pre_filter",
    [PreFilterType.NONE, PreFilterType.MEAN, PreFilterType.GAUSSIAN, PreFilterType.MEDIAN, PreFilterType.HIGHPASS],
)
@pytest.mark.parametrize(
    "bin_mode",
    [BinningMode.MEAN, BinningMode.MEDIAN, BinningMode.SUM, BinningMode.MAX, BinningMode.NEAREST],
)
def test_filter_and_bin_volume_all_modes_and_2d_parity(pre_filter: PreFilterType, bin_mode: BinningMode):
    rng = np.random.default_rng(7)
    vol = rng.integers(50, 2000, size=(2, 12, 16), dtype=np.uint16)
    out = filter_and_bin_volume(vol, bin_y=3, bin_x=2, pre_filter=pre_filter, bin_mode=bin_mode, use_gpu=False)
    assert out.shape == (2, 4, 8)
    assert out.dtype == np.uint16
    out_2d = filter_and_bin_2d(vol[0], bin_y=3, bin_x=2, pre_filter=pre_filter, bin_mode=bin_mode, use_gpu=False)
    np.testing.assert_array_equal(out[0], out_2d)
    if is_gpu_available():
        gpu_out = filter_and_bin_volume(vol, bin_y=3, bin_x=2, pre_filter=pre_filter, bin_mode=bin_mode, use_gpu=True)
        np.testing.assert_allclose(gpu_out.astype(np.float32), out.astype(np.float32), atol=1.0)


def test_median_binning_supports_large_bin_factors_without_truncation():
    # Regression test: 10x10 = 100 pixels (> 64) must take the true median, not truncate at 64.
    vol = np.arange(100, dtype=np.uint16).reshape(1, 10, 10)
    out = filter_and_bin_volume(vol, bin_y=10, bin_x=10, bin_mode=BinningMode.MEDIAN, use_gpu=False)
    assert int(out[0, 0, 0]) == 50  # median of 0..99 is 49.5 -> rounds to 50


def test_preprocess_config_spatial_metadata():
    assert PreprocessConfig().to_metadata() is None
    pp = PreprocessConfig(bin_y=2, bin_x=1, pre_filter=PreFilterType.HIGHPASS, filter_size=5, highpass_add=50.0)
    meta = pp.to_metadata()
    assert meta == {
        "bin_y": 2,
        "bin_x": 1,
        "bin_mode": "mean",
        "pre_filter": "highpass",
        "filter_size": 5,
        "highpass_add": 50.0,
    }


# ---------------------------------------------------------------------------
# End-to-end writer: preprocessing, codec knobs & VRAM fallback
# ---------------------------------------------------------------------------


def test_writer_applies_preprocessing_codec_knobs_and_records_metadata(tmp_path: Path):
    rng = np.random.default_rng(123)
    vol = rng.integers(80, 1000, size=(64, 64, 64), dtype=np.uint16)
    cfg = WriterConfig(
        volume_shape=UIVec3D(z=64, y=32, x=64),
        voxel_size=UVec3D(z=1.0, y=1.0, x=0.5),
        max_level=ScaleLevel.L1,
        compression=Compression.BLOSC_ZSTD,
        compression_level=5,
        compression_shuffle="shuffle",
        bin_y=2,
        bin_x=1,
        bin_mode=BinningMode.MEAN,
        raw_frame_y=64,
        raw_frame_x=64,
        use_gpu=False,
    )
    target = _write_stack(tmp_path, "proc", cfg, vol, backend=ArrayWriter.Backend.TS)
    readback = _read_level(target, 0)
    assert readback.shape == (64, 32, 64)

    group_meta = json.loads((target / "zarr.json").read_text())
    assert group_meta["attributes"]["preprocessing"]["bin_y"] == 2
    assert group_meta["attributes"]["preprocessing"]["bin_mode"] == "mean"
    arr_meta = json.loads((target / "0" / "zarr.json").read_text())
    blosc_cfg = arr_meta["codecs"][0]["configuration"]["codecs"][1]["configuration"]
    assert blosc_cfg["cname"] == "zstd"
    assert blosc_cfg["clevel"] == 5
    assert blosc_cfg["shuffle"] == "shuffle"


def test_vram_fallback_downgrades_gpu_backend_and_ring_reuse_skips_sizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("ome_zarr_writer.pyramid_gpu.is_gpu_available", lambda: True)
    monkeypatch.setattr("ome_zarr_writer.pyramid_gpu.get_free_gpu_bytes", lambda: 1024)  # tiny VRAM forces fallback

    cfg = WriterConfig(
        volume_shape=UIVec3D(z=64, y=64, x=64),
        voxel_size=UVec3D(z=1.0, y=0.5, x=0.5),
        max_level=ScaleLevel.L0,
        use_gpu=True,
    )
    sizer_calls = 0

    def _sizer(_cfg: WriterConfig) -> int:
        nonlocal sizer_calls
        sizer_calls += 1
        return 2

    writer = OMEZarrWriter(backend=ArrayWriter.Backend.GPU)
    try:
        for idx in range(2):
            writer.begin_stack(cfg, Local(target=tmp_path / f"vram_fb_{idx}"), sizer=_sizer)
            assert writer._ring_use_gpu is False
            for _ in range(64):
                with writer.new_frame() as dst:
                    dst.fill(idx + 1)
            writer.end_stack()
        assert sizer_calls == 1  # ring reused on second stack without re-calling sizer
    finally:
        writer.close()


def test_vram_admission_counts_every_concurrent_gpu_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = WriterConfig(
        volume_shape=UIVec3D(z=64, y=64, x=64),
        voxel_size=UVec3D(z=1.0, y=0.5, x=0.5),
        max_level=ScaleLevel.L0,
        use_gpu=True,
    )
    one_worker = gpu_workspace_bytes(cfg.batch_shape, cfg.max_level, cfg.dtype, shard_shape=cfg.shard_shape)
    monkeypatch.setattr("ome_zarr_writer.pyramid_gpu.is_gpu_available", lambda: True)
    # Room for one worker's workspace but not for _GPU_CONCURRENT_WORKERS (2) of them.
    monkeypatch.setattr("ome_zarr_writer.pyramid_gpu.get_free_gpu_bytes", lambda: int(one_worker * 1.5 / 0.85))
    writer = OMEZarrWriter(slots=2, backend=ArrayWriter.Backend.GPU)
    try:
        writer.begin_stack(cfg, Local(target=tmp_path / "admit"))
        assert writer._ring_use_gpu is False
    finally:
        writer.close()


@pytest.mark.parametrize(("raw_y", "raw_x", "bin_y", "bin_x"), [(64, 64, 1, 1), (66, 64, 2, 1), (32, 130, 1, 2)])
def test_writer_config_rejects_raw_frame_that_does_not_bin_to_volume(raw_y: int, raw_x: int, bin_y: int, bin_x: int):
    kwargs = {"volume_shape": UIVec3D(z=8, y=32, x=64), "voxel_size": UVec3D(z=1.0, y=1.0, x=1.0)}
    with pytest.raises(ValueError, match="raw_frame_"):
        WriterConfig(**kwargs, raw_frame_y=raw_y, raw_frame_x=raw_x, bin_y=bin_y, bin_x=bin_x)
    # Agreeing geometry (including a remainder the binning crops) is accepted.
    WriterConfig(**kwargs, raw_frame_y=65, raw_frame_x=64, bin_y=2, bin_x=1)
    WriterConfig(**kwargs, raw_frame_y=32, bin_y=1)


def test_gpu_worker_oom_falls_back_to_cpu_outside_gpu_slot(monkeypatch: pytest.MonkeyPatch):
    import ome_zarr_writer.slot as slot_mod  # noqa: PLC0415

    in_gpu_slot: list[bool] = []

    @contextmanager
    def _tracking_slot():
        in_gpu_slot.append(True)
        try:
            yield
        finally:
            in_gpu_slot.pop()

    def _oom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("Call to cuMemAlloc results in CUDA_ERROR_OUT_OF_MEMORY")

    class _FakeGpuWriter:
        def __init__(self) -> None:
            self.cpu = False
            self.writes: list[tuple[int, np.ndarray]] = []

        def write_slice_gpu(self, *_args: object, **_kwargs: object) -> int:
            raise AssertionError("GPU write after OOM")

        def use_cpu_fallback(self) -> None:
            self.cpu = True

        def write_slice(self, _c: int, z0: int, arr: np.ndarray) -> int:
            assert self.cpu
            assert not in_gpu_slot
            self.writes.append((z0, arr.copy()))
            return arr.nbytes

    vol = np.random.default_rng(1).integers(0, 4096, size=(8, 16, 16), dtype=np.uint16)
    arrays = {ScaleLevel.L0: vol.copy(), ScaleLevel.L1: np.zeros((4, 8, 8), dtype=np.uint16)}
    writers = {lvl: _FakeGpuWriter() for lvl in arrays}
    setup = slot_mod.OutputSetup(
        backend=ArrayWriter.Backend.GPU,
        author_root=Path("unused"),
        store=None,
        channel=0,
        levels=(ScaleLevel.L0, ScaleLevel.L1),
        batch_z=8,
        volume_z=8,
        use_gpu=True,
    )
    monkeypatch.setattr("ome_zarr_writer.pyramid_gpu.is_gpu_available", lambda: True)
    monkeypatch.setattr("ome_zarr_writer.pyramid_gpu.register_pinned_host_memory", lambda _arr: False)
    monkeypatch.setattr(slot_mod, "_get_worker_gpu_workspace", _oom)
    monkeypatch.setattr(slot_mod, "_gpu_worker_slot", _tracking_slot)
    monkeypatch.setattr(slot_mod, "_WORKER_ARRAYS", arrays)
    monkeypatch.setattr(slot_mod, "_WORKER_WRITERS", writers)
    monkeypatch.setattr(slot_mod, "_WORKER_RAW", {})
    monkeypatch.setattr(slot_mod, "_WORKER_STATE", {"setup": setup})

    result = slot_mod._worker_process_and_write_gpu(ScaleLevel.L1.value, 8, 0)

    assert result.flushed_bytes == vol.nbytes + arrays[ScaleLevel.L1].nbytes
    np.testing.assert_array_equal(writers[ScaleLevel.L0].writes[0][1], vol)
    assert writers[ScaleLevel.L1].writes[0][1].any()


@pytest.mark.skipif(not _has_nvcomp(), reason="requires CUDA + nvidia.nvcomp")
@pytest.mark.parametrize(
    ("compression", "compression_shuffle"),
    [
        (Compression.BLOSC_LZ4, None),
        (Compression.BLOSC_LZ4, "noshuffle"),
        (Compression.BLOSC_ZSTD, None),
        (Compression.BLOSC_ZSTD, "noshuffle"),
        (Compression.ZSTD, None),
        (Compression.NONE, None),
    ],
)
def test_gpu_array_writer_roundtrip_and_incompressible_noise(
    tmp_path: Path,
    compression: Compression,
    compression_shuffle: Literal["noshuffle", "shuffle", "bitshuffle"] | None,
):
    rng = np.random.default_rng(99)
    vol = rng.integers(0, 65535, size=(64, 64, 64), dtype=np.uint16)
    cfg = WriterConfig(
        volume_shape=UIVec3D(z=64, y=64, x=64),
        voxel_size=UVec3D(z=1.0, y=0.5, x=0.5),
        max_level=ScaleLevel.L1,
        compression=compression,
        compression_shuffle=compression_shuffle,
        use_gpu=True,
    )
    suffix = f"{compression.value}_{compression_shuffle or 'default'}"
    target = _write_stack(tmp_path, f"gpu_{suffix}", cfg, vol, backend=ArrayWriter.Backend.GPU)
    np.testing.assert_array_equal(_read_level(target, 0), vol)


@pytest.mark.parametrize("compression", [Compression.BLOSC_LZ4, Compression.BLOSC_ZSTD])
def test_dataset_writer_defaults_blosc_shuffle_by_backend(tmp_path: Path, compression: Compression):
    cfg_default = WriterConfig(
        volume_shape=UIVec3D(z=64, y=64, x=64),
        voxel_size=UVec3D(z=1.0, y=0.5, x=0.5),
        max_level=ScaleLevel.L0,
        compression=compression,
    )
    _ = cfg_default.dataset  # pre-populate cached_property to verify invalidation on GPU override

    cfg_explicit = WriterConfig(
        volume_shape=UIVec3D(z=64, y=64, x=64),
        voxel_size=UVec3D(z=1.0, y=0.5, x=0.5),
        max_level=ScaleLevel.L0,
        compression=compression,
        compression_shuffle="bitshuffle",
    )

    ring = Ring.allocate(
        slots=2,
        prefix=f"shuffle_test_{compression.value}",
        batch_shape=cfg_default.batch_shape,
        max_level=cfg_default.max_level,
        dtype=cfg_default.dtype,
    )
    try:
        # GPU backend with default compression_shuffle=None -> byte-shuffle ('shuffle'), GPU fast-path compatible.
        gpu_ds = DatasetWriter(
            cfg_default, Local(target=tmp_path / f"gpu_def_{compression.value}"), ring, backend=ArrayWriter.Backend.GPU
        )
        gpu_ds.close()
        gpu_meta = Zarr3ArrayMeta.model_validate_json((gpu_ds.target / "0" / "zarr.json").read_text())
        gpu_blosc = json.loads((gpu_ds.target / "0" / "zarr.json").read_text())["codecs"][0]["configuration"]["codecs"][
            1
        ]["configuration"]
        assert gpu_blosc["shuffle"] == "shuffle"
        assert _parse_array_meta(gpu_meta).shuffle_flag == 0x01

        # CPU TS backend with default compression_shuffle=None -> 'bitshuffle'.
        ts_ds = DatasetWriter(
            cfg_default, Local(target=tmp_path / f"ts_def_{compression.value}"), ring, backend=ArrayWriter.Backend.TS
        )
        ts_ds.close()
        ts_blosc = json.loads((ts_ds.target / "0" / "zarr.json").read_text())["codecs"][0]["configuration"]["codecs"][
            1
        ]["configuration"]
        assert ts_blosc["shuffle"] == "bitshuffle"

        # GPU backend with explicit compression_shuffle='bitshuffle' preserves 'bitshuffle' (falls back to TS).
        exp_ds = DatasetWriter(
            cfg_explicit, Local(target=tmp_path / f"gpu_exp_{compression.value}"), ring, backend=ArrayWriter.Backend.GPU
        )
        exp_ds.close()
        exp_blosc = json.loads((exp_ds.target / "0" / "zarr.json").read_text())["codecs"][0]["configuration"]["codecs"][
            1
        ]["configuration"]
        assert exp_blosc["shuffle"] == "bitshuffle"
    finally:
        ring.close()


@pytest.mark.skipif(not is_gpu_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize(
    "reduction", [DownscaleType.GAUSSIAN, DownscaleType.MEAN, DownscaleType.MAX, DownscaleType.MIN]
)
def test_pyramids_3d_gpu_runs_all_reductions(reduction: DownscaleType):
    vol = np.random.default_rng(0).integers(0, 4096, size=(8, 16, 16), dtype=np.uint16)
    pyr = pyramids_3d_gpu(vol, ScaleLevel.L2, reduction=reduction)
    assert pyr[ScaleLevel.L1].shape == (4, 8, 8)
    assert pyr[ScaleLevel.L2].shape == (2, 4, 4)


def test_gpu_array_writer_falls_back_cleanly_without_nvcomp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("ome_zarr_writer.array.gpu._has_nvcomp", lambda: False)
    cfg = WriterConfig(
        volume_shape=UIVec3D(z=64, y=64, x=64),
        voxel_size=UVec3D(z=1.0, y=0.5, x=0.5),
        max_level=ScaleLevel.L0,
    )
    target = tmp_path / "fallback.ome.zarr"
    cfg.dataset.write_metadata(target)
    vol = np.arange(64 * 64 * 64, dtype=np.uint16).reshape(64, 64, 64)
    w = GPUArrayWriter()
    w.open(target / "0")
    w.write_slice(0, 0, vol)
    w.close()
    np.testing.assert_array_equal(_read_level(target, 0), vol)


@pytest.mark.parametrize(
    ("compression", "compression_shuffle"),
    [
        (Compression.GZIP, None),
        (Compression.BLOSC_ZSTD, "bitshuffle"),
        (Compression.BLOSC_LZ4, "bitshuffle"),
    ],
)
def test_gpu_array_writer_falls_back_to_ts_for_gzip_and_bitshuffle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    compression: Compression,
    compression_shuffle: Literal["noshuffle", "shuffle", "bitshuffle"] | None,
):
    monkeypatch.setattr("ome_zarr_writer.array.gpu._has_nvcomp", lambda: True)
    cfg = WriterConfig(
        volume_shape=UIVec3D(z=64, y=64, x=64),
        voxel_size=UVec3D(z=1.0, y=0.5, x=0.5),
        max_level=ScaleLevel.L0,
        compression=compression,
        compression_shuffle=compression_shuffle,
    )
    target = tmp_path / f"fb_{compression.value}_{compression_shuffle or 'default'}.ome.zarr"
    cfg.dataset.write_metadata(target)
    vol = np.arange(64 * 64 * 64, dtype=np.uint16).reshape(64, 64, 64)
    w = GPUArrayWriter()
    w.open(target / "0")
    try:
        assert w._spec is None
        assert isinstance(w._fallback, TSArrayWriter)
        w.write_slice(0, 0, vol)
    finally:
        w.close()
    np.testing.assert_array_equal(_read_level(target, 0), vol)


def test_filter_and_bin_2d_reused_device_buffer_handles_shrinking_bin_and_roi() -> None:
    """Changing gpu_bin_x / gpu_bin_y or shrinking ROI must keep reused GPU buffers C-contiguous."""
    large = np.full((144, 288), 500, dtype=np.uint16)
    for by, bx in ((1, 1), (3, 1), (3, 3), (8, 8), (1, 2), (2, 1)):
        out = filter_and_bin_2d(large, bin_y=by, bin_x=bx, pre_filter="median", filter_size=3, bin_mode="sum")
        assert out.shape == (144 // by, 288 // bx)
        assert int(out.max()) == min(65535, 500 * by * bx)

    small = np.full((48, 96), 250, dtype=np.uint16)
    out_small = filter_and_bin_2d(small, bin_y=2, bin_x=4, pre_filter="median", filter_size=3, bin_mode="mean")
    assert out_small.shape == (24, 24)
    assert int(out_small.max()) == 250
