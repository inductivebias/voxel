# MOBI → Upstream `main` Migration Plan

Base commit: `upstream/main` (`b78284bc`, `AllenNeuralDynamics/voxel` `main`)  
Source reference: `origin/mobi` (`fadcbb73`, `inductivebias/voxel` `mobi`)

## Ground Rules

- **`mobi` stays frozen** for production LM-1 imaging (only urgent hotfixes if needed).
- **Integration branch:** `feat/mobi-on-upstream-main` (branched from `upstream/main`). Each slice below should be developed on a short-lived child branch and merged into `feat/mobi-on-upstream-main` via PR.
- **Verification gate per slice:** Every slice must pass `uv run ruff check`, `uv run pytest -q --ignore=drivers/tests/hardware`, and (for UI slices) `pnpm check && pnpm test && pnpm build` before moving to the next slice.

---

## Slice 1 — Hardware Drivers (`drivers/`)

**Goal:** Port MOBI-specific driver capabilities into `upstream/main`'s `drivers/` package (which already includes per-thread device building from `b78284bc`).

- **Port from `mobi`:**
  - `drivers/src/vxl_drivers/cameras/teledyne.py` (Kinetix `acquisition_rate_limit_hz`, `ExposureMode` / `TriggerMode`, `pvcam_diagnose.py`)
  - `drivers/src/vxl_drivers/axes/zaber.py` (continuous-scan window triggers, encoder feedback, `prepare_continuous_scan` / `start_continuous_scan` / `finish_continuous_scan`)
  - `drivers/src/vxl_drivers/axes/fw212c.py` and `serial_discovery.py`
  - `drivers/src/vxl_drivers/lasers/luxx.py` and `obis/__init__.py` (reconcile MOBI changes with upstream `obis/__init__.py`)
  - Associated unit tests in `drivers/tests/`
- **Done when:** All `drivers/tests/` (excluding `hardware/`) pass on `feat/mobi-on-upstream-main`.

---

## Slice 2 — GPU OME-Zarr Writer & Spatial Preprocessing (`omezarr/`)

**Goal:** Port the GPU shard/pyramid writer onto `upstream/main`'s `omezarr/` (`dataset.py`, `sizing.py`, `slot.py`, `transfer.py`, `writer.py`).

- **Port from `mobi`:**
  - New modules: `array/gpu.py`, `deskew.py`, `preprocess.py`, `pyramid_gpu.py`
  - GPU fallback / VRAM+RAM sizing / compression level & shuffle support in `writer.py`, `slot.py`, `dataset.py`, `sizing.py`
  - Unit tests: `test_deskew.py`, `test_gpu_pipeline.py`, `test_batch_alignment.py`, plus updates to `test_async_flush.py` and `test_slot.py`
- **Done when:** `omezarr/tests/` pass and `GPUArrayWriter` tests pass on LM-1's GPU.

---

## Slice 3 — Continuous X-Scan, NI-DAQ, & Reliability Fixes (`instruments/spim/` & `src/vxl/`)

**Goal:** Port continuous-scan, NI-DAQ recording/reconciliation, dark-frame, and SNR/snapshot features onto `upstream/main`'s `instruments/spim/` and `src/vxl/devices/` architecture.

- **Port from `mobi`:**
  - **NI-DAQ & Recording:** `NiSignalGenerator` (`start_paced`, `_rollback_start_paced`, `GenerationCountDiscrepancy`), `SignalGeneratorController` (`_reset_after_error` recovery on `DaqError -88709`), `NiPositionRecorder` (`PassAssociator`, `RecordedPass`, active marker validation, encoder filter readback) adapted to `upstream/main`'s `src/vxl/devices/` + `instruments/spim/` split.
  - **Scan Planning & Execution:** `scanning.py` (NI digital filter gap fix skipping `10.24 µs`), `planning.py` (XY/Z-stack traversal), `_complete_trigger_loopbacks` (`len(lines) < len(cameras)`), explicit `target_frame_rate_hz` validation against `acquisition_rate_limit_hz`, before/after dark-frame tracking, and `scan.json` / `scan_failure.json` persistence.
  - **Camera / SNR:** GPU rectangular binning, laser-gated snapshot, and stationary SNR report (`snr.py`).
- **Done when:** All `instruments/spim/tests/` and `tests/` pass, including continuous-acquisition, scanning, and controller recovery tests.

---

## Slice 4 — Web Station UI & LM-1 `voxel.yaml` Cutover (`web/station/`)

**Goal:** Port MOBI UI features onto `upstream/main`'s decoupled feed/station `web/station/` app and migrate LM-1's station configuration.

- **Port from `mobi`:**
  - X-scan / XY-scan / XYZ-scan task editor (`run/[taskId]`) and `scanTimingWarnings` (exposure & `acquisition_rate_limit_hz` warnings in both task editor and ready checks)
  - Compression level/shuffle controls, compressed size estimate, and acquisition elapsed/remaining timers
  - Camera GPU binning and SNR diagnostics UI hooks
- **Station cutover:**
  - Create `voxel.yaml` and `instruments/full-setup-fast-cfx` config matching `upstream/main`'s schema (`72dc121d`) in a separate test run before switching `vxl.service` off `mobi`.
- **Done when:** `pnpm check && pnpm test && pnpm build` pass, and a dry-run + short live `250 Hz` test strip on LM-1 completes with clean `scan.json` and `ome.zarr` output.
