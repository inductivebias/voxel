# Voxel Reslice & `lm-1` Testing — Agent Handoff Plan

## 1. Current State (All 16 PRs 100% Green on CI)

The original 4 stacked PRs in `inductivebias/voxel` (`#57`, `#59`, `#60`, `#61`) have been **closed** and replaced by **16 small, reviewable PRs (`#62`–`#77`)** authored by **Josh Morgan** (`josh-l-morgan` / `Josh Morgan <josh@flourishlabs.ai>`).

A second review + refactor pass has also been completed across Track B (`#68`–`#77`) to fix 5 microscope bugs/nits and deduplicate ~300+ LOC, and a combined **`test/lm1-stack`** integration branch (`ac4c6a7a`) has been pushed so Josh can test the entire stack in one checkout on `lm-1`.

> [!NOTE]
> Every PR `#62`–`#77` currently passes all GitHub Actions checks (`Python lint & types`, `Python tests`, `Web`, and `writer-and-capture` where triggered).

---

## 2. PR Stack & Branch Map

### Track A — Independent PRs (all based on `refactor/free-run-trim`)

| PR | Branch | Head SHA | Scope | CI |
| :--- | :--- | :--- | :--- | :--- |
| **#62** | `fix/tucsen-exposure-start` | `7d169bdc` | Tucsen `TRIG.OUT1` 100 µs `ExposureStart` pulse (fixes 1-frame offset) | Green |
| **#63** | `feat/tucsen-metadata` | `d22c0758` | Expose `serial`, `model`, `sensor_readout` on `TucsenGenTLCamera` | Green |
| **#64** | `feat/per-task-clocking-mode` | `368ee2b4` | Per-task Free-run / TTL-triggered clocking mode + `free_run=true` guard | Green |
| **#65** | `docs/stage-camera-handoff` | `5ff47543` | Field-scale and transform-tracker handoff docs | Green |
| **#66** | `feat/preview-histogram-controls` | `9d8a6741` | Histogram Min/Max rescale button + drag-to-stretch resize handles | Green |
| **#67** | `feat/daq-live-free-run-delta` | `1e9ea9c0` | Incremental live free-run DAQ timing delta reader | Green |

### Track B — Stacked Calibration & GPU Resampling Chain

```mermaid
flowchart TD
    base["refactor/free-run-trim"]
    p68["#68 feat/stage-camera-core"]
    p69["#69 feat/stage-camera-keystone"]
    p70["#70 feat/stage-camera-intercamera-offset"]
    p71["#71 feat/stage-camera-html-report"]
    p72["#72 feat/stage-camera-task-ui"]
    p73["#73 feat/stage-camera-accept"]
    p74["#74 feat/preview-calibrated-alignment"]
    p75["#75 feat/calibrated-resample-v2"]
    p76["#76 feat/direct-gpu-resample-v2"]
    p77["#77 perf/gpu-resample-speedup-v2"]

    base --> p68 --> p69 --> p70 --> p71 --> p72 --> p73
    p73 --> p74
    p73 --> p75 --> p76 --> p77
```

| PR | Base ← Head | Head SHA | Scope | CI |
| :--- | :--- | :--- | :--- | :--- |
| **#68** | `refactor/free-run-trim` ← `feat/stage-camera-core` | `9c81a8f3` | Encoder-pinned stage-to-camera affine solver, `_cycle_consensus`, JSON CLI | Green |
| **#69** | `feat/stage-camera-core` ← `feat/stage-camera-keystone` | `6bcc36fa` | Quadratic sensor-plane keystone model + 17×17 displacement grid | Green |
| **#70** | `feat/stage-camera-keystone` ← `feat/stage-camera-intercamera-offset` | `89b32c99` | 3D inter-camera offset solver across multi-camera strips | Green |
| **#71** | `feat/stage-camera-intercamera-offset` ← `feat/stage-camera-html-report` | `a748dfae` | Standalone HTML calibration report + `PairPictures` / composites | Green |
| **#72** | `feat/stage-camera-html-report` ← `feat/stage-camera-task-ui` | `ee4f947b` | Calibration task runner, TTL pass support, Run page reports UI | Green |
| **#73** | `feat/stage-camera-task-ui` ← `feat/stage-camera-accept` | `4f1c742f` | Accept calibrated pixel sizes, optics matrix, offsets into `config.yaml` & `scan.json` | Green |
| **#74** | `feat/stage-camera-accept` ← `feat/preview-calibrated-alignment` | `6c002bab` | Live WebGPU preview alignment (3D offset, ROI shift, relative roll) | Green |
| **#75** | `feat/stage-camera-accept` ← `feat/calibrated-resample-v2` | `5b255ef0` | Calibrated affine/keystone/offset in live & CLI resampling + reverse-pass fix | Green |
| **#76** | `feat/calibrated-resample-v2` ← `feat/direct-gpu-resample-v2` | `0d5fe88f` | Straight-to-GPU in-flight preprocessing + resampling + 2D `tform_track.json` | Green |
| **#77** | `feat/direct-gpu-resample-v2` ← `perf/gpu-resample-speedup-v2` | `10cc4295` | Zero-atomic bilinear gather kernel, worker-thread pinned H2D, `_CudaSlotRingBase` | Green |

### Combined Testing Branch (NOT a PR)
- **`test/lm1-stack`** (`ac4c6a7a`, pushed to `origin`): Merges `#77` + `#74` + all of Track A (`#62`–`#67`).
- **Never open a PR from `test/lm1-stack`** — it is strictly a disposable integration branch for `lm-1` testing. Rebuild/re-merge it whenever any PR branch changes.

---

## 3. Environment, Identity & Toolchains

- **Local scratch clone:** `/Users/jm/.gemini/antigravity/scratch/voxel` (currently checked out on `test/lm1-stack`).
- **Mandatory git author / GitHub identity:**
  - `user.name = "Josh Morgan"`
  - `user.email = "josh@flourishlabs.ai"`
  - `gh` authenticated as `josh-l-morgan` (always pass `-R inductivebias/voxel` or set default repo).
- **Python verification (`uv`):**
  ```bash
  uv run ruff check .
  uv run ruff format --check .
  uv run basedpyright src/vxl omezarr/src records/src drivers/src/vxl_drivers/cameras/tucsen_gentl.py
  uv run pytest ...
  ```
  *(Note: `uv sync --offline --all-packages --extra web` is already installed; `zaber_motion` optional extra is absent in `.venv`, which only affects `zaber.py`/`zaber_probe.py` if checking all of `drivers/src`.)*
- **Web verification (`node` v26 / `pnpm` 12 at `/opt/homebrew/bin`):**
  ```bash
  export PATH="/opt/homebrew/bin:$PATH"
  cd /Users/jm/.gemini/antigravity/scratch/voxel/web
  pnpm -r run check && pnpm -r run test
  ```
- **Git non-interactive rebase/merge:** Prefix with `GIT_EDITOR=true` to avoid editor failures.

---

## 4. Locked-In Design Decisions (Do Not Change Without Discussing With Josh)

1. **Keep `_cycle_consensus` / `_repair_inconsistent_pairs`** in `#68` (`stage_camera.py`): only triggers on `> 20 px` 2-hop loop discrepancies.
2. **HTML report + `PairPictures`** stays split into `#71` (`stage_camera_report.py`), cleanly separated from the core solver.
3. **Live-blink replay (`:cal_ref` / `:cal_other`)** was intentionally dropped.
4. **Keep `CalibratedPixelSize` (`calibrated_pixel_size_um`) as-is in `#73`**: avoids `lm-1` `config.yaml` churn and keeps run folders self-contained. Replacing it with a compact `tform/voxel/calibration.json` (omitting the 240 raw `block_shifts`) is deferred to a **post-stack follow-up PR**.
5. **Do not make changes with functional impact** without discussing them with Josh first.

---

## 5. `lm-1` Microscope Verification Checklist

Because local verification ran on macOS (no NVIDIA CUDA GPU, no Tucsen/Kinetix hardware), the following must be verified on `lm-1` using `test/lm1-stack`:

```bash
git fetch origin
git checkout -B test/lm1-stack origin/test/lm1-stack
```

1. **Tucsen `ExposureStart` + metadata (`#62`, `#63`):** Confirm 1-frame offset is gone in free-run DAQ capture and `serial` / `model` / `sensor_readout` populate in metadata.
2. **Per-task Clocking UI (`#64`):** Confirm `Free-run` vs `TTL-triggered` selector works on `run/[taskId]`, warns when a camera has `free_run: true`, and seeds `dwell_time_ms` when switching to `Free-run`.
3. **Stage-to-Camera Calibration + Accept (`#68`–`#73`):** Run a 5-strip calibration task, inspect the HTML report + expected-vs-calculated overlays, accept calibration into `config.yaml`, and verify preview ruler scale (`effectiveFrameAreaUm`).
4. **Live Dual-Camera WebGPU Preview Alignment (`#74`) & Histogram UI (`#66`):** Verify `camera_1` + `camera_2` align physically in live preview (offset, ROI shift, roll) and Min/Max + resize handles work smoothly.
5. **Calibrated Bidirectional Serpentine Resampling (`#75`, `#76`):**
   - Run a multi-tile serpentine scan (`+X` and `-X` passes) in both **offline/CLI resample** and **Straight-to-GPU** mode.
   - Verify `+X` and `-X` C1 volumes align in stage X (testing the new `CalibratedGeometry.low_scan_origin_um()` fix).
   - Verify `*.2d.ome.zarr/tform/voxel/tform_track.json` and `*.overview.ome.zarr/tform/voxel/tform_track.json` exist and have valid `3x3` `pixel_to_um` matrices (with negative scan step on reverse passes).
6. **GPU Speedup & Worker-Thread Pinned Memory (`#77`):**
   - Run `uv run pytest omezarr/tests/test_resample_gpu.py` on `lm-1` (with CUDA enabled!) to confirm `_CudaSlotRingBase` + bilinear gather + offline parity tests all pass on real GPU hardware.
   - Run a high-FPS Straight-to-GPU capture and confirm zero CUDA context errors, zero grab-thread stalls, and expected throughput.

---

## 6. Next-Agent Action Plan

### A. When `lm-1` Testing or PR Reviewers Request Changes
1. **Fix on the lowest owning PR branch** in Track A or Track B (never commit fixes only to `test/lm1-stack`).
2. **Cascade-rebase downstream Track B branches** if editing any PR `#68`–`#76`:
   - Rebase each child branch onto its updated parent (`GIT_EDITOR=true git rebase <parent>`).
   - Remember `#73` has **two** children: `#74` (`feat/preview-calibrated-alignment`) and `#75` (`feat/calibrated-resample-v2`).
3. **Run local Python + Web checks** on each modified branch before pushing.
4. **Force-push with `--force-with-lease`** for updated PR branches, then **rebuild and push `test/lm1-stack`** if Josh is still testing on `lm-1`.

### B. Merging Order (Once Approved)
1. **Track A (`#62`–`#67`)** can merge in any order into `refactor/free-run-trim`.
2. **Track B (`#68` → `#73`, then `#74` and `#75` → `#77`)** merges bottom-up. As each PR merges into `refactor/free-run-trim`, retarget its immediate child PR's base branch to `refactor/free-run-trim` via `gh pr edit <child> -R inductivebias/voxel --base refactor/free-run-trim`.
3. **Delete `test/lm1-stack`** from `origin` once testing is finished and PRs are merged.

### C. Deferred Post-Stack Follow-Up (Only After `#62`–`#77` Land)
- Introduce a compact `tform/voxel/calibration.json` (carrying affine/keystone/offset metadata without the 240 raw `block_shifts`) and optionally rename `CalibratedPixelSize` once `lm-1` config migration is convenient.
