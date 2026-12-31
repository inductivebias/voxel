import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  buildCalibrationStrips,
  calibratedPreviewAlignment,
  calibrationOffsets,
  calibrationOpticsMismatch,
  DEFAULT_FREE_RUN_DWELL_MS,
  effectiveFrameAreaUm,
  effectiveScanMode,
  effectiveSensorPixelSizeUm,
  forcedFreeRunCameras,
  freeRunTiming,
  recommendedFreeRunDwellMs,
  roundScanEnd,
  scanTimingWarnings,
  updateRunEta
} from './planning.ts';

test('rounds fractional ranges upward relative to start', () => {
  assert.equal(roundScanEnd(6000, 8000, 2.4), 8001.6);
  assert.equal(roundScanEnd(6000, 8000, 1.17), 8000.7);
  assert.equal(roundScanEnd(5, 5.1, 2.4), 7.4);
});
test('preserves aligned endpoints despite floating point noise', () => {
  assert.equal(roundScanEnd(0.1, 0.4, 0.1), 0.4);
  assert.equal(roundScanEnd(6000, 7999.2, 2.4), 7999.2);
});
test('leaves invalid inputs for existing validation', () => {
  assert.equal(roundScanEnd(10, 5, 2.4), 5);
  assert.equal(roundScanEnd(0, 10, 0), 10);
});

test('warns when exposure or camera rate limit is exceeded at fastest scan speed', () => {
  const warnings = scanTimingWarnings(1 / 150, 0.05, [
    { cameraId: 'camera_1', exposureMs: 3.5, rateLimitHz: 133.3, sensorMode: 'Sensitivity' }
  ]);
  assert.equal(warnings.length, 1);
  assert.match(warnings[0], /exceeds its 133\.3 Hz limit in Sensitivity mode/);

  const expWarnings = scanTimingWarnings(1 / 300, 0.05, [
    { cameraId: 'camera_1', exposureMs: 3.5, rateLimitHz: 500, sensorMode: 'Speed' }
  ]);
  assert.equal(expWarnings.length, 1);
  assert.match(expWarnings[0], /exposure \(3\.5 ms\) must be shorter than 3\.17 ms/);

  assert.deepEqual(
    scanTimingWarnings(1 / 250, 0.05, [
      { cameraId: 'camera_1', exposureMs: 2.5, rateLimitHz: 500, sensorMode: 'Speed' }
    ]),
    []
  );
});

test('free-run timing derives speed from dwell and frames per plane from each camera rate limit', () => {
  // 1.1 um planes every 3 ms: about 0.37 mm/s, and 1 kHz frames give 3 per plane.
  const timing = freeRunTiming(1.1, 3, 0.05, [
    { cameraId: 'camera_1', rateLimitHz: 1000 },
    { cameraId: 'camera_2', rateLimitHz: null }
  ]);
  assert.ok(timing);
  assert.ok(Math.abs(timing.speed - 1100 / 3) < 1e-9);
  assert.deepEqual(timing.cameras, [
    { cameraId: 'camera_1', framesPerPlane: 3 },
    { cameraId: 'camera_2', framesPerPlane: null }
  ]);
  assert.deepEqual(timing.warnings, []);
});

test('free-run timing warns under two frames per plane and when frames outlast the shortest plane', () => {
  const few = freeRunTiming(1.1, 3, 0.05, [{ cameraId: 'camera_1', rateLimitHz: 600 }]);
  assert.match(few?.warnings[0] ?? '', /1\.8 raw frames per plane, under 2/);
  const slow = freeRunTiming(1.1, 3, 0.05, [{ cameraId: 'camera_1', rateLimitHz: 340 }]);
  assert.match(slow?.warnings[0] ?? '', /not below the 2\.86 ms shortest plane period/);
  assert.equal(freeRunTiming(1.1, 0, 0.05, []), null);
});

test('recommendedFreeRunDwellMs produces clean zero-warning dwell times across camera speeds', () => {
  assert.equal(recommendedFreeRunDwellMs([]), DEFAULT_FREE_RUN_DWELL_MS);

  // 625 Hz Tucsen (~1.6 ms frame) -> 2 * 1.05 * 1.6 = 3.36 ms -> 3.5 ms, zero warnings.
  const fastDwell = recommendedFreeRunDwellMs([{ rateLimitHz: 625 }], 0.05);
  assert.equal(fastDwell, 3.5);
  assert.deepEqual(freeRunTiming(0.5, fastDwell, 0.05, [{ cameraId: 'camera_1', rateLimitHz: 625 }])?.warnings, []);

  // Multi-camera picks the slower camera (10 ms exposure fallback vs 625 Hz rate limit) -> 21 ms -> 21 ms.
  const dualDwell = recommendedFreeRunDwellMs([{ rateLimitHz: 625 }, { exposureMs: 10 }], 0.05);
  assert.equal(dualDwell, 21);
  assert.deepEqual(
    freeRunTiming(0.5, dualDwell, 0.05, [
      { cameraId: 'camera_1', rateLimitHz: 625 },
      { cameraId: 'camera_2', rateLimitHz: 100 }
    ])?.warnings,
    []
  );

  // Respects stage max speed when spacing is large relative to frame period.
  const stageLimited = recommendedFreeRunDwellMs([{ rateLimitHz: 1000 }], 0.05, {
    spacingUm: 100,
    maxSpeedUmS: 10_000
  });
  assert.equal(stageLimited, 11);
});

test('updateRunEta counts down smoothly during stalls and adapts without spiking on early overhead', () => {
  const start = 1_000_000;
  // Seed from planned 100 s duration at t = 0.
  let state = updateRunEta(null, {
    runId: 'run-1',
    startedMs: start,
    nowMs: start,
    completedVolumes: 0,
    totalVolumes: 4,
    progress: 0,
    plannedDurationS: 100
  });
  assert.ok(state);
  assert.equal(state.estimatedEndMs, start + 100_000);

  // During dark frames + first 2% progress at t = 15 s, stays anchored to planned ETA instead of spiking to 750 s.
  state = updateRunEta(state, {
    runId: 'run-1',
    startedMs: start,
    nowMs: start + 15_000,
    completedVolumes: 0,
    totalVolumes: 4,
    progress: 0.02,
    plannedDurationS: 100
  });
  assert.ok(state);
  assert.equal(state.estimatedEndMs, start + 100_000);

  // When progress stalls during a 10 s GPU compression flush, estimatedEndMs does not drift upward.
  const duringFlush = updateRunEta(state, {
    runId: 'run-1',
    startedMs: start,
    nowMs: start + 25_000,
    completedVolumes: 0,
    totalVolumes: 4,
    progress: 0.02,
    plannedDurationS: 100
  });
  assert.equal(duringFlush, state);

  // As volumes complete at 30 s/vol (120 s actual vs 100 s planned), ETA converges smoothly toward 120 s.
  for (let vol = 1; vol <= 3; vol++) {
    state = updateRunEta(state, {
      runId: 'run-1',
      startedMs: start,
      nowMs: start + vol * 30_000,
      completedVolumes: vol,
      totalVolumes: 4,
      progress: vol / 4,
      plannedDurationS: 100
    });
  }
  assert.ok(state);
  assert.ok(state.estimatedEndMs > start + 110_000 && state.estimatedEndMs <= start + 120_000);

  // A new runId resets the smoother cleanly.
  const next = updateRunEta(state, {
    runId: 'run-2',
    startedMs: start + 200_000,
    nowMs: start + 200_000,
    completedVolumes: 0,
    totalVolumes: 1,
    progress: 0,
    plannedDurationS: 50
  });
  assert.ok(next);
  assert.equal(next.estimatedEndMs, start + 250_000);
});

test('buildCalibrationStrips and calibrationOffsets round-trip independent X, Y, Z shifts', () => {
  const strips = buildCalibrationStrips({ xStart: 4750, xEnd: 5250, y: 300, z: 40 }, { x: 80, y: 120, z: 60 });
  assert.deepEqual(strips, [
    { y: 300, z: 40, x_start: 4750, x_end: 5250 },
    { y: 420, z: 40, x_start: 4750, x_end: 5250 },
    { y: 300, z: 100, x_start: 4750, x_end: 5250 },
    { y: 300, z: 40, x_start: 4830, x_end: 5330 },
    { y: 300, z: 40, x_start: 4750, x_end: 5250 }
  ]);
  assert.deepEqual(calibrationOffsets(strips), { x: 80, y: 120, z: 60 });
});

test('effectiveSensorPixelSizeUm prefers calibrated pixel sizes and detects optics mismatch', () => {
  const theoreticalDet = { magnification: 32.8, tube_lens: 'mamiya_300', calibrated_pixel_size_um: null };
  const theo = effectiveSensorPixelSizeUm(theoreticalDet, { x: 5.5, y: 5.5 });
  assert.equal(theo?.source, 'theoretical');
  assert.ok(Math.abs((theo?.x ?? 0) - 5.5 / 32.8) < 1e-9);
  assert.equal(calibrationOpticsMismatch(theoreticalDet, { o3: 'olympus_20x' }), false);

  const calibratedDet = {
    magnification: 32.8,
    tube_lens: 'mamiya_300',
    calibrated_pixel_size_um: {
      row_um: 0.1804,
      col_um: 0.1739,
      calibration_id: 'stage-camera-20261230-224611',
      o3: 'olympus_20x',
      tube_lens: 'mamiya_300'
    }
  };
  const meas = effectiveSensorPixelSizeUm(calibratedDet, { x: 5.5, y: 5.5 });
  assert.deepEqual(meas, { x: 0.1739, y: 0.1804, source: 'calibrated' });
  assert.equal(calibrationOpticsMismatch(calibratedDet, { o3: 'olympus_20x' }), false);
  assert.equal(calibrationOpticsMismatch(calibratedDet, { o3: 'nikon_25x' }), true);
  assert.equal(calibrationOpticsMismatch({ ...calibratedDet, tube_lens: 'mamiya_200' }, { o3: 'olympus_20x' }), true);

  // Frame area scales by calibrated pixel size rather than theoretical magnification.
  const area = effectiveFrameAreaUm({ x: 5500, y: 5500 }, { x: 5.5, y: 5.5 }, calibratedDet);
  assert.ok(area && Math.abs(area.x - 173.9) < 1e-6 && Math.abs(area.y - 180.4) < 1e-6);
});

test('effectiveScanMode respects per-task override and forcedFreeRunCameras detects free_run init', () => {
  assert.equal(effectiveScanMode({ mode: null }, { mode: 'free_run' }), 'free_run');
  assert.equal(effectiveScanMode({ mode: 'triggered' }, { mode: 'free_run' }), 'triggered');
  assert.equal(effectiveScanMode({ mode: 'free_run' }, { mode: 'triggered' }), 'free_run');
  assert.equal(effectiveScanMode(undefined, undefined), 'triggered');

  const hal = {
    devices: {},
    nodes: {
      cam_node_1: {
        kind: 'subprocess' as const,
        devices: { camera_1: { target: 'tucsen', init: { free_run: true } } }
      },
      cam_node_2: {
        kind: 'subprocess' as const,
        devices: { camera_2: { target: 'kinetix', init: {} } }
      }
    }
  };
  assert.deepEqual(forcedFreeRunCameras(hal, ['camera_1', 'camera_2']), ['camera_1']);
  assert.deepEqual(forcedFreeRunCameras(hal, ['camera_2']), []);
});

test('calibratedPreviewAlignment projects 3D inter-camera offset, ROI shift, and relative roll into 2D preview space', () => {
  const detection = {
    camera_1: {
      calibrated_pixel_size_um: {
        row_um: 0.18187,
        col_um: 0.17338,
        sensor_to_stage: [
          [0.072376, -0.0048],
          [-0.011366, 0.173312],
          [0.16646, -0.000705]
        ]
      }
    },
    camera_2: {
      calibrated_pixel_size_um: {
        row_um: 0.31678,
        col_um: 0.29941,
        sensor_to_stage: [
          [0.125019, -0.00438],
          [-0.029111, 0.299281],
          [0.289605, 0.007567]
        ],
        reference_camera: 'camera_1',
        offset_center_um: [10.0995, 4.5634, 24.4149]
      }
    }
  };
  const sensors: Record<
    string,
    { roi: { x: number; y: number; w: number; h: number }; sensorSizePx: { x: number; y: number } }
  > = {
    camera_1: { roi: { x: 0, y: 0, w: 4608, h: 3072 }, sensorSizePx: { x: 4608, y: 3072 } },
    camera_2: { roi: { x: 0, y: 856, w: 3200, h: 1400 }, sensorSizePx: { x: 3200, y: 3200 } }
  };

  // Single-camera preview stays centered.
  const single = calibratedPreviewAlignment(['camera_2'], detection, (id) => sensors[id]);
  assert.deepEqual(single.get('camera_2'), { offsetXUm: 0, offsetYUm: 0, fineRotationDeg: 0 });

  // Dual-camera preview applies whole-sensor offset + Kinetix ROI shift (-44 px) + ~+1.77 deg CW roll.
  const dual = calibratedPreviewAlignment(['camera_1', 'camera_2'], detection, (id) => sensors[id]);
  assert.deepEqual(dual.get('camera_1'), { offsetXUm: 0, offsetYUm: 0, fineRotationDeg: 0 });
  const c2 = dual.get('camera_2')!;
  assert.ok(Math.abs(c2.offsetXUm - 6.64) < 0.05, `expected ~6.64, got ${c2.offsetXUm}`);
  assert.ok(Math.abs(c2.offsetYUm - 12.66) < 0.05, `expected ~12.66, got ${c2.offsetYUm}`);
  assert.ok(Math.abs(c2.fineRotationDeg - 1.77) < 0.05, `expected ~1.77 deg, got ${c2.fineRotationDeg}`);
});
