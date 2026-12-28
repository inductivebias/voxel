import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  DEFAULT_FREE_RUN_DWELL_MS,
  freeRunTiming,
  recommendedFreeRunDwellMs,
  roundScanEnd,
  scanTimingWarnings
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
