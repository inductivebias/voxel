import assert from 'node:assert/strict';
import { test } from 'node:test';

import { roundScanEnd, scanTimingWarnings } from './planning.ts';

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
