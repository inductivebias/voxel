import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  compressionRatio,
  estimateCompressedBytes,
  formatClock,
  parseMarginFraction,
  pyramidOverhead,
  scanTimingWarnings
} from './spim-timing.ts';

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

test('parses margin percentage and formats clocks and compressed estimates', () => {
  assert.equal(parseMarginFraction('5 %'), 0.05);
  assert.equal(parseMarginFraction(null, 0.05), 0.05);
  assert.equal(formatClock(65), '1:05');
  assert.equal(formatClock(3661), '1:01:01');
  assert.equal(compressionRatio({ compression: 'none', compression_level: 3 }), 1);
  assert.ok(pyramidOverhead(3) > 1.14);
  assert.ok(estimateCompressedBytes(1000, { compression: 'blosc.lz4', compression_level: 3, max_level: 0 }) < 1000);
});
