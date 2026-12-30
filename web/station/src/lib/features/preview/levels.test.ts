import assert from 'node:assert/strict';
import { test } from 'node:test';

import { gpuBinSignalScale, scaleFixedLevels } from './levels.ts';

test('gpuBinSignalScale returns binX*binY for sum mode and 1 for averaging or non-summing modes', () => {
  assert.equal(gpuBinSignalScale('sum', 1, 3), 3);
  assert.equal(gpuBinSignalScale('sum', 2, 4), 8);
  assert.equal(gpuBinSignalScale('sum', 1, 1), 1);
  assert.equal(gpuBinSignalScale('mean', 1, 3), 1);
  assert.equal(gpuBinSignalScale('median', 3, 3), 1);
  assert.equal(gpuBinSignalScale('max', 2, 2), 1);
  assert.equal(gpuBinSignalScale(undefined, 3, 3), 1);
});

test('scaleFixedLevels scales fixed bounds consistently across sum binning transitions', () => {
  // 1x1 -> 3x1 sum triples fixed ADU window without premature 12-bit clipping.
  const summed = scaleFixedLevels({ low: 100, high: 2000 }, 1, 3);
  assert.deepEqual(summed, { low: 300, high: 6000 });

  // Switching back to 1x1 (or to mean binning) restores the exact original window.
  assert.deepEqual(scaleFixedLevels(summed, 3, 1), { low: 100, high: 2000 });

  // Unchanged scale (e.g., 1x1 -> 3x1 mean) preserves bounds verbatim.
  const original = { low: 120, high: 950 };
  assert.equal(scaleFixedLevels(original, 1, 1), original);

  // Clamps cleanly at uint16 ceiling while keeping low < high.
  assert.deepEqual(scaleFixedLevels({ low: 10000, high: 40000 }, 1, 3), { low: 30000, high: 65535 });
  assert.deepEqual(scaleFixedLevels({ low: 65535, high: 65535 }, 1, 3), { low: 65534, high: 65535 });
});
