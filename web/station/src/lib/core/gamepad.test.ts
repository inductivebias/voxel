import assert from 'node:assert/strict';
import { test } from 'node:test';

import { JOG_SPEEDS, jogVector, type StageAxisMapping } from './gamepad.ts';

const DEFAULT_MAPPING: StageAxisMapping = { h: 'x', v: 'y', w: 'z' };
const jog = (axes: number[], mapping: StageAxisMapping = DEFAULT_MAPPING, speedScale = 1) => {
  const v = jogVector(axes, mapping, speedScale);
  return [v.x + 0, v.y + 0, v.z + 0];
};

test('dead zone, missing axes, and unused right-X produce zero', () => {
  assert.deepEqual(jog([0.05, -0.08, 1, 0.1]), [0, 0, 0]);
  assert.deepEqual(jog([]), [0, 0, 0]);
});

test('directions match Voxel stage view axes', () => {
  assert.deepEqual(jog([1, 0, 0, 0]), [1, 0, 0]);
  assert.deepEqual(jog([0, -1, 0, 0]), [0, 1, 0]);
  assert.deepEqual(jog([0, 0, 0, -1]), [0, 0, 1]);
});

test('remapped stage view axes route left stick to h/v and right stick to w', () => {
  const xScanMapping: StageAxisMapping = { h: 'z', v: 'x', w: 'y' };
  // Left stick right (+h) -> z
  assert.deepEqual(jog([1, 0, 0, 0], xScanMapping), [0, 0, 1]);
  // Left stick up (+v) -> x
  assert.deepEqual(jog([0, -1, 0, 0], xScanMapping), [1, 0, 0]);
  // Right stick up (+w) -> y
  assert.deepEqual(jog([0, 0, 0, -1], xScanMapping), [0, 1, 0]);
});

test('speed presets retain previous slow as medium and add a tenfold slower setting', () => {
  const [slow, med, fast] = JOG_SPEEDS;
  assert.equal(slow.id, 'slow');
  assert.equal(med.id, 'med');
  assert.equal(fast.id, 'fast');
  assert.ok(Math.abs(fast.scale / slow.scale - 30) < 1e-12);
  assert.ok(Math.abs(med.scale / slow.scale - 10) < 1e-12);
  assert.deepEqual(jog([1, 0, 0, 0], DEFAULT_MAPPING, slow.scale), [1 / 30, 0, 0]);
  assert.deepEqual(jog([0, 0, 0, -1], DEFAULT_MAPPING, med.scale), [0, 0, 1 / 3]);
});

test('response curve is slow near center, monotonic, and bounded on diagonals', () => {
  const [small] = jog([0.22, 0, 0, 0]);
  const [mid] = jog([0.5, 0, 0, 0]);
  assert.ok(small > 0 && small < 0.05 && mid < 0.3);
  const [dx, dy] = jog([1, 1, 0, 0]);
  assert.ok(Math.hypot(dx, dy) <= 1 + 1e-12);
});
