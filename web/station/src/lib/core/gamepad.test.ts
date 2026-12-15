import assert from 'node:assert/strict';
import { test } from 'node:test';

import { JOG_SPEEDS, jogVector } from './gamepad.ts';

const jog = (axes: number[], speedScale = 1) => {
  const v = jogVector(axes, speedScale);
  return [v.x + 0, v.y + 0, v.z + 0];
};

test('dead zone, missing axes, and unused right-X produce zero', () => {
  assert.deepEqual(jog([0.05, -0.08, 1, 0.1]), [0, 0, 0]);
  assert.deepEqual(jog([]), [0, 0, 0]);
});

test('left stick drives X/Y and right stick vertical drives Z', () => {
  assert.deepEqual(jog([1, 0, 0, 0]), [1, 0, 0]);
  assert.deepEqual(jog([0, -1, 0, 0]), [0, 1, 0]);
  assert.deepEqual(jog([0, 0, 0, -1]), [0, 0, 1]);
});

test('speed presets retain previous slow as medium and add a tenfold slower setting', () => {
  const [slow, med, fast] = JOG_SPEEDS;
  assert.equal(slow.id, 'slow');
  assert.equal(med.id, 'med');
  assert.equal(fast.id, 'fast');
  assert.ok(Math.abs(fast.scale / slow.scale - 30) < 1e-12);
  assert.ok(Math.abs(med.scale / slow.scale - 10) < 1e-12);
  assert.deepEqual(jog([1, 0, 0, 0], slow.scale), [1 / 30, 0, 0]);
  assert.deepEqual(jog([0, 0, 0, -1], med.scale), [0, 0, 1 / 3]);
});

test('response curve is slow near center, monotonic, and bounded on diagonals', () => {
  const [small] = jog([0.22, 0, 0, 0]);
  const [mid] = jog([0.5, 0, 0, 0]);
  assert.ok(small > 0 && small < 0.05 && mid < 0.3);
  const [dx, dy] = jog([1, 1, 0, 0]);
  assert.ok(Math.hypot(dx, dy) <= 1 + 1e-12);
});
