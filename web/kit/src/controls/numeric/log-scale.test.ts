import assert from 'node:assert/strict';
import { test } from 'node:test';

import { hasLogRange, logFraction, stepLogNumber, valueFromLogFraction } from './log-scale.ts';

test('validates strictly positive ranges and maps endpoints and midpoints logarithmically', () => {
  assert.equal(hasLogRange({ min: 0, max: 100 }), false);
  assert.equal(hasLogRange({ min: -1, max: 10 }), false);
  assert.equal(hasLogRange({ min: 0.002, max: 10000 }), true);

  assert.equal(logFraction({ value: 1, min: 1, max: 1000 }), 0);
  assert.equal(logFraction({ value: 1000, min: 1, max: 1000 }), 1);
  assert.ok(Math.abs((logFraction({ value: 10, min: 1, max: 1000 }) ?? 0) - 1 / 3) < 1e-12);
  assert.equal(logFraction({ value: 5, min: 0, max: 100 }), null);
});

test('converts fractions back to clean values respecting step and bounds', () => {
  const range = { min: 0.002, max: 10000, step: 0.001 };
  assert.equal(valueFromLogFraction(range, 0), 0.002);
  assert.equal(valueFromLogFraction(range, 1), 10000);
  const mid = valueFromLogFraction({ min: 1, max: 100, step: 0.1 }, 0.5);
  assert.equal(mid, 10);
});

test('multiplicative stepping advances monotonically and never sticks near small min with coarse step', () => {
  const atMin = { value: 0.002, min: 0.002, max: 10000, step: 0.001 };
  const up = stepLogNumber(atMin, 1);
  assert.ok(up > atMin.value, `expected ${up} > ${atMin.value}`);
  assert.equal(up, 0.003);

  const atMid = { value: 50, min: 0.002, max: 10000, step: 0.001 };
  assert.ok(stepLogNumber(atMid, 1) > 50);
  assert.ok(stepLogNumber(atMid, -1) < 50);
});
