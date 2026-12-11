import assert from 'node:assert/strict';
import { test } from 'node:test';

import { roundScanEnd } from './planning.ts';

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
