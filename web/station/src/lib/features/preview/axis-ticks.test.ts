import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  channelRectInBoundingBox,
  computeAxisTicks,
  computeEdgeRanges,
  computePhysicalExtent,
  resolvePhysicalStageAxis,
  visibleImageWindow,
  zProjectionFactor
} from './axis-ticks.ts';

function assertClose(actual: number, expected: number, eps = 1e-6): void {
  assert.ok(Math.abs(actual - expected) <= eps, `expected ${actual} to be within ${eps} of ${expected}`);
}

test('resolves physical stage axes when labels permute logical axes', () => {
  const labels = { x: 'Z', y: 'Y', z: 'X' };
  assert.equal(resolvePhysicalStageAxis(labels, 'x'), 'z');
  assert.equal(resolvePhysicalStageAxis(labels, 'y'), 'y');
  assert.equal(resolvePhysicalStageAxis(labels, 'z'), 'x');
  assert.equal(resolvePhysicalStageAxis(undefined, 'y'), 'y');
});

test('computes z projection factor from oblique shear', () => {
  assert.equal(zProjectionFactor(null), 1);
  assert.equal(
    zProjectionFactor({ stage_axes: ['x', 'y', 'z'], offset: { x: 0, y: 0, z: 0 }, shear_xz: 0, shear_yz: 0 }),
    1
  );
  assertClose(
    zProjectionFactor({
      stage_axes: ['x', 'y', 'z'],
      offset: { x: 0, y: 0, z: 0 },
      shear_xz: Math.SQRT1_2,
      shear_yz: 0
    }),
    Math.SQRT1_2
  );
});

test('computes physical image extent from sensor frame area, magnification, rotation, and z projection', () => {
  const extent = computePhysicalExtent({ x: 4608 * 5.5, y: 1632 * 5.5 }, 32.8, 0, Math.SQRT1_2);
  assert.ok(extent);
  assertClose(extent.widthUm, (4608 * 5.5) / 32.8);
  assertClose(extent.heightSheetUm, (1632 * 5.5) / 32.8);
  assertClose(extent.heightZUm, ((1632 * 5.5) / 32.8) * Math.SQRT1_2);

  const rotated = computePhysicalExtent({ x: 4160, y: 2080 }, 20, 90, 1);
  assert.ok(rotated);
  assertClose(rotated.widthUm, 104);
  assertClose(rotated.heightZUm, 208);

  assert.equal(computePhysicalExtent({ x: 0, y: 100 }, 20), null);
  assert.equal(computePhysicalExtent({ x: 100, y: 100 }, 0), null);
});

test('computes centered absolute top/left and relative bottom/right ranges across zoom/pan', () => {
  const extent = { widthUm: 1000, heightZUm: 500, heightSheetUm: 500 };
  const full = computeEdgeRanges(extent, { x: 0, y: 0, w: 1, h: 1 }, { yUm: 2000, zUm: 300 });
  assert.deepEqual(full.absY, [1500, 2500]);
  assert.deepEqual(full.absZ, [50, 550]);
  assert.deepEqual(full.relY, [-500, 500]);
  assert.deepEqual(full.relZ, [-250, 250]);

  const zoomed = computeEdgeRanges(extent, { x: 0.25, y: 0.5, w: 0.5, h: 0.5 }, { yUm: 2000, zUm: 300 });
  assert.deepEqual(zoomed.absY, [1750, 2250]);
  assert.deepEqual(zoomed.absZ, [300, 550]);
  assert.deepEqual(zoomed.relY, [-250, 250]);
  assert.deepEqual(zoomed.relZ, [0, 250]);
});

test('always labels both corners, uses 3 decimals in mm, and generates 100/50/10 µm tiers', () => {
  const abs = computeAxisTicks(12500, 12740, 720, { anchorUm: 12500 });
  assert.equal(abs.unit, 'mm');
  assert.deepEqual(abs.ticks[0], { valueUm: 12500, frac: 0, tier: 'major', label: '12.500', isCorner: true });
  assert.deepEqual(abs.ticks.at(-1), { valueUm: 12740, frac: 1, tier: 'major', label: '12.740', isCorner: true });
  assert.equal(abs.ticks.find((t) => t.valueUm === 12510)?.tier, 'minor');
  assert.equal(abs.ticks.find((t) => t.valueUm === 12550)?.tier, 'medium');
  assert.equal(abs.ticks.find((t) => t.valueUm === 12600)?.label, '12.600');

  const rel = computeAxisTicks(-520, 520, 720, { anchorUm: 0, signed: true });
  assert.equal(rel.unit, 'µm');
  assert.deepEqual(rel.ticks[0], { valueUm: -520, frac: 0, tier: 'major', label: '-520', isCorner: true });
  assert.deepEqual(rel.ticks.at(-1), { valueUm: 520, frac: 1, tier: 'major', label: '+520', isCorner: true });
  assert.equal(rel.ticks.find((t) => t.valueUm === 0)?.label, '0');
  assert.equal(rel.ticks.find((t) => t.valueUm === 100)?.label, '+100');
  assert.equal(rel.ticks.find((t) => t.valueUm === 50)?.tier, 'medium');
  assert.equal(rel.ticks.find((t) => t.valueUm === 10)?.tier, 'minor');
});

test('keeps absolute ticks fixed on the world grid while shifting frac as the stage moves', () => {
  const extent = { widthUm: 400, heightZUm: 400, heightSheetUm: 400 };
  const viewport = { x: 0, y: 0, w: 1, h: 1 };

  const before = computeEdgeRanges(extent, viewport, { yUm: 200, zUm: 200 });
  const after = computeEdgeRanges(extent, viewport, { yUm: 225, zUm: 225 });
  assert.ok(before.absY && after.absY);

  const ticksBefore = computeAxisTicks(before.absY[0], before.absY[1], 400, { anchorUm: 0 });
  const ticksAfter = computeAxisTicks(after.absY[0], after.absY[1], 400, { anchorUm: 0 });

  const majorBefore = ticksBefore.ticks.find((t) => t.valueUm === 200 && !t.isCorner);
  const majorAfter = ticksAfter.ticks.find((t) => t.valueUm === 200 && !t.isCorner);
  assert.ok(majorBefore && majorAfter);
  assert.equal(majorBefore.label, '200');
  assert.equal(majorAfter.label, '200');
  assertClose(majorBefore.frac, 0.5);
  assertClose(majorAfter.frac, 175 / 400);

  // Moving the stage +25 µm shifts the 200 µm tick left by 25/400 of the frame.
  assertClose(majorBefore.frac - majorAfter.frac, 25 / 400);

  // All non-corner ticks remain exact multiples of 10 µm.
  for (const tick of ticksAfter.ticks) {
    if (!tick.isCorner) assert.equal(Math.round(tick.valueUm) % 10, 0);
  }
});

test('labels pixel extents in px and never switches to mm', () => {
  const ticks = computeAxisTicks(0, 2048, 720, { anchorUm: 0, pixels: true });
  assert.equal(ticks.unit, 'px');
  assert.equal(ticks.ticks.at(-1)?.label, '2048');
  assert.equal(computeAxisTicks(0, 0, 720, { pixels: true }).unit, 'px');
});

test('places a channel inside the bounding box the way the renderer does', () => {
  // A 1024x512 camera next to a 2048x2048 camera: centred, half width, quarter height.
  const box = { maxW: 2048, maxH: 2048 };
  assert.deepEqual(channelRectInBoundingBox({ rotationDeg: 0, sensorWidth: 1024, sensorHeight: 512 }, box), {
    x: 0.25,
    y: 0.375,
    w: 0.5,
    h: 0.25
  });
  // A quarter turn swaps the sensor axes.
  assert.deepEqual(channelRectInBoundingBox({ rotationDeg: 90, sensorWidth: 1024, sensorHeight: 512 }, box), {
    x: 0.375,
    y: 0.25,
    w: 0.25,
    h: 0.5
  });
  assert.equal(channelRectInBoundingBox({ rotationDeg: 0, sensorWidth: 0, sensorHeight: 512 }, box), null);

  // Physical display extents override rectangularly binned sensor pixel counts (e.g. gpu_bin_y = 3).
  const physBox = { maxW: 951.22, maxH: 951.22, physical: true };
  const rect = channelRectInBoundingBox(
    { rotationDeg: 0, sensorWidth: 4608, sensorHeight: 544, displayWidth: 772.68, displayHeight: 273.66 },
    physBox
  );
  assert.ok(rect);
  assertClose(rect.w, 772.68 / 951.22);
  assertClose(rect.h, 273.66 / 951.22);
  assertClose(rect.x, (1 - rect.w) / 2);
  assertClose(rect.y, (1 - rect.h) / 2);

  // Calibrated physical offset shifts the channel rect inside the union bounding box.
  const shiftedBox = { minX: -500, minY: -300, maxW: 1000, maxH: 600, physical: true };
  const shifted = channelRectInBoundingBox(
    {
      rotationDeg: 0,
      sensorWidth: 3200,
      sensorHeight: 1400,
      displayWidth: 900,
      displayHeight: 400,
      displayOffsetX: 50,
      displayOffsetY: 30
    },
    shiftedBox
  );
  assert.ok(shifted);
  assertClose(shifted.w, 0.9);
  assertClose(shifted.h, 400 / 600);
  assertClose(shifted.x, (50 - -500) / 1000 - 0.45);
  assertClose(shifted.y, (30 - -300) / 600 - 200 / 600);
});

test('clips the visible image window to the viewport', () => {
  const rect = { x: 0.25, y: 0.375, w: 0.5, h: 0.25 };
  const full = visibleImageWindow(rect, { x: 0, y: 0, w: 1, h: 1 });
  assert.deepEqual(full?.local, { x: 0, y: 0, w: 1, h: 1 });
  assert.deepEqual(full?.screen, rect);

  // Zoomed into the left half of the box: only the image's left half is visible, filling the right half.
  const zoomed = visibleImageWindow(rect, { x: 0, y: 0, w: 0.5, h: 1 });
  assert.deepEqual(zoomed?.local, { x: 0, y: 0, w: 0.5, h: 1 });
  assert.deepEqual(zoomed?.screen, { x: 0.5, y: 0.375, w: 0.5, h: 0.25 });

  assert.equal(visibleImageWindow(rect, { x: 0, y: 0, w: 0.2, h: 1 }), null);
});
