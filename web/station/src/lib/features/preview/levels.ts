/** Pure helpers for scaling preview display levels across GPU binning mode changes. */

/**
 * Signal-intensity multiplier introduced by GPU spatial binning.
 * Summing `binX * binY` pixels increases pixel values by that factor; averaging/non-summing modes keep 1x.
 */
export function gpuBinSignalScale(mode: unknown, binX: unknown, binY: unknown): number {
  if (mode !== 'sum') return 1;
  const x = typeof binX === 'number' && Number.isFinite(binX) && binX > 1 ? Math.round(binX) : 1;
  const y = typeof binY === 'number' && Number.isFinite(binY) && binY > 1 ? Math.round(binY) : 1;
  return x * y;
}

/**
 * Rescale fixed ADU display bounds when a channel's GPU binning signal multiplier changes
 * (e.g., 1x1 -> 3x1 sum multiplies [low, high] by 3; switching back or to mean divides by 3).
 */
export function scaleFixedLevels(
  fixed: { low: number; high: number },
  prevScale: number,
  nextScale: number,
  maxValue = 65535
): { low: number; high: number } {
  if (
    !Number.isFinite(prevScale) ||
    !Number.isFinite(nextScale) ||
    prevScale <= 0 ||
    nextScale <= 0 ||
    prevScale === nextScale
  ) {
    return fixed;
  }
  const ratio = nextScale / prevScale;
  let low = Math.max(0, Math.min(maxValue, Math.round(fixed.low * ratio)));
  let high = Math.max(0, Math.min(maxValue, Math.round(fixed.high * ratio)));
  if (low >= high) {
    if (low < maxValue) high = low + 1;
    else low = Math.max(0, high - 1);
  }
  return { low, high };
}
