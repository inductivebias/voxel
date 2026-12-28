/** Logarithmic mapping helpers for sliders over positive `[min, max]` ranges. */

export interface LogRange {
  readonly value: number;
  readonly min: number | null;
  readonly max: number | null;
  readonly step: number | null;
}

/** Whether `[min, max]` defines a valid strictly-positive logarithmic range. */
export function hasLogRange(range: Pick<LogRange, 'min' | 'max'>): range is { min: number; max: number } {
  return range.min != null && range.max != null && range.min > 0 && range.max > range.min;
}

/** Normalized [0, 1] position of `value` along a logarithmic `[min, max]` scale. */
export function logFraction(range: Pick<LogRange, 'value' | 'min' | 'max'>): number | null {
  if (Number.isNaN(range.value) || !hasLogRange(range)) return null;
  const clamped = Math.min(range.max, Math.max(range.min, range.value));
  return Math.min(1, Math.max(0, Math.log(clamped / range.min) / Math.log(range.max / range.min)));
}

function roundLogValue(raw: number, min: number, max: number, step: number | null): number {
  const sig = Number(raw.toPrecision(3));
  const snapped = step != null && step > 0 ? Math.round(sig / step) * step : sig;
  const clamped = Math.min(max, Math.max(min, snapped));
  return Number(clamped.toPrecision(6));
}

/** Convert a normalized [0, 1] log-slider position back into `[min, max]`. */
export function valueFromLogFraction(range: Pick<LogRange, 'min' | 'max' | 'step'>, fraction: number): number {
  if (!hasLogRange(range)) return NaN;
  const f = Math.min(1, Math.max(0, fraction));
  if (f === 0) return range.min;
  if (f === 1) return range.max;
  return roundLogValue(range.min * (range.max / range.min) ** f, range.min, range.max, range.step);
}

/** Multiplicative step (~12% per wheel notch) for Alt+scroll on a logarithmic slider, never sticking at small values. */
export function stepLogNumber(range: LogRange, direction: 1 | -1): number {
  if (!hasLogRange(range)) return NaN;
  if (Number.isNaN(range.value)) return direction > 0 ? range.min : range.max;
  const rounded = roundLogValue(range.value * 10 ** (direction / 20), range.min, range.max, range.step);
  if (rounded === range.value && range.step != null && range.step > 0) {
    return Number(Math.min(range.max, Math.max(range.min, range.value + direction * range.step)).toPrecision(6));
  }
  return rounded;
}
