import type { AcquisitionTask, Bounds, CameraSamplingYZ, Point2D } from './types';

/** The MOBI oblique rig's reference sampling; seeds the first edit, never applied unless saved on the task. */
export function defaultCameraSamplingYZ(cameraId: string, index = 0): CameraSamplingYZ {
  const key = cameraId.trim().toLowerCase();
  return key.endsWith('2') || (!key.endsWith('1') && index === 1) ? { y: 0.293, z: 0.254 } : { y: 0.195, z: 0.169 };
}

export interface RegionBounds {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

/** Return the conservative FOV used to space positions for the selected profiles. */
export function planningFov(
  profileFovs: Readonly<Record<string, Readonly<Record<string, Bounds>>>>,
  profiles: readonly string[]
): [width: number, height: number] | null {
  const bounds = profiles.flatMap((profile) => Object.values(profileFovs[profile] ?? {}));
  const width = Math.min(...bounds.map((bound) => bound.max.x - bound.min.x));
  const height = Math.min(...bounds.map((bound) => bound.max.y - bound.min.y));
  return Number.isFinite(width) && width > 0 && Number.isFinite(height) && height > 0 ? [width, height] : null;
}

export function pointBounds(points: readonly Point2D[]): RegionBounds {
  return {
    minX: Math.min(...points.map(({ x }) => x)),
    minY: Math.min(...points.map(({ y }) => y)),
    maxX: Math.max(...points.map(({ x }) => x)),
    maxY: Math.max(...points.map(({ y }) => y))
  };
}

export function convexHull(points: readonly Point2D[]): Point2D[] {
  const ordered = [...points].sort((a, b) => a.x - b.x || a.y - b.y);
  const cross = (origin: Point2D, first: Point2D, second: Point2D) =>
    (first.x - origin.x) * (second.y - origin.y) - (first.y - origin.y) * (second.x - origin.x);
  const half = (input: readonly Point2D[]) => {
    const result: Point2D[] = [];
    for (const point of input) {
      while (result.length >= 2 && cross(result.at(-2)!, result.at(-1)!, point) <= 0) result.pop();
      result.push(point);
    }
    return result;
  };
  return [...half(ordered).slice(0, -1), ...half(ordered.toReversed()).slice(0, -1)];
}

export function rectanglePoints(region: RegionBounds): Point2D[] {
  return [
    { x: region.minX, y: region.minY },
    { x: region.maxX, y: region.minY },
    { x: region.maxX, y: region.maxY },
    { x: region.minX, y: region.maxY }
  ];
}

/** Remap points proportionally from their current bounds into new bounds. */
export function resizePointsToBounds(points: readonly Point2D[], bounds: RegionBounds): Point2D[] {
  const current = pointBounds(points);
  const width = current.maxX - current.minX;
  const height = current.maxY - current.minY;
  return points.map(({ x, y }) => ({
    x: bounds.minX + ((x - current.minX) / width) * (bounds.maxX - bounds.minX),
    y: bounds.minY + ((y - current.minY) / height) * (bounds.maxY - bounds.minY)
  }));
}

/** Create a task that acquires the supplied positions in their given order. */
export function createPositionTask(
  points: readonly Point2D[],
  profile: string,
  z: { start: number; end: number }
): AcquisitionTask {
  return {
    id: crypto.randomUUID().replaceAll('-', ''),
    xy: {
      mode: 'explicit_points',
      points: points.map((point) => ({ ...point })),
      overlap: { x: 0.1, y: 0.1 }
    },
    profiles: [profile],
    z: { type: 'fixed', ...z },
    traversal: 'custom',
    iteration: 'position_major'
  };
}

/** Create a rectangular area task using the compact default grid alignment. */
export function createAreaTask(
  region: RegionBounds,
  overlap: Point2D,
  profile: string,
  z: { start: number; end: number }
): AcquisitionTask {
  return {
    id: crypto.randomUUID().replaceAll('-', ''),
    xy: {
      mode: 'bounding_box',
      points: rectanglePoints(region),
      overlap
    },
    profiles: [profile],
    z: { type: 'fixed', ...z },
    traversal: 'snake_row',
    iteration: 'position_major'
  };
}

/** An encoder-paced sweep; the other two axes are held at this anchor. */
export function createLineTask(
  position: Point2D & { z: number },
  profile: string,
  axis: 'x' | 'y' | 'z' = 'x'
): AcquisitionTask {
  return {
    ...createPositionTask([{ x: position.x, y: position.y }], profile, { start: position.z, end: position.z }),
    scan: { axis, start: position[axis], end: position[axis] + 100, spacing: 0.5, runway_s: 1 }
  };
}

/** Snap the exclusive endpoint upward, relative to start, without float-noise extra steps. */
export function roundScanEnd(start: number, end: number, spacing: number): number {
  if (![start, end, spacing].every(Number.isFinite) || spacing <= 0 || end <= start) return end;
  const count = (end - start) / spacing;
  const nearest = Math.round(count);
  const steps = Math.max(1, Math.abs(count - nearest) <= 1e-9 * Math.max(1, count) ? nearest : Math.ceil(count));
  return Number((start + steps * spacing).toPrecision(15));
}

export interface ScanCameraTiming {
  cameraId: string;
  exposureMs?: number | null;
  rateLimitHz?: number | null;
  sensorMode?: string | null;
}

/**
 * Return human-readable warnings when a scan's fastest trigger cadence (including stage speed
 * tolerance) exceeds a camera's exposure time or SDK acquisition rate limit.
 */
export function scanTimingWarnings(
  periodS: number,
  speedTolerance: number,
  cameras: readonly ScanCameraTiming[]
): string[] {
  if (!Number.isFinite(periodS) || periodS <= 0 || !Number.isFinite(speedTolerance) || speedTolerance < 0) {
    return [];
  }
  const fastestPeriodMs = (1000 * periodS) / (1 + speedTolerance);
  const fastestRateHz = 1000 / fastestPeriodMs;
  const warnings: string[] = [];
  for (const { cameraId, exposureMs, rateLimitHz, sensorMode } of cameras) {
    if (typeof exposureMs === 'number' && Number.isFinite(exposureMs) && exposureMs >= fastestPeriodMs) {
      warnings.push(
        `${cameraId} exposure (${exposureMs} ms) must be shorter than ${fastestPeriodMs.toFixed(2)} ms at this frame rate and speed tolerance`
      );
    }
    if (
      typeof rateLimitHz === 'number' &&
      Number.isFinite(rateLimitHz) &&
      rateLimitHz > 0 &&
      fastestRateHz > rateLimitHz
    ) {
      const modeLabel = sensorMode ? ` in ${sensorMode} mode` : '';
      warnings.push(
        `${cameraId} fastest scan rate (${fastestRateHz.toFixed(1)} Hz) exceeds its ${rateLimitHz.toFixed(1)} Hz limit${modeLabel}`
      );
    }
  }
  return warnings;
}
