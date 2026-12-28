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

export interface FreeRunCameraFrames {
  cameraId: string;
  /** Raw frames the camera delivers while the stage crosses one plane; null while its rate limit is unknown. */
  framesPerPlane: number | null;
}

export interface FreeRunTiming {
  /** Stage speed in µm/s: sampling / dwell time. */
  speed: number;
  cameras: FreeRunCameraFrames[];
  warnings: string[];
}

export const DEFAULT_FREE_RUN_DWELL_MS = 2.5;

/**
 * Pick a clean, stable free-run dwell time (ms/plane) that guarantees >= 2 raw frames per plane
 * under `speedTolerance` (zero `freeRunTiming` warnings) while staying within stage max speed.
 */
export function recommendedFreeRunDwellMs(
  cameras: readonly { rateLimitHz?: number | null; exposureMs?: number | null }[],
  speedTolerance = 0.05,
  options?: { spacingUm?: number; maxSpeedUmS?: number | null }
): number {
  const margin = 1 + (Number.isFinite(speedTolerance) && speedTolerance >= 0 ? speedTolerance : 0.05);
  let slowestFrameMs = 0;
  for (const { rateLimitHz, exposureMs } of cameras) {
    if (typeof rateLimitHz === 'number' && Number.isFinite(rateLimitHz) && rateLimitHz > 0) {
      slowestFrameMs = Math.max(slowestFrameMs, 1000 / rateLimitHz);
    } else if (typeof exposureMs === 'number' && Number.isFinite(exposureMs) && exposureMs > 0) {
      slowestFrameMs = Math.max(slowestFrameMs, exposureMs);
    }
  }
  let targetMs = slowestFrameMs > 0 ? slowestFrameMs * 2 * margin : DEFAULT_FREE_RUN_DWELL_MS;
  const spacingUm = options?.spacingUm;
  const maxSpeedUmS = options?.maxSpeedUmS;
  if (
    typeof spacingUm === 'number' &&
    Number.isFinite(spacingUm) &&
    spacingUm > 0 &&
    typeof maxSpeedUmS === 'number' &&
    Number.isFinite(maxSpeedUmS) &&
    maxSpeedUmS > 0
  ) {
    targetMs = Math.max(targetMs, ((spacingUm * margin) / maxSpeedUmS) * 1000);
  }
  // Round upward to a clean, human-readable step so it always clears the 2-frames/plane threshold.
  const step = targetMs < 10 ? 0.5 : targetMs < 100 ? 1 : 5;
  return Number((Math.ceil(targetMs / step - 1e-9) * step).toFixed(3));
}

/**
 * Free-run X-Scan timing, mirroring the instrument's free-run planner: the dwell time sets the stage
 * speed, and each camera's acquisition rate limit sets its frame period. Warns when a plane would draw
 * on fewer than two raw frames, and more strongly when a frame interval is not below the shortest plane
 * period. Speed and DI-clock limits are checked by the instrument when the run starts.
 */
export function freeRunTiming(
  spacingUm: number,
  dwellMs: number,
  speedTolerance: number,
  cameras: readonly { cameraId: string; rateLimitHz?: number | null }[]
): FreeRunTiming | null {
  if (![spacingUm, dwellMs, speedTolerance].every(Number.isFinite) || spacingUm <= 0 || dwellMs <= 0) return null;
  const dwellS = dwellMs / 1000;
  const shortestPlaneMs = dwellMs / (1 + speedTolerance);
  const warnings: string[] = [];
  const frames = cameras.map(({ cameraId, rateLimitHz }) => {
    if (typeof rateLimitHz !== 'number' || !Number.isFinite(rateLimitHz) || rateLimitHz <= 0) {
      return { cameraId, framesPerPlane: null };
    }
    const frameMs = 1000 / rateLimitHz;
    const perPlane = dwellS * rateLimitHz;
    if (frameMs >= shortestPlaneMs) {
      warnings.push(
        `${cameraId} frame interval (${frameMs.toPrecision(3)} ms) is not below the ${shortestPlaneMs.toPrecision(3)} ms shortest plane period; some planes may start no frame`
      );
    } else if (perPlane < 2) {
      warnings.push(
        `${cameraId} gives ${perPlane.toPrecision(2)} raw frames per plane, under 2; each frame spreads across planes`
      );
    }
    return { cameraId, framesPerPlane: perPlane };
  });
  return { speed: spacingUm / dwellS, cameras: frames, warnings };
}
