import type {
  AcquisitionTask,
  Bounds,
  CameraSamplingYZ,
  DetectionAssemblyConfig,
  DetectionOpticsConfig,
  HALConfig,
  LineScan,
  Point2D,
  ScanStrip,
  SensorROI,
  XYDefinition
} from './types';

const TASK_XY_LABELS: Record<XYDefinition['mode'], string> = {
  explicit_points: 'Positions',
  bounding_box: 'Area',
  convex_hull: 'Hull'
};

/** Short human-readable label for a task's acquisition kind. */
export function taskKindLabel(task: Pick<AcquisitionTask, 'kind' | 'scan' | 'xy'>): string {
  if (task.kind === 'stage_camera_calibration') return 'Stage calibration';
  if (task.scan?.overview) return '2D overview';
  if (task.scan?.strips?.length) return 'Scout ROI';
  if (task.scan?.z_stack) return 'XYZ-Scan';
  if (task.scan?.y_stack) return 'XY-Scan';
  if (task.scan) return 'X-Scan';
  return TASK_XY_LABELS[task.xy.mode];
}

export interface CalibrationOffsets {
  x: number;
  y: number;
  z: number;
}

/** Build the 5 stage-to-camera calibration strips: origin, +ΔY, +ΔZ, +ΔX, origin repeat. */
export function buildCalibrationStrips(
  origin: { xStart: number; xEnd: number; y: number; z: number },
  offsets: CalibrationOffsets
): ScanStrip[] {
  const { xStart, xEnd, y, z } = origin;
  return [
    { y, z, x_start: xStart, x_end: xEnd },
    { y: y + offsets.y, z, x_start: xStart, x_end: xEnd },
    { y, z: z + offsets.z, x_start: xStart, x_end: xEnd },
    { y, z, x_start: xStart + offsets.x, x_end: xEnd + offsets.x },
    { y, z, x_start: xStart, x_end: xEnd }
  ];
}

/** Read (ΔX, ΔY, ΔZ) offsets from a 5-strip calibration task's strips. */
export function calibrationOffsets(strips: readonly ScanStrip[] | null | undefined): CalibrationOffsets {
  if (!strips || strips.length < 4) return { x: 100, y: 100, z: 100 };
  const [origin, yStrip, zStrip, xStrip] = strips;
  return {
    x: Number((xStrip.x_start - origin.x_start).toFixed(3)),
    y: Number((yStrip.y - origin.y).toFixed(3)),
    z: Number((zStrip.z - origin.z).toFixed(3))
  };
}

/** Unbinned sample-space pixel size (µm/px): accepted calibration if present, else optical theoretical. */
export function effectiveSensorPixelSizeUm(
  det: Pick<DetectionAssemblyConfig, 'magnification' | 'calibrated_pixel_size_um'> | null | undefined,
  sensorPx: { x: number; y: number } | null | undefined
): { x: number; y: number; source: 'calibrated' | 'theoretical' } | null {
  if (!det) return null;
  const cal = det.calibrated_pixel_size_um;
  if (cal && cal.col_um > 0 && cal.row_um > 0) {
    return { x: cal.col_um, y: cal.row_um, source: 'calibrated' };
  }
  if (!sensorPx || !det.magnification || det.magnification <= 0) return null;
  return { x: sensorPx.x / det.magnification, y: sensorPx.y / det.magnification, source: 'theoretical' };
}

/** Whether an accepted calibration was taken under a different O3 objective or tube lens than currently installed. */
export function calibrationOpticsMismatch(
  det: Pick<DetectionAssemblyConfig, 'tube_lens' | 'calibrated_pixel_size_um'> | null | undefined,
  optics: Pick<DetectionOpticsConfig, 'o3'> | null | undefined
): boolean {
  const cal = det?.calibrated_pixel_size_um;
  if (!cal) return false;
  if (optics && cal.o3 != null && cal.o3 !== optics.o3) return true;
  if (cal.tube_lens != null && cal.tube_lens !== (det?.tube_lens ?? null)) return true;
  return false;
}

/** Sample-space ROI extent (µm) for a camera, using accepted calibrated pixel sizes when present. */
export function effectiveFrameAreaUm(
  areaUm: { x: number; y: number } | null | undefined,
  sensorPx: { x: number; y: number } | null | undefined,
  det: Pick<DetectionAssemblyConfig, 'magnification' | 'calibrated_pixel_size_um'> | null | undefined
): { x: number; y: number } | null {
  if (!areaUm || !det || areaUm.x <= 0 || areaUm.y <= 0 || det.magnification <= 0) return null;
  const cal = det.calibrated_pixel_size_um;
  if (cal && sensorPx && sensorPx.x > 0 && sensorPx.y > 0) {
    return { x: (areaUm.x * cal.col_um) / sensorPx.x, y: (areaUm.y * cal.row_um) / sensorPx.y };
  }
  return { x: areaUm.x / det.magnification, y: areaUm.y / det.magnification };
}

export interface PreviewChannelAlignment {
  /** Unrotated physical centre offset (µm) along reference camera +col (right) and +row (down). */
  offsetXUm: number;
  offsetYUm: number;
  /** Clockwise in-plane rotation (degrees) in screen (x right, y down) coordinates relative to reference camera. */
  fineRotationDeg: number;
}

function pinv3x2(m: readonly (readonly number[])[]): [[number, number, number], [number, number, number]] | null {
  if (m.length !== 3 || m.some((row) => row.length !== 2)) return null;
  const g00 = m[0][0] * m[0][0] + m[1][0] * m[1][0] + m[2][0] * m[2][0];
  const g01 = m[0][0] * m[0][1] + m[1][0] * m[1][1] + m[2][0] * m[2][1];
  const g11 = m[0][1] * m[0][1] + m[1][1] * m[1][1] + m[2][1] * m[2][1];
  const det = g00 * g11 - g01 * g01;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return null;
  const i00 = g11 / det;
  const i01 = -g01 / det;
  const i11 = g00 / det;
  return [
    [i00 * m[0][0] + i01 * m[0][1], i00 * m[1][0] + i01 * m[1][1], i00 * m[2][0] + i01 * m[2][1]],
    [i01 * m[0][0] + i11 * m[0][1], i01 * m[1][0] + i11 * m[1][1], i01 * m[2][0] + i11 * m[2][1]]
  ];
}

function roiCenterShiftPx(
  roi: SensorROI | null | undefined,
  sensor: { x: number; y: number } | null | undefined
): { dr: number; dc: number } {
  if (!roi || !sensor || sensor.x <= 0 || sensor.y <= 0) return { dr: 0, dc: 0 };
  return {
    dr: roi.y + roi.h / 2 - sensor.y / 2,
    dc: roi.x + roi.w / 2 - sensor.x / 2
  };
}

/**
 * Compute per-camera 2D physical preview alignment (centre offset in µm + small relative roll) from accepted
 * multi-camera calibration records, accounting for each camera's active sensor ROI.
 */
export function calibratedPreviewAlignment(
  activeIds: readonly string[],
  detection: Readonly<Record<string, Pick<DetectionAssemblyConfig, 'calibrated_pixel_size_um'> | undefined>>,
  sensorInfo: (cameraId: string) => { roi?: SensorROI | null; sensorSizePx?: { x: number; y: number } | null }
): Map<string, PreviewChannelAlignment> {
  const result = new Map<string, PreviewChannelAlignment>();
  for (const id of activeIds) result.set(id, { offsetXUm: 0, offsetYUm: 0, fineRotationDeg: 0 });
  if (activeIds.length < 2) return result;

  const activeSet = new Set(activeIds);
  const refsWithChildren = new Set<string>();
  for (const id of activeIds) {
    const cal = detection[id]?.calibrated_pixel_size_um;
    const refId = cal?.reference_camera;
    if (!refId || !activeSet.has(refId) || !cal?.offset_center_um || cal.offset_center_um.length !== 3) continue;
    const refCal = detection[refId]?.calibrated_pixel_size_um;
    const pinvRef = refCal?.sensor_to_stage ? pinv3x2(refCal.sensor_to_stage) : null;
    if (!refCal || !pinvRef) continue;
    refsWithChildren.add(refId);

    const { dr: drB, dc: dcB } = roiCenterShiftPx(sensorInfo(id).roi, sensorInfo(id).sensorSizePx);
    const aB = cal.sensor_to_stage;
    const hasAB = aB != null && aB.length === 3 && aB.every((row) => row.length === 2);
    const dp = [
      cal.offset_center_um[0] + (hasAB ? aB[0][0] * drB + aB[0][1] * dcB : 0),
      cal.offset_center_um[1] + (hasAB ? aB[1][0] * drB + aB[1][1] * dcB : 0),
      cal.offset_center_um[2] + (hasAB ? aB[2][0] * drB + aB[2][1] * dcB : 0)
    ];
    const drA = pinvRef[0][0] * dp[0] + pinvRef[0][1] * dp[1] + pinvRef[0][2] * dp[2];
    const dcA = pinvRef[1][0] * dp[0] + pinvRef[1][1] * dp[1] + pinvRef[1][2] * dp[2];

    let fineRotationDeg = 0;
    if (hasAB && cal.row_um > 0 && cal.col_um > 0 && refCal.row_um > 0 && refCal.col_um > 0) {
      // M_px = pinvRef @ A_b maps (dr_b, dc_b) -> (dr_a, dc_a); convert to physical (x=col_um, y=row_um) Jacobian J.
      const m00 = pinvRef[0][0] * aB[0][0] + pinvRef[0][1] * aB[1][0] + pinvRef[0][2] * aB[2][0];
      const m01 = pinvRef[0][0] * aB[0][1] + pinvRef[0][1] * aB[1][1] + pinvRef[0][2] * aB[2][1];
      const m10 = pinvRef[1][0] * aB[0][0] + pinvRef[1][1] * aB[1][0] + pinvRef[1][2] * aB[2][0];
      const m11 = pinvRef[1][0] * aB[0][1] + pinvRef[1][1] * aB[1][1] + pinvRef[1][2] * aB[2][1];
      const j00 = (refCal.col_um * m11) / cal.col_um;
      const j01 = (refCal.col_um * m10) / cal.row_um;
      const j10 = (refCal.row_um * m01) / cal.col_um;
      const j11 = (refCal.row_um * m00) / cal.row_um;
      const detJ = j00 * j11 - j01 * j10;
      const thetaDeg = (Math.atan2(j10 - j01, j00 + j11) * 180) / Math.PI;
      if (detJ > 0 && Number.isFinite(thetaDeg) && Math.abs(thetaDeg) <= 15) {
        fineRotationDeg = thetaDeg;
      }
    }

    result.set(id, {
      offsetXUm: dcA * refCal.col_um,
      offsetYUm: drA * refCal.row_um,
      fineRotationDeg
    });
  }

  for (const refId of refsWithChildren) {
    const refCal = detection[refId]?.calibrated_pixel_size_um;
    if (!refCal) continue;
    const { dr, dc } = roiCenterShiftPx(sensorInfo(refId).roi, sensorInfo(refId).sensorSizePx);
    result.set(refId, {
      offsetXUm: dc * refCal.col_um,
      offsetYUm: dr * refCal.row_um,
      fineRotationDeg: 0
    });
  }
  return result;
}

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
    scan: { axis, start: position[axis], end: position[axis] + 100, spacing: 0.5, runway_s: 0.3 }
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

/** Resolve a line scan's effective clocking mode (per-task override, else instrument default). */
export function effectiveScanMode(
  scan: Pick<LineScan, 'mode'> | null | undefined,
  wiring: Pick<NonNullable<HALConfig['continuous_scan']>, 'mode'> | null | undefined
): 'free_run' | 'triggered' {
  if (scan?.mode === 'free_run' || scan?.mode === 'triggered') return scan.mode;
  return wiring?.mode === 'free_run' ? 'free_run' : 'triggered';
}

/** Return camera IDs in `cameraIds` whose HAL device init forces `free_run: true` (cannot TTL-trigger). */
export function forcedFreeRunCameras(
  hal: Pick<HALConfig, 'devices' | 'nodes'> | null | undefined,
  cameraIds: readonly string[]
): string[] {
  if (!hal) return [];
  const forced: string[] = [];
  for (const id of cameraIds) {
    const dev =
      hal.devices[id] ?? Object.values(hal.nodes).find((node) => Object.hasOwn(node.devices, id))?.devices[id];
    if (dev?.init?.free_run === true) forced.push(id);
  }
  return forced;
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

export interface RunEtaState {
  runId: string;
  /** Smoothed estimated completion timestamp (epoch ms). */
  estimatedEndMs: number;
  /** Highest overall progress fraction [0, 1] incorporated into `estimatedEndMs`. */
  lastProgress: number;
  /** Highest completed-volume count incorporated into `estimatedEndMs`. */
  lastCompletedVolumes: number;
}

export interface RunEtaSample {
  runId: string;
  startedMs: number;
  nowMs: number;
  completedVolumes: number;
  totalVolumes: number;
  /** Overall run progress in [0, 1]. */
  progress: number;
  /** Planned total run duration in seconds, or null when unavailable. */
  plannedDurationS: number | null;
}

/**
 * Update a run's smoothed completion timestamp (`estimatedEndMs`).
 *
 * Only re-estimates when progress or completed volumes actually advance, so callers displaying
 * `(estimatedEndMs - nowMs) / 1000` count down smoothly 1 s/s between GPU compression / shard-flush
 * bursts instead of sawing upward. Early in the run, blends the planned duration with measured
 * throughput and EMA-smooths updates to damp dark-frame and inter-strip overhead spikes.
 */
export function updateRunEta(prev: RunEtaState | null, sample: RunEtaSample): RunEtaState | null {
  const { runId, startedMs, nowMs, completedVolumes, progress, plannedDurationS } = sample;
  if (!Number.isFinite(startedMs) || !Number.isFinite(nowMs)) return null;
  const clampedProgress = Number.isFinite(progress) ? Math.max(0, Math.min(1, progress)) : 0;
  const hasPlan = typeof plannedDurationS === 'number' && Number.isFinite(plannedDurationS) && plannedDurationS > 0;

  if (!prev || prev.runId !== runId) {
    if (hasPlan) {
      return {
        runId,
        estimatedEndMs: startedMs + plannedDurationS * 1000,
        lastProgress: clampedProgress,
        lastCompletedVolumes: completedVolumes
      };
    }
    const elapsedS = Math.max(0, (nowMs - startedMs) / 1000);
    if (clampedProgress > 0 && elapsedS >= 2) {
      return {
        runId,
        estimatedEndMs: startedMs + (elapsedS / clampedProgress) * 1000,
        lastProgress: clampedProgress,
        lastCompletedVolumes: completedVolumes
      };
    }
    return null;
  }

  const volumeAdvanced = completedVolumes > prev.lastCompletedVolumes;
  const progressAdvanced = clampedProgress > prev.lastProgress + 1e-6;
  if (!volumeAdvanced && !progressAdvanced) return prev;

  const elapsedS = Math.max(0, (nowMs - startedMs) / 1000);
  if (clampedProgress <= 0 || elapsedS < 2) {
    return {
      ...prev,
      lastProgress: Math.max(prev.lastProgress, clampedProgress),
      lastCompletedVolumes: Math.max(prev.lastCompletedVolumes, completedVolumes)
    };
  }

  const measuredTotalS = elapsedS / clampedProgress;
  let targetTotalS = measuredTotalS;
  if (hasPlan) {
    // Hold steady on the planned estimate during initial dark frames / positioning (<5% of a single volume),
    // then transition smoothly to measured wall-clock throughput by 25% progress.
    const measuredWeight = clampedProgress < 0.05 && completedVolumes === 0 ? 0 : Math.min(1, clampedProgress / 0.25);
    targetTotalS = plannedDurationS * (1 - measuredWeight) + measuredTotalS * measuredWeight;
  }
  const rawEndMs = startedMs + targetTotalS * 1000;
  // Volume completions reflect full strip + flush + move time; intra-volume batches use stronger damping.
  const alpha = volumeAdvanced ? 0.35 : 0.15;
  return {
    runId,
    estimatedEndMs: prev.estimatedEndMs + alpha * (rawEndMs - prev.estimatedEndMs),
    lastProgress: Math.max(prev.lastProgress, clampedProgress),
    lastCompletedVolumes: Math.max(prev.lastCompletedVolumes, completedVolumes)
  };
}
