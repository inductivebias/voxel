/**
 * Physical axis tick calculations for the camera preview canvas.
 *
 * Orientation matches `gamepad.ts` (standard left-stick right = +Y):
 * - Top edge (absolute Y): `yStageUm` at top-left corner, increasing to the right.
 * - Left edge (absolute Z): `zStageUm` at top-left corner, increasing downward along stage Z (not sheet Z').
 * - Bottom edge (relative Y): centered at 0 in the middle of the image.
 * - Right edge (relative Z): centered at 0 in the middle of the image.
 *
 * Tick hierarchy:
 * - Corner ticks at both ends of every edge (always labeled)
 * - Major ticks every 100 µm (with numeric labels, avoiding collisions with corners/neighbors)
 * - Medium ticks every 50 µm
 * - Minor ticks every 10 µm
 * - Millimetre values always display 3 decimal digits
 *
 * When a camera reports no pixel size, the extent is in image pixels instead (`unit: 'px'`): the top/left
 * edges count pixels from the image's top-left corner and the bottom/right edges count from its centre.
 */
import type { AcquisitionGeometryConfig, PreviewViewport, StageAxis, StageAxisLabels } from '$lib/core/model/types';

export type TickTier = 'major' | 'medium' | 'minor';

export interface AxisTick {
  /** Physical value in micrometres. */
  valueUm: number;
  /** Normalized position in [0, 1] along the visible image edge. */
  frac: number;
  /** Visual tick tier: major (100 µm / corner), medium (50 µm), or minor (10 µm). */
  tier: TickTier;
  /** Formatted tick label for labeled major/corner ticks, or null when unlabeled. */
  label: string | null;
  /** True for the start (frac=0) and end (frac=1) corner ticks. */
  isCorner?: boolean;
}

export interface AxisTickSet {
  ticks: AxisTick[];
  unit: 'µm' | 'mm' | 'px';
}

/** Rectangle in normalized [0, 1] coordinates. */
export interface NormalizedRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface ImagePhysicalExtent {
  /** Horizontal physical extent along Y (µm). */
  widthUm: number;
  /** Vertical physical extent along stage Z (µm, projected from sheet Z'). */
  heightZUm: number;
  /** Vertical physical extent along the tilted sheet Z' (µm). */
  heightSheetUm: number;
  /** `'px'` when the extent counts image pixels because the camera has no pixel size (default `'µm'`). */
  unit?: 'µm' | 'px';
}

export interface ImageExtentParams {
  /** Post-binning frame dimensions in pixels. */
  frameSizePx: { x: number; y: number };
  /** Physical sensor pixel pitch in µm (pre-binning). */
  pixelSizeUm: { x: number; y: number };
  /** Detection optical magnification (> 0). */
  magnification: number;
  /** Hardware camera binning factor (default 1). */
  binning?: number;
  /** Software/GPU binning factor: isotropic number or rectangular `{ x, y }` (`gpu_bin_x` / `gpu_bin_y`, default 1). */
  gpuBinning?: number | { x: number; y: number };
  /** Preview rotation in degrees (multiple of 90). */
  rotationDeg?: number;
  /** Projection factor from sheet Z' to stage Z (sin(sheetAngle), default 1). */
  zProjection?: number;
}

const LOGICAL_AXES: readonly StageAxis[] = ['x', 'y', 'z'];

export const AXIS_GUTTER_X = 72;
export const AXIS_GUTTER_Y = 44;

export const MAJOR_TICK_UM = 100;
export const MEDIUM_TICK_UM = 50;
export const MINOR_TICK_UM = 10;

/** Resolve which logical stage axis corresponds to a physical axis name ('x' | 'y' | 'z'). */
export function resolvePhysicalStageAxis(labels: StageAxisLabels | undefined, target: StageAxis): StageAxis {
  if (!labels) return target;
  for (const logical of LOGICAL_AXES) {
    const name = (labels[logical] ?? logical).trim().toLowerCase();
    if (name === target) return logical;
  }
  return target;
}

/**
 * Projection factor from sheet-plane distance (Z') to vertical stage axis (Z).
 * In `ome_zarr_writer/deskew.py`, `shear = cos(angle_deg)`, so `sin(angle_deg) = sqrt(1 - shear^2)`.
 * Returns 1 when no oblique shear is configured.
 */
export function zProjectionFactor(geometry?: AcquisitionGeometryConfig | null): number {
  if (!geometry) return 1;
  const shear = Math.hypot(geometry.shear_xz ?? 0, geometry.shear_yz ?? 0);
  if (!Number.isFinite(shear) || shear <= 0 || shear >= 1) return 1;
  return Math.sqrt(1 - shear * shear);
}

/** Compute the physical width (along Y) and height (along stage Z and sheet Z') in µm. */
export function computeImagePhysicalExtent(params: ImageExtentParams): ImagePhysicalExtent | null {
  const { frameSizePx, pixelSizeUm, magnification } = params;
  if (
    !Number.isFinite(frameSizePx.x) ||
    !Number.isFinite(frameSizePx.y) ||
    frameSizePx.x <= 0 ||
    frameSizePx.y <= 0 ||
    !Number.isFinite(pixelSizeUm.x) ||
    !Number.isFinite(pixelSizeUm.y) ||
    pixelSizeUm.x <= 0 ||
    pixelSizeUm.y <= 0 ||
    !Number.isFinite(magnification) ||
    magnification <= 0
  ) {
    return null;
  }

  const binning = Math.max(1, Number.isFinite(params.binning) ? (params.binning as number) : 1);
  const rawGpuX = typeof params.gpuBinning === 'number' ? params.gpuBinning : params.gpuBinning?.x;
  const rawGpuY = typeof params.gpuBinning === 'number' ? params.gpuBinning : params.gpuBinning?.y;
  const gpuBinX = Math.max(1, Number.isFinite(rawGpuX) ? (rawGpuX as number) : 1);
  const gpuBinY = Math.max(1, Number.isFinite(rawGpuY) ? (rawGpuY as number) : 1);

  const effPxX = (pixelSizeUm.x * binning * gpuBinX) / magnification;
  const effPxY = (pixelSizeUm.y * binning * gpuBinY) / magnification;

  const rawW = frameSizePx.x * effPxX;
  const rawH = frameSizePx.y * effPxY;

  const quarterTurns = ((Math.round((params.rotationDeg ?? 0) / 90) % 2) + 2) % 2;
  const widthUm = quarterTurns === 1 ? rawH : rawW;
  const heightSheetUm = quarterTurns === 1 ? rawW : rawH;
  const zProj =
    params.zProjection != null && Number.isFinite(params.zProjection) && params.zProjection > 0
      ? params.zProjection
      : 1;

  return { widthUm, heightSheetUm, heightZUm: heightSheetUm * zProj };
}

/**
 * Where the renderer draws one channel inside the shared bounding box of all visible channels.
 * Mirrors `render.ts`: each channel is centred and scaled by its rotated sensor size relative to the box.
 */
export function channelRectInBoundingBox(
  channel: { rotationDeg: number; sensorWidth: number; sensorHeight: number; scale?: number },
  box: { maxW: number; maxH: number }
): NormalizedRect | null {
  if (box.maxW <= 0 || box.maxH <= 0 || channel.sensorWidth <= 0 || channel.sensorHeight <= 0) return null;
  const swapped = ((Math.round(channel.rotationDeg / 90) % 2) + 2) % 2 === 1;
  const scale =
    typeof channel.scale === 'number' && Number.isFinite(channel.scale) && channel.scale > 0 ? channel.scale : 1;
  const w = ((swapped ? channel.sensorHeight : channel.sensorWidth) / box.maxW) * scale;
  const h = ((swapped ? channel.sensorWidth : channel.sensorHeight) / box.maxH) * scale;
  return { x: (1 - w) / 2, y: (1 - h) / 2, w, h };
}

/**
 * Visible part of an image drawn at `rect` (bounding-box coordinates) under the pan/zoom `viewport`.
 * `local` is the visible window in the image's own [0, 1] coordinates; `screen` is where that window sits
 * inside the fitted draw box, as fractions of the box. Null when the image is panned out of view.
 */
export function visibleImageWindow(
  rect: NormalizedRect,
  viewport: PreviewViewport
): { local: PreviewViewport; screen: NormalizedRect } | null {
  if (rect.w <= 0 || rect.h <= 0 || viewport.w <= 0 || viewport.h <= 0) return null;
  const x0 = Math.max(viewport.x, rect.x);
  const x1 = Math.min(viewport.x + viewport.w, rect.x + rect.w);
  const y0 = Math.max(viewport.y, rect.y);
  const y1 = Math.min(viewport.y + viewport.h, rect.y + rect.h);
  if (x1 <= x0 || y1 <= y0) return null;
  return {
    local: { x: (x0 - rect.x) / rect.w, y: (y0 - rect.y) / rect.h, w: (x1 - x0) / rect.w, h: (y1 - y0) / rect.h },
    screen: {
      x: (x0 - viewport.x) / viewport.w,
      y: (y0 - viewport.y) / viewport.h,
      w: (x1 - x0) / viewport.w,
      h: (y1 - y0) / viewport.h
    }
  };
}

function formatTickValue(valueUm: number, useMm: boolean, signed: boolean): string {
  const displayVal = Math.abs(valueUm) < 1e-9 ? 0 : useMm ? valueUm / 1000 : valueUm;
  const formatted = useMm ? displayVal.toFixed(3) : Math.round(displayVal).toString();
  return signed && displayVal > 0 ? `+${formatted}` : formatted;
}

/**
 * Compute hierarchical ticks (major every 100 µm, medium every 50 µm, minor every 10 µm)
 * plus always-labeled corner ticks at `startUm` (`frac = 0`) and `endUm` (`frac = 1`).
 * Millimetre labels always use 3 decimal digits.
 */
export function computeAxisTicks(
  startUm: number,
  endUm: number,
  pixelLength: number,
  options?: {
    /** Reference coordinate (µm) where the 100/50/10 µm ruler starts (default: `startUm`). */
    anchorUm?: number;
    /** Minimum CSS px between consecutive numeric labels (default 54). */
    minLabelSpacingPx?: number;
    /** Prefix positive values with `+` (for relative axes). */
    signed?: boolean;
    /** Values are image pixels rather than µm: label in px and never switch to mm. */
    pixels?: boolean;
  }
): AxisTickSet {
  const span = endUm - startUm;
  const baseUnit = options?.pixels ? 'px' : 'µm';
  if (!Number.isFinite(startUm) || !Number.isFinite(endUm) || span <= 0 || pixelLength <= 0) {
    return { ticks: [], unit: baseUnit };
  }

  const anchorUm = options?.anchorUm ?? startUm;
  const signed = options?.signed ?? false;
  const pxPerUm = pixelLength / span;
  const minLabelSpacingPx = options?.minLabelSpacingPx ?? 54;

  // Pick display unit: mm when values reach 1000 µm (1 mm), otherwise µm.
  const maxAbs = Math.max(Math.abs(startUm), Math.abs(endUm));
  const useMm = !options?.pixels && maxAbs >= 1000;

  // Decide which tick tiers are legible at current zoom/FOV.
  const showMinor = MINOR_TICK_UM * pxPerUm >= 2.5;
  const showMedium = MEDIUM_TICK_UM * pxPerUm >= 3.5;
  const stepUm = showMinor ? MINOR_TICK_UM : showMedium ? MEDIUM_TICK_UM : MAJOR_TICK_UM;

  // Label every 100 µm major tick when space permits; otherwise stride by 200, 500, 1000 µm, etc.
  const majorSpacingPx = MAJOR_TICK_UM * pxPerUm;
  let labelEveryMajor = 1;
  if (majorSpacingPx < minLabelSpacingPx) {
    const needed = minLabelSpacingPx / majorSpacingPx;
    if (needed <= 2) labelEveryMajor = 2;
    else if (needed <= 5) labelEveryMajor = 5;
    else if (needed <= 10) labelEveryMajor = 10;
    else labelEveryMajor = Math.ceil(needed / 10) * 10;
  }

  const ticks: AxisTick[] = [];

  // Start corner tick (always major & labeled).
  const startLabel = formatTickValue(startUm, useMm, signed);
  ticks.push({ valueUm: startUm, frac: 0, tier: 'major', label: startLabel, isCorner: true });

  const firstIdx = Math.ceil((startUm - anchorUm) / stepUm - 1e-9);
  const lastIdx = Math.floor((endUm - anchorUm) / stepUm + 1e-9);

  for (let i = firstIdx; i <= lastIdx; i++) {
    const offsetUm = i * stepUm;
    const valueUm = anchorUm + offsetUm;
    const frac = (valueUm - startUm) / span;
    // Skip exact/near-exact duplicates of the start and end corners.
    if (frac <= 1e-5 || frac >= 1 - 1e-5) continue;

    const absOffset = Math.abs(Math.round(offsetUm));
    let tier: TickTier;
    if (absOffset % MAJOR_TICK_UM === 0) tier = 'major';
    else if (absOffset % MEDIUM_TICK_UM === 0) tier = 'medium';
    else tier = 'minor';

    let label: string | null = null;
    if (tier === 'major') {
      const majorIdx = Math.round(offsetUm / MAJOR_TICK_UM);
      const distFromStartPx = frac * pixelLength;
      const distFromEndPx = (1 - frac) * pixelLength;
      const clearsCorners = distFromStartPx >= minLabelSpacingPx && distFromEndPx >= minLabelSpacingPx;
      if (clearsCorners && Math.abs(majorIdx) % labelEveryMajor === 0) {
        label = formatTickValue(valueUm, useMm, signed);
      }
    }

    ticks.push({ valueUm, frac, tier, label });
  }

  // End corner tick (always major & labeled).
  const endLabel = formatTickValue(endUm, useMm, signed);
  ticks.push({ valueUm: endUm, frac: 1, tier: 'major', label: endLabel, isCorner: true });

  return { ticks, unit: useMm ? 'mm' : baseUnit };
}

/** Visible physical ranges for all four edges given full-image extent, stage position, and zoom/pan viewport. */
export function computeEdgeRanges(
  extent: ImagePhysicalExtent,
  viewport: PreviewViewport,
  stagePos: { yUm: number; zUm: number } | null
) {
  const relYStart = (viewport.x - 0.5) * extent.widthUm;
  const relYEnd = (viewport.x + viewport.w - 0.5) * extent.widthUm;
  const relZStart = (viewport.y - 0.5) * extent.heightZUm;
  const relZEnd = (viewport.y + viewport.h - 0.5) * extent.heightZUm;

  const absY: readonly [number, number] | null = stagePos
    ? [stagePos.yUm + viewport.x * extent.widthUm, stagePos.yUm + (viewport.x + viewport.w) * extent.widthUm]
    : null;
  const absZ: readonly [number, number] | null = stagePos
    ? [stagePos.zUm + viewport.y * extent.heightZUm, stagePos.zUm + (viewport.y + viewport.h) * extent.heightZUm]
    : null;

  return { relY: [relYStart, relYEnd] as const, relZ: [relZStart, relZEnd] as const, absY, absZ };
}
