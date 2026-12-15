import type { SpimConfig, SpimProfile, WriterSettings } from './spim.svelte';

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

/** Parse a margin string such as `"5 %"` into a fraction (e.g. `0.05`). */
export function parseMarginFraction(margin: string | null | undefined, fallback = 0): number {
  if (!margin) return fallback;
  const match = /^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*%\s*$/.exec(margin);
  if (!match) return fallback;
  const num = Number(match[1]);
  return Number.isFinite(num) ? Math.max(0, num / 100) : fallback;
}

function parseSeconds(text: string): number | undefined {
  const match = /^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(s|ms|us|µs|ns)\s*$/.exec(text);
  if (!match) return undefined;
  const num = Number(match[1]);
  if (!Number.isFinite(num)) return undefined;
  const scale: Record<string, number> = { s: 1, ms: 1e-3, us: 1e-6, µs: 1e-6, ns: 1e-9 };
  return num * scale[match[2]];
}

/**
 * Return the effective trigger period in seconds for `profile` under `config.scan`.
 * Uses the longest timeline duration in `profile.timelines`, scaled by `(1 + margin)` for sweep scans
 * so the nominal frame rate matches `duration / (1 - margin)` (or `duration` if no margin).
 */
export function profilePeriodSeconds(profile: SpimProfile, config: SpimConfig): number | null {
  let maxDurationS = 0;
  for (const timeline of Object.values(profile.timelines)) {
    const durationS = parseSeconds(timeline.duration);
    if (durationS !== undefined && durationS > maxDurationS) {
      maxDurationS = durationS;
    }
  }
  if (maxDurationS <= 0) return null;
  if (config.scan.motion !== 'sweep') {
    return profile.target_frame_rate_hz ? Math.max(1 / profile.target_frame_rate_hz, maxDurationS) : maxDurationS;
  }
  const margin = parseMarginFraction(config.scan.margin, 0.05);
  const minPeriod = maxDurationS / Math.max(0.01, 1 - margin);
  if (profile.target_frame_rate_hz && profile.target_frame_rate_hz > 0) {
    return Math.max(1 / profile.target_frame_rate_hz, minPeriod);
  }
  return minPeriod;
}

export function compressionRatio(output: Pick<WriterSettings, 'compression' | 'compression_level'>): number {
  const level = output.compression_level ?? 3;
  if (output.compression === 'none' || level === 0) return 1;
  const t = Math.max(0, Math.min(1, (level - 1) / 8));
  switch (output.compression) {
    case 'blosc.lz4':
    case 'lz4':
      return 0.72 - 0.1 * t;
    case 'blosc.zstd':
    case 'zstd':
      return 0.52 - 0.14 * t;
    case 'gzip':
      return 0.56 - 0.14 * t;
  }
}

export function pyramidOverhead(maxLevel: number): number {
  let factor = 1;
  for (let level = 1; level <= maxLevel; level++) {
    factor += 1 / 8 ** level;
  }
  return factor;
}

export function estimateCompressedBytes(
  rawBytes: number,
  output: Pick<WriterSettings, 'compression' | 'compression_level' | 'max_level'>
): number {
  return rawBytes * compressionRatio(output) * pyramidOverhead(output.max_level);
}

export function formatClock(seconds: number): string {
  const total = Math.max(0, Math.round(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const pad = (n: number) => String(n).padStart(2, '0');
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
}
