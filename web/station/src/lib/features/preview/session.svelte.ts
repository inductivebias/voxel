import { SvelteMap } from 'svelte/reactivity';

import type { Client } from '$lib/core/model/client.svelte';
import {
  AUTO_COLORMAP,
  type ChannelConfig,
  type ColormapCatalog,
  type DetectionAssemblyConfig,
  type InstrumentStatus,
  type PreviewViewport,
  type StreamCursor
} from '$lib/core/model/types';
import { clampTopLeft } from '$lib/core/utils/vec';
import { emissionToPreviewColor, isValidHex } from '@voxel/kit/colors';
import { displayName } from '@voxel/kit/format';
import { NumericModel } from '@voxel/kit/models';
import { pref } from '@voxel/kit/pref';

import { FRAME_HISTORY_MS } from './arrivals';
import { scaleFixedLevels } from './levels';
import type { DecodedPreviewFrame, PreviewLayer, PreviewSourceHeader, StagePosition } from './protocol';
import { channelBoundingBox, PreviewGpuRenderer, type PreviewPixelSample } from './render';
import { PreviewStream } from './stream';

export interface AutoLevelsPreference {
  lowPercentile: number;
  lowFloor: number;
  highPercentile: number;
  highCeiling: number;
}

export interface PreviewLevelsPreference {
  mode: 'auto' | 'fixed';
  auto: AutoLevelsPreference;
  fixed: { low: number; high: number };
}

export interface PreviewChannelPreferences {
  colormap: string;
  levels: PreviewLevelsPreference;
}

export interface PreviewCameraPreferences {
  rotationOffsetDeg: number;
  scale: number;
}

type StoredPreviewPreferences = Record<string, Record<string, Record<string, PreviewChannelPreferences>>>;
type StoredCameraPreferences = Record<string, Record<string, PreviewCameraPreferences>>;

export const MIN_CAMERA_SCALE = 0.05;
export const MAX_CAMERA_SCALE = 10;

export function normalizeRotationDeg(degrees: number): number {
  if (!Number.isFinite(degrees)) return 0;
  return (((Math.round(degrees / 90) * 90) % 360) + 360) % 360;
}

export function normalizeCameraScale(scale: number): number {
  if (!Number.isFinite(scale)) return 1;
  return Number(clamp(scale, MIN_CAMERA_SCALE, MAX_CAMERA_SCALE).toFixed(4));
}

export function channelCameraKey(channel: Pick<PreviewChannel, 'config' | 'name' | 'idx'>): string {
  return channel.config?.detection ?? channel.name ?? String(channel.idx);
}

const DEFAULT_AUTO_LEVELS: AutoLevelsPreference = {
  lowPercentile: 1,
  lowFloor: 0,
  highPercentile: 99.99,
  highCeiling: 65535
};

function defaultChannelPreferences(): PreviewChannelPreferences {
  return {
    colormap: AUTO_COLORMAP,
    levels: {
      mode: 'auto',
      auto: { ...DEFAULT_AUTO_LEVELS },
      fixed: { low: 0, high: 65535 }
    }
  };
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function normalizeAutoLevels(preference: AutoLevelsPreference): AutoLevelsPreference {
  let lowPercentile = Number.isFinite(preference.lowPercentile)
    ? clamp(preference.lowPercentile, 0, 100)
    : DEFAULT_AUTO_LEVELS.lowPercentile;
  let highPercentile = Number.isFinite(preference.highPercentile)
    ? clamp(preference.highPercentile, 0, 100)
    : DEFAULT_AUTO_LEVELS.highPercentile;
  let lowFloor = Number.isFinite(preference.lowFloor) ? Math.max(0, preference.lowFloor) : DEFAULT_AUTO_LEVELS.lowFloor;
  let highCeiling = Number.isFinite(preference.highCeiling)
    ? Math.max(0, preference.highCeiling)
    : DEFAULT_AUTO_LEVELS.highCeiling;
  if (lowPercentile >= highPercentile) {
    lowPercentile = DEFAULT_AUTO_LEVELS.lowPercentile;
    highPercentile = DEFAULT_AUTO_LEVELS.highPercentile;
  }
  if (lowFloor >= highCeiling) {
    lowFloor = DEFAULT_AUTO_LEVELS.lowFloor;
    highCeiling = DEFAULT_AUTO_LEVELS.highCeiling;
  }
  return { lowPercentile, lowFloor, highPercentile, highCeiling };
}

export function percentileLevel(histogram: number[], percentile: number): number {
  const total = histogram.reduce((sum, count) => sum + count, 0);
  if (total <= 0 || histogram.length < 2) return percentile <= 50 ? 0 : 1;
  const threshold = total * (percentile / 100);
  let cumulative = 0;
  for (let index = 0; index < histogram.length; index++) {
    cumulative += histogram[index];
    if (cumulative >= threshold) return index / (histogram.length - 1);
  }
  return 1;
}

function computeAutoLevels(
  histogram: number[],
  preference: AutoLevelsPreference,
  dataTypeMax: number
): { min: number; max: number } | null {
  if (histogram.length === 0 || dataTypeMax <= 0) return null;
  const normalized = normalizeAutoLevels(preference);
  let low = Math.max(percentileLevel(histogram, normalized.lowPercentile) * dataTypeMax, normalized.lowFloor);
  let high = Math.min(percentileLevel(histogram, normalized.highPercentile) * dataTypeMax, normalized.highCeiling);
  low = clamp(Math.round(low), 0, dataTypeMax);
  high = clamp(Math.round(high), 0, dataTypeMax);
  if (low >= high) {
    if (low < dataTypeMax) high = low + 1;
    else low = Math.max(0, high - 1);
  }
  return { min: low / dataTypeMax, max: high / dataTypeMax };
}

function normalizeColormapPreference(preference: string, catalog: ColormapCatalog): string {
  if (preference === AUTO_COLORMAP || isValidHex(preference)) return preference;
  return catalog.some((group) => Object.hasOwn(group.colormaps, preference)) ? preference : AUTO_COLORMAP;
}

function calibrationOverlayColor(channelName: string | undefined): string | null {
  if (channelName?.endsWith(':cal_ref')) return '#00ff00';
  if (channelName?.endsWith(':cal_other')) return '#ff00ff';
  return null;
}

function baseChannelName(channelName: string | undefined): string | undefined {
  return channelName?.replace(/:cal_(ref|other)$/, '');
}

function resolveColormap(preference: string, config: ChannelConfig | undefined, channelName?: string): string | null {
  const overlayColor = calibrationOverlayColor(channelName);
  if (overlayColor) return overlayColor;
  return preference === AUTO_COLORMAP ? emissionToPreviewColor(config?.emission) : preference;
}

function isViewportEqual(a: PreviewViewport, b: PreviewViewport): boolean {
  return a.x === b.x && a.y === b.y && a.w === b.w && a.h === b.h;
}

export const DEFAULT_VIEWPORT: PreviewViewport = { x: 0, y: 0, w: 1, h: 1 };
const MAX_CHANNELS = 4;
const PREFERENCE_SAVE_DELAY_MS = 200;
const VIEWPORT_UPDATE_INTERVAL_MS = 500;
const WHEEL_ZOOM_SPEED = 0.0015;

/** Multiplicative zoom factor from a wheel event, normalized across mice and trackpads. */
export function wheelZoomFactor(e: WheelEvent): number {
  let dy = e.deltaY;
  if (e.deltaMode === 1) dy *= 16;
  else if (e.deltaMode === 2) dy *= 400;
  dy = Math.max(-40, Math.min(40, dy));
  return Math.exp(dy * WHEEL_ZOOM_SPEED);
}

export interface PreviewFrameMetadata extends PreviewSourceHeader {
  position_um: StagePosition | null;
  fov: readonly [number, number] | null;
}

export class PreviewChannel {
  name: string | undefined = $state<string | undefined>(undefined);
  config = $state<ChannelConfig | undefined>(undefined);
  label: string | null = $derived<string | null>(
    this.config?.label ? this.config.label : this.name ? displayName(this.name) : 'Unknown'
  );
  visible = $state(false);
  levelsMin = $state(0);
  levelsMax = $state(1);
  latestHistogram: number[] | null = $state<number[] | null>(null);
  preferences = $state<PreviewChannelPreferences>(defaultChannelPreferences());
  resolvedColormap: string | null = $state<string | null>(null);
  levelsAppliedDeliveryStreamId: string | null = null;
  baseRotationDeg = $state(0);
  rotationOffsetDeg = $state(0);
  rotationDeg: number = $derived(normalizeRotationDeg(this.baseRotationDeg + this.rotationOffsetDeg));
  scale = $state(1);
  sensorWidth = $state(0);
  sensorHeight = $state(0);
  displayWidth = $state(0);
  displayHeight = $state(0);
  displayOffsetX = $state(0);
  displayOffsetY = $state(0);
  fineRotationDeg = $state(0);
  signalScale: number | null = null;
  /** Current overview metadata. Pixel planes live only in the shared GPU store. */
  overviewFrame: PreviewFrameMetadata | null = $state<PreviewFrameMetadata | null>(null);
  /** Current coherent detail metadata. Geometry always comes from source_rect_px. */
  viewportFrame: PreviewFrameMetadata | null = $state<PreviewFrameMetadata | null>(null);
  /** When each frame of the last FRAME_HISTORY_MS was shown, oldest first. Not reactive, so a fast stream does not re-render. */
  readonly arrivals: Record<PreviewLayer, number[]> = { overview: [], viewport: [] };

  constructor(public readonly idx: number) {}

  recordArrival(layer: PreviewLayer): void {
    const at = performance.now();
    const times = this.arrivals[layer];
    times.push(at);
    const kept = times.findIndex((time) => time >= at - FRAME_HISTORY_MS);
    if (kept > 0) times.splice(0, kept);
  }
}

export interface PreviewSessionOptions {
  readonly client: Client;
  readonly instrumentId: string;
  readonly stationId: string;
  readonly sessionId: string;
  readonly websocketUrl: string;
  readonly protocolVersion: number;
  readonly detection: Record<string, DetectionAssemblyConfig>;
  readonly initialStatus: InstrumentStatus;
  readonly initialStateCursor: StreamCursor;
  readonly catalog: ColormapCatalog;
}

/** One active instrument's preview transport, frame state, controls, and renderer. */
export class PreviewSession {
  readonly channels: readonly PreviewChannel[];
  readonly catalog: ColormapCatalog;
  redrawGeneration = $state(0);
  error = $state<string | null>(null);
  viewport = $state<PreviewViewport>({ ...DEFAULT_VIEWPORT });
  pendingAction = $state<'snapshot' | 'snr' | null>(null);
  previewing = $state(false);

  readonly zoomModel = new NumericModel(1, { min: 1, max: 100, step: 0.1, home: 1, onPatch: (v) => this.setZoom(v) });
  readonly panXModel = new NumericModel(0, { min: 0, max: 1, step: 0.01, home: 0, onPatch: (v) => this.setPanX(v) });
  readonly panYModel = new NumericModel(0, { min: 0, max: 1, step: 0.01, home: 0, onPatch: (v) => this.setPanY(v) });

  readonly #client: Client;
  readonly #detection: Record<string, DetectionAssemblyConfig>;
  readonly #instrumentId: string;
  readonly #sessionId: string;
  readonly #instrumentBase: string;
  readonly #renderer: PreviewGpuRenderer;
  readonly #stream: PreviewStream;
  readonly #preferenceStore = pref<StoredPreviewPreferences>('preview:channels', {});
  readonly #cameraPreferenceStore = pref<StoredCameraPreferences>('preview:cameras', {});
  #displayAspect = 1;
  #fov = $state.raw<[number, number] | null>(null);
  #unsubscribers: Array<() => void> = [];
  #streamRevision = -1;
  #previewStateCursor: StreamCursor;
  #latestStateCursor: StreamCursor;
  #activeProfileId = '';
  #disposed = false;
  #lastDeliverySequences = new SvelteMap<string, number>();
  #pendingPreferenceStore: StoredPreviewPreferences | null = null;
  #pendingCameraPreferenceStore: StoredCameraPreferences | null = null;
  #preferenceSaveTimer: number | null = null;
  #viewportUpdateTimer: number | null = null;
  #viewportLastSent = 0;

  constructor({
    client,
    instrumentId,
    stationId,
    sessionId,
    websocketUrl,
    protocolVersion,
    detection,
    initialStatus,
    initialStateCursor,
    catalog
  }: PreviewSessionOptions) {
    this.#client = client;
    this.#detection = detection;
    this.#instrumentId = instrumentId;
    this.#sessionId = sessionId;
    this.#instrumentBase = `/stations/${encodeURIComponent(stationId)}/sessions/${encodeURIComponent(
      sessionId
    )}/instrument`;
    this.channels = Array.from({ length: MAX_CHANNELS }, (_, index) => new PreviewChannel(index));
    this.#renderer = new PreviewGpuRenderer((message) => (this.error = message));
    this.#streamRevision = initialStatus.stream_revision;
    this.#previewStateCursor = initialStateCursor;
    this.#latestStateCursor = initialStateCursor;
    this.#activeProfileId = initialStatus.active_profile_id;
    this.#stream = new PreviewStream(
      websocketUrl,
      protocolVersion,
      (frame) => void this.#handleFrame(frame),
      (message) => (this.error = message)
    );
    this.catalog = catalog;
    this.#applyStatus(initialStatus);
  }

  get boundingBoxAspect(): number {
    const { maxW, maxH } = channelBoundingBox(this.channels);
    if (maxW > 0 && maxH > 0) return maxW / maxH;
    const [width, height] = this.#fov ?? [0, 0];
    if (Number.isFinite(width) && Number.isFinite(height) && width > 0 && height > 0) return width / height;
    // Neutral navigation geometry only; an unknown physical FOV cannot produce a scale bar.
    return 4 / 3;
  }

  /** Apply status after it has been ordered and reconciled by the Instrument model. */
  applyInstrumentStatus(status: InstrumentStatus, stateCursor: StreamCursor): void {
    if (!this.#disposed) this.#applyStatus(status, stateCursor);
  }

  /** Sync per-channel display extents and GPU binning signal multiplier (e.g. sum-binning scale factor). */
  syncChannelGeometry(
    resolve: (cameraId: string) => {
      width: number;
      height: number;
      offsetX?: number;
      offsetY?: number;
      fineRotationDeg?: number;
      rotationDeg?: number;
      signalScale?: number;
    } | null
  ): void {
    if (this.#disposed) return;
    let changed = false;
    for (const channel of this.channels) {
      if (!channel.name) {
        if (
          channel.displayWidth !== 0 ||
          channel.displayHeight !== 0 ||
          channel.displayOffsetX !== 0 ||
          channel.displayOffsetY !== 0 ||
          channel.fineRotationDeg !== 0 ||
          channel.signalScale !== null
        ) {
          channel.displayWidth = 0;
          channel.displayHeight = 0;
          channel.displayOffsetX = 0;
          channel.displayOffsetY = 0;
          channel.fineRotationDeg = 0;
          channel.signalScale = null;
          changed = true;
        }
        continue;
      }
      const geom = resolve(channelCameraKey(channel));
      const width = geom && Number.isFinite(geom.width) && geom.width > 0 ? geom.width : 0;
      const height = geom && Number.isFinite(geom.height) && geom.height > 0 ? geom.height : 0;
      const offsetX = geom?.offsetX !== undefined && Number.isFinite(geom.offsetX) ? geom.offsetX : 0;
      const offsetY = geom?.offsetY !== undefined && Number.isFinite(geom.offsetY) ? geom.offsetY : 0;
      const fineRotationDeg =
        geom?.fineRotationDeg !== undefined && Number.isFinite(geom.fineRotationDeg) ? geom.fineRotationDeg : 0;
      if (
        channel.displayWidth !== width ||
        channel.displayHeight !== height ||
        channel.displayOffsetX !== offsetX ||
        channel.displayOffsetY !== offsetY ||
        channel.fineRotationDeg !== fineRotationDeg
      ) {
        channel.displayWidth = width;
        channel.displayHeight = height;
        channel.displayOffsetX = offsetX;
        channel.displayOffsetY = offsetY;
        channel.fineRotationDeg = fineRotationDeg;
        changed = true;
      }
      if (geom?.rotationDeg !== undefined && channel.baseRotationDeg !== geom.rotationDeg) {
        channel.baseRotationDeg = geom.rotationDeg;
        changed = true;
      }
      const nextScale =
        geom?.signalScale !== undefined && Number.isFinite(geom.signalScale) && geom.signalScale > 0
          ? geom.signalScale
          : 1;
      const prevScale = channel.signalScale;
      channel.signalScale = nextScale;
      if (prevScale !== null && prevScale !== nextScale) {
        if (channel.preferences.levels.mode === 'fixed') {
          const scaled = scaleFixedLevels(channel.preferences.levels.fixed, prevScale, nextScale);
          channel.preferences = {
            ...channel.preferences,
            levels: { ...channel.preferences.levels, fixed: scaled }
          };
          this.#saveChannelPreferences(channel.name, channel.preferences);
          this.#applyFixedLevels(channel);
        } else {
          // Re-auto-level on the next overview frame (even when valid_bits stays 16, e.g. 3x1 -> 3x3 sum or MONO16).
          channel.levelsAppliedDeliveryStreamId = null;
        }
      }
    }
    if (changed) {
      this.zoomModel.value = 1 / this.#zoomExtent(this.viewport);
      this.redrawGeneration++;
    }
  }

  render(canvas: HTMLCanvasElement, viewport = this.viewport): Promise<void> {
    return this.#renderer.render(canvas, this.channels, viewport, this.catalog);
  }

  renderChannel(canvas: HTMLCanvasElement, channelName: string, viewport = this.viewport): Promise<void> {
    return this.#renderer.renderChannel(canvas, this.channels, viewport, this.catalog, channelName);
  }

  renderFull(canvas: HTMLCanvasElement, channel?: PreviewChannel): Promise<void> {
    return this.#renderer.renderFull(canvas, this.channels, this.catalog, channel?.name);
  }

  samplePixel(
    normX: number,
    normY: number,
    canvasAspect: number,
    channelName?: string,
    viewport = this.viewport
  ): PreviewPixelSample[] {
    return this.#renderer.samplePixel(normX, normY, canvasAspect, this.channels, viewport, this.catalog, channelName);
  }

  dispose(): void {
    if (this.#disposed) return;
    this.#disposed = true;
    for (const unsubscribe of this.#unsubscribers) unsubscribe();
    this.#unsubscribers = [];
    if (this.#viewportUpdateTimer !== null) clearTimeout(this.#viewportUpdateTimer);
    if (this.#preferenceSaveTimer !== null) clearTimeout(this.#preferenceSaveTimer);
    this.#flushPreferences();
    this.#stream.dispose();
    this.#renderer.dispose();
  }

  async startPreview(): Promise<void> {
    if (!this.channels.some((channel) => channel.visible)) {
      console.warn('[Preview] no visible channels to preview');
      return;
    }
    this.#clearFrames();
    await this.#client.post(`${this.#instrumentBase}/preview/start`);
  }

  stopPreview(): Promise<void> {
    return this.#client.post(`${this.#instrumentBase}/preview/stop`);
  }

  async #runAction(kind: 'snapshot' | 'snr', fn: () => Promise<unknown>): Promise<boolean> {
    if (this.pendingAction !== null) return false;
    this.pendingAction = kind;
    this.error = null;
    try {
      await fn();
      return true;
    } catch (error) {
      this.error = error instanceof Error ? error.message : String(error);
      return false;
    } finally {
      this.pendingAction = null;
    }
  }

  async takeSnapshot(): Promise<void> {
    await this.#runAction('snapshot', () => this.#client.post(`${this.#instrumentBase}/preview/snapshot`));
  }

  async runSnrDiagnostics(numFrames = 32, darkFrames = 8): Promise<void> {
    if (this.pendingAction !== null) return;
    const win = typeof window !== 'undefined' ? window.open('about:blank', '_blank') : null;
    if (win) {
      win.document.title = 'Generating Voxel SNR & Photobleaching Report...';
      win.document.body.style.cssText =
        'background:#09090b;color:#e4e4e7;font-family:system-ui,sans-serif;display:flex;align-items:center;justify-content:center;height:100vh';
      win.document.body.innerHTML = `<div style="text-align:center"><h2 style="font-size:18px;margin-bottom:8px">Acquiring ${numFrames} stationary frames (+ ${darkFrames} dark) & computing SNR report...</h2><p style="color:#a1a1aa;font-size:13px">Lasers turn off immediately after frame capture completes.</p></div>`;
    }
    const payload = { num_frames: numFrames, dark_frames: darkFrames };
    const ok = await this.#runAction('snr', async () => {
      const res = await this.#client.post<{ report_url?: string }>(`${this.#instrumentBase}/diagnostics/snr`, payload);
      if (!res?.report_url) return;
      if (win && !win.closed) win.location.href = res.report_url;
      else if (typeof window !== 'undefined') window.open(res.report_url, '_blank');
    });
    if (!ok && win && !win.closed) win.close();
  }

  setChannelVisible(name: string, visible: boolean): void {
    const channel = this.channels.find((candidate) => candidate.name === name);
    if (!channel || channel.visible === visible) return;
    channel.visible = visible;
    this.redrawGeneration++;
  }

  setChannelLevels(name: string, min: number, max: number): void {
    const channel = this.channels.find((candidate) => candidate.name === name);
    if (!channel) return;
    const dataTypeMax = this.#dataTypeMax(channel);
    let low = clamp(Math.round(min * dataTypeMax), 0, dataTypeMax);
    let high = clamp(Math.round(max * dataTypeMax), 0, dataTypeMax);
    if (low >= high) {
      if (low < dataTypeMax) high = low + 1;
      else low = Math.max(0, high - 1);
    }
    channel.preferences = {
      ...channel.preferences,
      levels: {
        ...channel.preferences.levels,
        mode: 'fixed',
        fixed: { low, high }
      }
    };
    channel.levelsAppliedDeliveryStreamId = String(this.#streamRevision);
    this.#saveChannelPreferences(name, channel.preferences);
    this.#setCurrentLevels(channel, low / dataTypeMax, high / dataTypeMax);
  }

  setChannelAutoLevels(name: string, preference: AutoLevelsPreference): void {
    const channel = this.channels.find((candidate) => candidate.name === name);
    if (!channel) return;
    channel.preferences = {
      ...channel.preferences,
      levels: { ...channel.preferences.levels, mode: 'auto', auto: normalizeAutoLevels(preference) }
    };
    channel.levelsAppliedDeliveryStreamId = null;
    this.#saveChannelPreferences(name, channel.preferences);
    this.autoLevel(name);
  }

  autoLevel(name: string): void {
    const channel = this.channels.find((candidate) => candidate.name === name);
    if (!channel) return;
    if (channel.preferences.levels.mode !== 'auto') {
      channel.preferences = {
        ...channel.preferences,
        levels: { ...channel.preferences.levels, mode: 'auto' }
      };
      this.#saveChannelPreferences(name, channel.preferences);
    }
    if (!channel.latestHistogram) return;
    const levels = computeAutoLevels(
      channel.latestHistogram,
      channel.preferences.levels.auto,
      this.#dataTypeMax(channel)
    );
    if (!levels) return;
    channel.levelsAppliedDeliveryStreamId = String(this.#streamRevision);
    this.#setCurrentLevels(channel, levels.min, levels.max);
  }

  setChannelColormap(name: string, preference: string): void {
    const channel = this.channels.find((candidate) => candidate.name === name);
    if (!channel) return;
    const normalized = normalizeColormapPreference(preference, this.catalog);
    const resolved = resolveColormap(normalized, channel.config);
    const redraw = channel.resolvedColormap !== resolved;
    channel.preferences = { ...channel.preferences, colormap: normalized };
    channel.resolvedColormap = resolved;
    this.#saveChannelPreferences(name, channel.preferences);
    if (redraw) this.redrawGeneration++;
  }

  getCameraRotationDeg(cameraId?: string): number {
    const channel = this.channels.find(
      (candidate) => candidate.name && (!cameraId || channelCameraKey(candidate) === cameraId)
    );
    return channel?.rotationDeg ?? 0;
  }

  getCameraScale(cameraId: string): number {
    const channel = this.channels.find((candidate) => candidate.name && channelCameraKey(candidate) === cameraId);
    return channel?.scale ?? 1;
  }

  rotateClockwise(cameraId?: string | 'all'): void {
    const targets = this.channels.filter(
      (channel) => channel.name && (!cameraId || cameraId === 'all' || channelCameraKey(channel) === cameraId)
    );
    if (targets.length === 0) return;
    const updatedCameras = new Map<string, PreviewCameraPreferences>();
    for (const channel of targets) {
      const key = channelCameraKey(channel);
      let nextPrefs = updatedCameras.get(key);
      if (!nextPrefs) {
        nextPrefs = {
          rotationOffsetDeg: normalizeRotationDeg(channel.rotationOffsetDeg + 90),
          scale: channel.scale
        };
        updatedCameras.set(key, nextPrefs);
        this.#saveCameraPreferences(key, nextPrefs);
      }
      channel.rotationOffsetDeg = nextPrefs.rotationOffsetDeg;
    }
    this.zoomModel.value = 1 / this.#zoomExtent(this.viewport);
    this.redrawGeneration++;
  }

  setCameraScale(cameraId: string, scale: number): void {
    const normalized = normalizeCameraScale(scale);
    const targets = this.channels.filter((channel) => channel.name && channelCameraKey(channel) === cameraId);
    if (targets.length === 0) return;
    let changed = false;
    for (const channel of targets) {
      if (channel.scale !== normalized) {
        channel.scale = normalized;
        changed = true;
      }
    }
    this.#saveCameraPreferences(cameraId, {
      rotationOffsetDeg: targets[0].rotationOffsetDeg,
      scale: normalized
    });
    if (changed) this.redrawGeneration++;
  }

  setViewport(value: PreviewViewport): void {
    if (isViewportEqual(this.viewport, value)) return;
    this.#applyViewport(value);
    this.#queueViewportUpdate(this.viewport);
  }

  setDisplayAspect(value: number): void {
    if (!Number.isFinite(value) || value <= 0 || value === this.#displayAspect) return;
    this.#displayAspect = value;
    this.zoomModel.value = 1 / this.#zoomExtent(this.viewport);
  }

  zoomBy(factor: number, anchorX: number, anchorY: number, anchorFracX = 0.5, anchorFracY = 0.5): void {
    const canvasAspect = this.#displayAspect;
    if (canvasAspect <= 0) return;
    const boundingAspect = this.boundingBoxAspect;
    const viewport = this.viewport;
    let width: number;
    let height: number;
    if (canvasAspect >= boundingAspect) {
      height = Math.max(0.01, Math.min(1, viewport.h * factor));
      width = Math.max(0.01, Math.min(1, (height * canvasAspect) / boundingAspect));
    } else {
      width = Math.max(0.01, Math.min(1, viewport.w * factor));
      height = Math.max(0.01, Math.min(1, (width * boundingAspect) / canvasAspect));
    }
    this.setViewport({
      x: clampTopLeft(anchorX - anchorFracX * width, width),
      y: clampTopLeft(anchorY - anchorFracY * height, height),
      w: width,
      h: height
    });
  }

  setZoom(value: number): void {
    const centerX = this.viewport.x + this.viewport.w / 2;
    const centerY = this.viewport.y + this.viewport.h / 2;
    this.zoomBy(1 / value / this.#zoomExtent(this.viewport), centerX, centerY);
  }

  setPanX(value: number): void {
    this.setViewport({ ...this.viewport, x: value });
  }

  setPanY(value: number): void {
    this.setViewport({ ...this.viewport, y: value });
  }

  #zoomExtent(viewport: PreviewViewport): number {
    return this.#displayAspect >= this.boundingBoxAspect ? viewport.h : viewport.w;
  }

  #applyViewport(value: PreviewViewport): void {
    this.viewport = value;
    this.zoomModel.value = 1 / this.#zoomExtent(value);
    this.panXModel.value = value.x;
    this.panYModel.value = value.y;
    this.redrawGeneration++;
  }

  #queueViewportUpdate(viewport: PreviewViewport): void {
    if (this.#viewportUpdateTimer !== null) clearTimeout(this.#viewportUpdateTimer);
    const now = Date.now();
    const send = () =>
      this.#client.sendViewport({ action: 'preview.viewport.update', session_id: this.#sessionId, viewport });
    if (now - this.#viewportLastSent >= VIEWPORT_UPDATE_INTERVAL_MS) {
      this.#viewportLastSent = now;
      send();
    } else {
      this.#viewportUpdateTimer = window.setTimeout(
        () => {
          this.#viewportLastSent = Date.now();
          send();
          this.#viewportUpdateTimer = null;
        },
        VIEWPORT_UPDATE_INTERVAL_MS - (now - this.#viewportLastSent)
      );
    }
  }

  #dataTypeMax(channel: PreviewChannel): number {
    return 2 ** (channel.overviewFrame?.valid_bits ?? channel.viewportFrame?.valid_bits ?? 16) - 1;
  }

  #setCurrentLevels(channel: PreviewChannel, min: number, max: number): void {
    const step = 1 / this.#dataTypeMax(channel);
    let safeMin = clamp(min, 0, 1);
    let safeMax = clamp(max, 0, 1);
    if (safeMin >= safeMax) {
      if (safeMin < 1) safeMax = Math.min(1, safeMin + step);
      else safeMin = Math.max(0, safeMax - step);
    }
    if (channel.levelsMin === safeMin && channel.levelsMax === safeMax) return;
    channel.levelsMin = safeMin;
    channel.levelsMax = safeMax;
    this.redrawGeneration++;
  }

  #applyFixedLevels(channel: PreviewChannel): void {
    const dataTypeMax = this.#dataTypeMax(channel);
    let low = clamp(Math.round(channel.preferences.levels.fixed.low), 0, dataTypeMax);
    let high = clamp(Math.round(channel.preferences.levels.fixed.high), 0, dataTypeMax);
    if (low >= high) {
      if (low < dataTypeMax) high = low + 1;
      else low = Math.max(0, high - 1);
    }
    channel.levelsAppliedDeliveryStreamId = String(this.#streamRevision);
    this.#setCurrentLevels(channel, low / dataTypeMax, high / dataTypeMax);
  }

  #saveChannelPreferences(name: string, preferences: PreviewChannelPreferences): void {
    const stored = this.#pendingPreferenceStore ?? this.#preferenceStore.get() ?? {};
    const instrument = stored[this.#instrumentId] ?? {};
    const profile = instrument[this.#activeProfileId] ?? {};
    this.#pendingPreferenceStore = {
      ...stored,
      [this.#instrumentId]: {
        ...instrument,
        [this.#activeProfileId]: {
          ...profile,
          [name]: {
            colormap: preferences.colormap,
            levels: {
              mode: preferences.levels.mode,
              auto: { ...preferences.levels.auto },
              fixed: { ...preferences.levels.fixed }
            }
          }
        }
      }
    };
    if (this.#preferenceSaveTimer !== null) clearTimeout(this.#preferenceSaveTimer);
    this.#preferenceSaveTimer = window.setTimeout(() => this.#flushPreferences(), PREFERENCE_SAVE_DELAY_MS);
  }

  #flushPreferences(): void {
    if (this.#pendingPreferenceStore) this.#preferenceStore.set(this.#pendingPreferenceStore);
    if (this.#pendingCameraPreferenceStore) this.#cameraPreferenceStore.set(this.#pendingCameraPreferenceStore);
    this.#pendingPreferenceStore = null;
    this.#pendingCameraPreferenceStore = null;
    this.#preferenceSaveTimer = null;
  }

  #saveCameraPreferences(cameraId: string, preferences: PreviewCameraPreferences): void {
    const stored = this.#pendingCameraPreferenceStore ?? this.#cameraPreferenceStore.get() ?? {};
    const instrument = stored[this.#instrumentId] ?? {};
    this.#pendingCameraPreferenceStore = {
      ...stored,
      [this.#instrumentId]: {
        ...instrument,
        [cameraId]: {
          rotationOffsetDeg: normalizeRotationDeg(preferences.rotationOffsetDeg),
          scale: normalizeCameraScale(preferences.scale)
        }
      }
    };
    if (this.#preferenceSaveTimer !== null) clearTimeout(this.#preferenceSaveTimer);
    this.#preferenceSaveTimer = window.setTimeout(() => this.#flushPreferences(), PREFERENCE_SAVE_DELAY_MS);
  }

  #loadCameraPreferences(cameraId: string): PreviewCameraPreferences {
    const stored = (this.#pendingCameraPreferenceStore ?? this.#cameraPreferenceStore.get())?.[this.#instrumentId]?.[
      cameraId
    ];
    if (!stored) return { rotationOffsetDeg: 0, scale: 1 };
    return {
      rotationOffsetDeg: normalizeRotationDeg(stored.rotationOffsetDeg),
      scale: normalizeCameraScale(stored.scale)
    };
  }

  #loadChannelPreferences(name: string): PreviewChannelPreferences {
    const stored = (this.#pendingPreferenceStore ?? this.#preferenceStore.get())?.[this.#instrumentId]?.[
      this.#activeProfileId
    ]?.[name];
    if (!stored) return defaultChannelPreferences();
    return {
      colormap: normalizeColormapPreference(stored.colormap, this.catalog),
      levels: {
        mode: stored.levels.mode === 'fixed' ? 'fixed' : 'auto',
        auto: normalizeAutoLevels(stored.levels.auto),
        fixed: {
          low: Number.isFinite(stored.levels.fixed.low) ? Math.max(0, stored.levels.fixed.low) : 0,
          high: Number.isFinite(stored.levels.fixed.high) ? Math.max(0, stored.levels.fixed.high) : 65535
        }
      }
    };
  }

  #clearFrames(): void {
    this.#lastDeliverySequences.clear();
    this.#renderer.clear();
    this.#stream.flush();
    for (const channel of this.channels) {
      channel.overviewFrame = null;
      channel.viewportFrame = null;
    }
    this.redrawGeneration++;
  }

  #applyStatus = (status: InstrumentStatus, stateCursor = this.#previewStateCursor): void => {
    this.#latestStateCursor = stateCursor;
    this.#fov = status.fov;
    this.previewing = status.activity.kind !== 'idle';
    const imaging = status.state.imaging;
    // List only the channels that stream: those of the running preview or capture, or those preview would run.
    const activity = status.activity;
    const names = (activity.kind === 'idle' ? status.preview_channels : activity.channels).slice(0, MAX_CHANNELS);
    const streamChanged = status.stream_revision !== this.#streamRevision;
    const profileChanged = status.active_profile_id !== this.#activeProfileId;
    const channelsChanged = this.channels.some((channel, index) => (channel.name ?? '') !== (names[index] ?? ''));
    if (!streamChanged && !profileChanged && !channelsChanged) {
      let changed = false;
      for (const channel of this.channels) {
        const base = baseChannelName(channel.name);
        channel.config = base ? imaging.channels[base] : undefined;
        const resolved = resolveColormap(channel.preferences.colormap, channel.config, channel.name);
        changed ||= channel.resolvedColormap !== resolved;
        channel.resolvedColormap = resolved;
      }
      if (changed) this.redrawGeneration++;
      this.zoomModel.value = 1 / this.#zoomExtent(this.viewport);
      return;
    }

    this.#streamRevision = status.stream_revision;
    if (streamChanged) this.#previewStateCursor = stateCursor;
    this.#activeProfileId = status.active_profile_id;
    if (streamChanged) this.#stream.flush();
    this.#lastDeliverySequences.clear();
    this.#renderer.clear();
    for (let index = 0; index < MAX_CHANNELS; index++) {
      const channel = this.channels[index];
      channel.overviewFrame = null;
      channel.viewportFrame = null;
      channel.latestHistogram = null;
      channel.levelsAppliedDeliveryStreamId = null;
      const nameChanged = (channel.name ?? '') !== (names[index] ?? '');
      if (nameChanged) {
        channel.visible = names[index] !== undefined;
        channel.name = names[index];
        channel.sensorWidth = 0;
        channel.sensorHeight = 0;
        channel.displayWidth = 0;
        channel.displayHeight = 0;
        channel.displayOffsetX = 0;
        channel.displayOffsetY = 0;
        channel.fineRotationDeg = 0;
        channel.arrivals.overview.length = 0;
        channel.arrivals.viewport.length = 0;
      }
      const base = baseChannelName(channel.name);
      channel.config = base ? imaging.channels[base] : undefined;
      channel.baseRotationDeg = this.#detection[channel.config?.detection ?? '']?.rotation_deg ?? 0;
      if (profileChanged || nameChanged) {
        channel.signalScale = null;
        channel.preferences = channel.name ? this.#loadChannelPreferences(channel.name) : defaultChannelPreferences();
        const cameraPrefs = channel.name
          ? this.#loadCameraPreferences(channelCameraKey(channel))
          : { rotationOffsetDeg: 0, scale: 1 };
        channel.rotationOffsetDeg = cameraPrefs.rotationOffsetDeg;
        channel.scale = cameraPrefs.scale;
      }
      channel.resolvedColormap = resolveColormap(channel.preferences.colormap, channel.config, channel.name);
      if (!channel.name) continue;
    }
    this.zoomModel.value = 1 / this.#zoomExtent(this.viewport);
    this.redrawGeneration++;
  };

  async #handleFrame(frame: DecodedPreviewFrame): Promise<void> {
    if (
      frame.delivery.state_cursor.stream_id !== this.#previewStateCursor.stream_id ||
      frame.delivery.state_cursor.seq < this.#previewStateCursor.seq ||
      frame.delivery.state_cursor.seq > this.#latestStateCursor.seq
    )
      return;
    const channel = this.channels.find((candidate) => candidate.name === frame.delivery.channel_id);
    if (!channel) return;
    const key = `${frame.delivery.channel_id}:${frame.source.layer}`;
    const previous = this.#lastDeliverySequences.get(key) ?? -1;
    if (frame.delivery.seq <= previous) return;
    this.#lastDeliverySequences.set(key, frame.delivery.seq);

    try {
      if (!(await this.#renderer.upload(frame))) return;
    } catch (error) {
      this.error = error instanceof Error ? error.message : String(error);
      return;
    }
    if (this.#lastDeliverySequences.get(key) !== frame.delivery.seq) return;
    const metadata = { ...frame.source, position_um: frame.delivery.position_um, fov: this.#fov };
    if (frame.source.layer === 'overview') {
      const prevValidBits = channel.overviewFrame?.valid_bits;
      channel.sensorWidth = frame.source.sensor_width;
      channel.sensorHeight = frame.source.sensor_height;
      channel.overviewFrame = metadata;
      if (frame.histogram) channel.latestHistogram = frame.histogram;
      if (calibrationOverlayColor(channel.name)) {
        // Calibration overlay pairs arrive pre-normalized on one shared scale to prevent additive saturation.
        channel.levelsAppliedDeliveryStreamId = String(this.#streamRevision);
        this.#setCurrentLevels(channel, 0, 1);
      } else if (
        channel.levelsAppliedDeliveryStreamId !== String(this.#streamRevision) ||
        (prevValidBits !== undefined && prevValidBits !== frame.source.valid_bits)
      ) {
        if (channel.preferences.levels.mode === 'auto') this.autoLevel(frame.delivery.channel_id);
        else this.#applyFixedLevels(channel);
      }
    } else {
      if (!channel.overviewFrame) {
        channel.sensorWidth = frame.source.sensor_width;
        channel.sensorHeight = frame.source.sensor_height;
      }
      channel.viewportFrame = metadata;
    }
    channel.recordArrival(frame.source.layer);
    this.zoomModel.value = 1 / this.#zoomExtent(this.viewport);
    this.redrawGeneration++;
  }
}
