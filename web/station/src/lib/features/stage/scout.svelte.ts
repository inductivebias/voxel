import type { MaskEdit, RoiStrip } from './RoiOverlay.svelte';

export interface ScoutRunInfo {
  id: string;
  name: string;
  path: string;
  modified_at?: string;
  shape: [number, number, number, number];
  scale?: [number, number, number, number];
  translation?: [number, number, number, number];
  bounds: { x: number; y: number; width: number; height: number };
  z_positions: number[];
  dtype?: string;
  live?: boolean;
}

export interface ScoutStatus {
  running: boolean;
  rows_done: number;
  rows_total: number;
  current_x_um: number | null;
  current_y_um: number | null;
  current_z_um: number | null;
  z_positions_um: number[];
  on_tissue: boolean | null;
  latest_snr: number | null;
  elapsed_s: number;
  eta_s: number | null;
  samples_count: number;
  latest_overview_id: string | null;
  strips_planned: number;
  warnings: string[];
  error: string | null;
}

interface ScoutPlanResponse {
  task_id: string;
  strips_planned: number;
  z_min_um: number;
  z_max_um: number;
  strips: RoiStrip[];
}

export interface ScoutTarget {
  stationId: string;
  sessionId: string;
  lasers: string[];
  zPosition: number | null;
}

export interface LoadedImage {
  img: HTMLImageElement;
  url: string;
  rev: number;
}

export const SCOUT_COLORS = ['#38bdf8', '#f472b6', '#34d399', '#fbbf24', '#a78bfa'];

const CONTRAST_EXP = Math.log(0.1) / Math.log(0.5);
const sliderToNorm = (s: number) => Math.pow(Math.max(0, Math.min(1, s)), CONTRAST_EXP);
const normToSlider = (u: number) => Math.pow(Math.max(0, Math.min(1, u)), 1 / CONTRAST_EXP);

export function parseZPositionsUm(raw: string): number[] | null {
  const vals = raw
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean)
    .map(Number)
    .filter(Number.isFinite);
  return vals.length > 0 ? vals.map((mm) => mm * 1000) : null;
}

export class ScoutController {
  private readonly getTarget: () => ScoutTarget | null;

  runs = $state<ScoutRunInfo[]>([]);
  selectedIds = $state<string[]>([]);
  hiddenIds = $state<string[]>([]);
  images = $state<Record<string, LoadedImage>>({});
  heatmaps = $state<Record<string, LoadedImage>>({});

  panelOpen = $state(true);
  activeTab = $state<'layers' | 'scout' | 'roi'>('layers');

  zMode = $state<'mean' | 'max' | 'slice'>('mean');
  zIdx = $state(0);
  maxDim = $state(2048);
  vminSlider = $state(0.0);
  vmaxSlider = $state(1.0);
  opacity = $state(0.85);
  clickToMove = $state(false);

  browseOpen = $state(false);
  browseDir = $state('');
  browseParent = $state<string | null>(null);
  browseFolders = $state<string[]>([]);
  browseZarrs = $state<string[]>([]);
  browseError = $state('');

  scoutStatus = $state<ScoutStatus>({
    running: false,
    rows_done: 0,
    rows_total: 0,
    current_x_um: null,
    current_y_um: null,
    current_z_um: null,
    z_positions_um: [],
    on_tissue: null,
    latest_snr: null,
    elapsed_s: 0,
    eta_s: null,
    samples_count: 0,
    latest_overview_id: null,
    strips_planned: 0,
    warnings: [],
    error: null
  });
  expMs = $state(10);
  laserId = $state('');
  powerMw = $state(150);
  zPositionsText = $state('');
  bracket3d = $state(false);
  useCustomXy = $state(false);
  xMinMm = $state(20);
  xMaxMm = $state(130);
  yMinMm = $state(20);
  yMaxMm = $state(82);

  showHeatmap = $state(false);
  showRoi = $state(true);
  confidence = $state(0.2);
  marginXMm = $state(1.0);
  marginYMm = $state(1.0);
  marginZMm = $state(0.5);
  brushMode = $state<'add' | 'erase' | null>(null);
  brushSizeMm = $state(2.0);
  maskEdits = $state<MaskEdit[]>([]);
  roiStrips = $state<RoiStrip[]>([]);
  roiSummary = $state('');
  roiBusy = $state(false);
  roiError = $state('');

  private liveTick = $state(0);
  private lastStationId: string | null = null;
  private knownLiveIds = new Set<string>();
  private seqs = { images: new Map<string, number>(), heatmaps: new Map<string, number>() };
  private roiSeq = 0;
  private timers: Record<string, ReturnType<typeof setTimeout> | null> = {};
  private disposed = false;

  readonly visibleRuns = $derived(this.runs.filter((r) => !this.hiddenIds.includes(r.id)));
  readonly activeRun = $derived(
    this.visibleRuns.find((r) => r.id === (this.selectedIds[0] ?? this.visibleRuns[0]?.id)) ?? null
  );
  readonly bitMax = $derived(this.activeRun?.dtype?.includes('16') ? 65535 : 255);
  readonly vmin = $derived(sliderToNorm(this.vminSlider) * this.bitMax);
  readonly vmax = $derived(sliderToNorm(this.vmaxSlider) * this.bitMax);
  readonly maxZSlices = $derived(Math.max(1, this.activeRun?.z_positions.length ?? 1));
  readonly anyLive = $derived(this.runs.some((r) => r.live));
  readonly progressLabel = $derived.by(() => {
    const st = this.scoutStatus;
    if (!st.running) return '';
    const yTxt = st.current_y_um != null ? ` · y=${(st.current_y_um / 1000).toFixed(1)}mm` : '';
    return `${st.rows_done}/${st.rows_total || '?'}${yTxt}`;
  });

  constructor(getTarget: () => ScoutTarget | null) {
    this.getTarget = getTarget;
  }

  private stationBase = (stationId: string) => `/api/stations/${encodeURIComponent(stationId)}`;
  private instBase = (t: ScoutTarget) =>
    `${this.stationBase(t.stationId)}/sessions/${encodeURIComponent(t.sessionId)}/instrument`;

  private setTimer(key: string, fn: () => void, ms: number): void {
    if (this.timers[key]) clearTimeout(this.timers[key]);
    if (!this.disposed) this.timers[key] = setTimeout(fn, ms);
  }

  private saveHidden(stationId: string, next: string[]): void {
    this.hiddenIds = next;
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(`voxel.scout.hidden.${stationId}`, JSON.stringify(next));
    }
  }

  syncTarget(): void {
    const t = this.getTarget();
    if (!t || t.stationId === this.lastStationId) return;
    this.lastStationId = t.stationId;
    try {
      const parsed =
        typeof localStorage !== 'undefined'
          ? JSON.parse(localStorage.getItem(`voxel.scout.hidden.${t.stationId}`) ?? '[]')
          : [];
      this.hiddenIds = Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === 'string') : [];
    } catch {
      this.hiddenIds = [];
    }
    this.knownLiveIds.clear();
    void this.refreshRuns();
    void this.pollScoutStatus();
    void this.loadSavedRoi();
  }

  schedulePoll(): void {
    this.setTimer(
      'poll',
      () => void this.refreshRuns().finally(() => this.schedulePoll()),
      this.anyLive || this.scoutStatus.running ? 1000 : 2500
    );
  }

  async refreshRuns(): Promise<void> {
    const t = this.getTarget();
    if (!t || this.disposed) return;
    try {
      const res = await fetch(`${this.stationBase(t.stationId)}/scouts`);
      if (!res.ok || this.disposed) return;
      const list: ScoutRunInfo[] = await res.json();
      const prevLive = this.knownLiveIds;
      const nextLive = new Set(list.filter((r) => r.live).map((r) => r.id));
      let newLive: string | null = null;
      for (const id of nextLive) {
        if (!prevLive.has(id)) {
          newLive = id;
          if (this.hiddenIds.includes(id))
            this.saveHidden(
              t.stationId,
              this.hiddenIds.filter((h) => h !== id)
            );
        }
      }
      const finishedLive = [...prevLive].some((id) => !nextLive.has(id));
      this.knownLiveIds = nextLive;
      this.runs = list;
      const visible = new Set(list.filter((r) => !this.hiddenIds.includes(r.id)).map((r) => r.id));
      if (newLive) {
        this.selectedIds = [newLive, ...this.selectedIds.filter((id) => id !== newLive)];
        void this.autoContrast(newLive);
      } else if (this.selectedIds.length === 0) {
        const first = list.find((r) => visible.has(r.id));
        if (first) this.selectedIds = [first.id];
      } else {
        this.selectedIds = this.selectedIds.filter((id) => visible.has(id));
      }
      if (nextLive.size > 0 || finishedLive) this.liveTick += 1;
    } catch {
      // ignore transient network errors
    }
  }

  toggleRun(id: string): void {
    this.selectedIds = this.selectedIds.includes(id)
      ? this.selectedIds.filter((i) => i !== id)
      : [...this.selectedIds, id];
  }

  hideRun(id: string): void {
    const t = this.getTarget();
    if (!t) return;
    if (!this.hiddenIds.includes(id)) this.saveHidden(t.stationId, [...this.hiddenIds, id]);
    this.selectedIds = this.selectedIds.filter((i) => i !== id);
  }

  clearAllRuns(): void {
    const t = this.getTarget();
    if (!t) return;
    this.saveHidden(t.stationId, Array.from(new Set([...this.hiddenIds, ...this.runs.map((r) => r.id)])));
    this.selectedIds = [];
  }

  restoreHiddenRuns(): void {
    const t = this.getTarget();
    if (!t) return;
    this.saveHidden(t.stationId, []);
    if (this.selectedIds.length === 0 && this.runs.length > 0) this.selectedIds = [this.runs[0].id];
  }

  async loadBrowse(dir?: string): Promise<void> {
    const t = this.getTarget();
    if (!t) return;
    this.browseError = '';
    try {
      const q = dir ? `?dir=${encodeURIComponent(dir)}` : '';
      const res = await fetch(`${this.stationBase(t.stationId)}/scouts/browse${q}`);
      if (!res.ok) {
        this.browseError = `HTTP ${res.status}`;
        return;
      }
      const data: { dir: string; parent: string | null; folders: string[]; zarrs: string[] } = await res.json();
      this.browseDir = data.dir;
      this.browseParent = data.parent;
      this.browseFolders = data.folders;
      this.browseZarrs = data.zarrs;
    } catch (err) {
      this.browseError = err instanceof Error ? err.message : 'Browse failed';
    }
  }

  async openZarrPath(path: string): Promise<void> {
    const t = this.getTarget();
    if (!t) return;
    this.browseError = '';
    try {
      const res = await fetch(`${this.stationBase(t.stationId)}/scouts/register`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path })
      });
      if (!res.ok) {
        this.browseError = (await res.text().catch(() => '')) || `HTTP ${res.status}`;
        return;
      }
      const info: ScoutRunInfo = await res.json();
      this.browseOpen = false;
      this.saveHidden(
        t.stationId,
        this.hiddenIds.filter((id) => id !== info.id)
      );
      await this.refreshRuns();
      this.selectedIds = [info.id, ...this.selectedIds.filter((id) => id !== info.id)];
      void this.autoContrast(info.id);
    } catch (err) {
      this.browseError = err instanceof Error ? err.message : 'Open failed';
    }
  }

  async autoContrast(runId?: string): Promise<void> {
    const t = this.getTarget();
    const rid = runId ?? this.activeRun?.id;
    if (!t || !rid) return;
    try {
      const params = new URLSearchParams({ z_mode: this.zMode, z_idx: String(this.zIdx) });
      const res = await fetch(`${this.stationBase(t.stationId)}/scouts/${encodeURIComponent(rid)}/stats?${params}`);
      if (!res.ok) return;
      const stats: { min: number; p99: number } = await res.json();
      const maxScale = this.runs.find((r) => r.id === rid)?.dtype?.includes('16') ? 65535 : 255;
      const uMin = Math.max(0, Math.min(1, stats.min / maxScale));
      const uMax = Math.max(uMin + 1 / maxScale, Math.min(1, stats.p99 / maxScale));
      this.vminSlider = normToSlider(uMin);
      this.vmaxSlider = normToSlider(uMax);
    } catch {
      // ignore
    }
  }

  private queueMapLoads(
    mapKey: 'images' | 'heatmaps',
    endpoint: string,
    extra: Record<string, string>,
    delayMs: number
  ): void {
    const t = this.getTarget();
    if (!t) return;
    const ids = [...this.selectedIds];
    const base = {
      z_mode: this.zMode,
      z_idx: String(this.zIdx),
      max_dim: String(this.maxDim),
      t: String(this.liveTick),
      ...extra
    };
    this.setTimer(
      mapKey,
      () => {
        for (const id of ids) {
          const seq = (this.seqs[mapKey].get(id) ?? 0) + 1;
          this.seqs[mapKey].set(id, seq);
          const url = `${this.stationBase(t.stationId)}/scouts/${encodeURIComponent(id)}/${endpoint}?${new URLSearchParams(base)}`;
          const stale = () => this.disposed || this.seqs[mapKey].get(id) !== seq;
          void fetch(url)
            .then(async (res) => {
              if (!res.ok || stale()) return;
              const objUrl = URL.createObjectURL(await res.blob());
              const img = new globalThis.Image();
              const ok = await new Promise<boolean>((r) => {
                img.onload = () => r(true);
                img.onerror = () => r(false);
                img.src = objUrl;
              });
              if (!ok || stale()) {
                URL.revokeObjectURL(objUrl);
                return;
              }
              const prev = this[mapKey][id];
              if (prev && prev.url !== objUrl) URL.revokeObjectURL(prev.url);
              this[mapKey] = { ...this[mapKey], [id]: { img, url: objUrl, rev: (prev?.rev ?? 0) + 1 } };
            })
            .catch(() => {});
        }
      },
      delayMs
    );
  }

  queueImageLoads(): void {
    this.queueMapLoads('images', 'image', { vmin: String(this.vmin), vmax: String(this.vmax) }, 60);
  }

  queueHeatmapLoads(): void {
    if (this.showHeatmap) this.queueMapLoads('heatmaps', 'heatmap', { confidence: String(this.confidence) }, 100);
  }

  async startScout(): Promise<void> {
    const t = this.getTarget();
    if (!t || this.scoutStatus.running) return;
    let zList = parseZPositionsUm(this.zPositionsText);
    if (!zList && this.bracket3d && t.zPosition != null) {
      zList = [t.zPosition - 1000, t.zPosition, t.zPosition + 1000];
    }
    const body: Record<string, unknown> = {
      exposure_ms: this.expMs > 0 ? this.expMs : null,
      laser_id: this.laserId || null,
      laser_power_mw: this.powerMw > 0 ? this.powerMw : null,
      z_positions_um: zList,
      z_probe_points: this.bracket3d ? 9 : null,
      z_probe_span_um: this.bracket3d ? 2000.0 : null
    };
    if (this.useCustomXy) {
      body.x_range_um = [Math.min(this.xMinMm, this.xMaxMm) * 1000, Math.max(this.xMinMm, this.xMaxMm) * 1000];
      body.y_range_um = [Math.min(this.yMinMm, this.yMaxMm) * 1000, Math.max(this.yMinMm, this.yMaxMm) * 1000];
    }
    try {
      const res = await fetch(`${this.instBase(t)}/scout`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      });
      if (!res.ok) return;
      const st: ScoutStatus = await res.json();
      this.scoutStatus = st;
      await this.refreshRuns();
      if (st.latest_overview_id && !this.selectedIds.includes(st.latest_overview_id)) {
        this.selectedIds = [st.latest_overview_id, ...this.selectedIds];
      }
      this.setTimer('status', () => void this.pollScoutStatus(), 1000);
      this.schedulePoll();
    } catch {
      // ignore
    }
  }

  async cancelScout(): Promise<void> {
    const t = this.getTarget();
    if (!t) return;
    try {
      const res = await fetch(`${this.instBase(t)}/scout/cancel`, { method: 'POST' });
      if (res.ok) this.scoutStatus = await res.json();
    } catch {
      // ignore
    }
  }

  async pollScoutStatus(): Promise<void> {
    const t = this.getTarget();
    if (!t || this.disposed) return;
    try {
      const res = await fetch(`${this.instBase(t)}/scout`);
      if (!res.ok) return;
      const st: ScoutStatus = await res.json();
      this.scoutStatus = st;
      if (st.running) {
        this.liveTick += 1;
        this.setTimer('status', () => void this.pollScoutStatus(), 1000);
      } else {
        await this.refreshRuns();
      }
    } catch {
      // ignore
    }
  }

  async loadSavedRoi(): Promise<void> {
    const t = this.getTarget();
    if (!t) return;
    try {
      const res = await fetch(`${this.instBase(t)}/scouts/current-roi`);
      if (!res.ok) return;
      const data: ScoutPlanResponse = await res.json();
      this.roiStrips = data.strips;
      this.roiSummary = `${data.strips_planned} strips · Z ${(data.z_min_um / 1000).toFixed(2)}–${(data.z_max_um / 1000).toFixed(2)} mm`;
    } catch {
      // ignore 404
    }
  }

  schedulePreviewRoi(): void {
    if (this.activeRun && !this.activeRun.live) this.setTimer('roi', () => void this.runPlan(false), 180);
  }

  private async runPlan(commit: boolean): Promise<void> {
    const t = this.getTarget();
    const run = this.activeRun;
    if (!t || !run || run.live || (commit && this.roiBusy)) return;
    const seq = ++this.roiSeq;
    if (commit) this.roiBusy = true;
    this.roiError = '';
    try {
      const res = await fetch(`${this.instBase(t)}/scouts/${encodeURIComponent(run.id)}/plan`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          confidence: this.confidence,
          margin_x_um: this.marginXMm * 1000,
          margin_y_um: this.marginYMm * 1000,
          margin_z_um: this.marginZMm * 1000,
          edits: this.maskEdits.length > 0 ? this.maskEdits : null,
          commit
        })
      });
      if (!commit && seq !== this.roiSeq) return;
      if (!res.ok) {
        this.roiError = (await res.text().catch(() => '')) || `HTTP ${res.status}`;
        return;
      }
      const data: ScoutPlanResponse = await res.json();
      if (!commit && seq !== this.roiSeq) return;
      this.roiStrips = data.strips;
      const prefix = commit ? 'Saved ' : '';
      this.roiSummary = `${prefix}${data.strips_planned} strips · Z ${(data.z_min_um / 1000).toFixed(2)}–${(data.z_max_um / 1000).toFixed(2)} mm`;
    } catch (err) {
      if (commit || seq === this.roiSeq) this.roiError = err instanceof Error ? err.message : 'Plan failed';
    } finally {
      if (commit) this.roiBusy = false;
    }
  }

  applyRoi = () => this.runPlan(true);

  clearBrushEdits(): void {
    this.maskEdits = [];
    this.schedulePreviewRoi();
  }

  destroy(): void {
    this.disposed = true;
    for (const timer of Object.values(this.timers)) if (timer) clearTimeout(timer);
    for (const entry of Object.values(this.images)) URL.revokeObjectURL(entry.url);
    for (const entry of Object.values(this.heatmaps)) URL.revokeObjectURL(entry.url);
  }
}
