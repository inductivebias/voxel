<script lang="ts">
  import { onMount } from 'svelte';
  import { Group } from 'svelte-konva';

  import { Button } from '@voxel/kit';
  import { RefreshCw } from '@voxel/kit/icons';

  import CentimeterGrid from './CentimeterGrid.svelte';
  import type { Bounds, Orientation, Point, Viewport } from './geometry';
  import Image from './Image.svelte';
  import Position from './Position.svelte';
  import RoiOverlay, { type MaskEdit, type RoiStrip } from './RoiOverlay.svelte';
  import StageCanvas from './StageCanvas.svelte';

  export interface ScoutRunInfo {
    id: string;
    name: string;
    path: string;
    modified_at: string;
    shape: [number, number, number, number];
    scale: [number, number, number, number];
    translation: [number, number, number, number];
    bounds: { x: number; y: number; width: number; height: number };
    z_positions: number[];
    dtype?: string;
    live?: boolean;
  }

  type ZMode = 'mean' | 'max' | 'slice';

  let {
    stationId,
    sessionId,
    bounds,
    travelBounds,
    orientation,
    position,
    zPosition = null,
    target = null,
    fov = null,
    onMove
  }: {
    stationId: string;
    sessionId: string;
    bounds: Bounds;
    travelBounds?: Bounds | null;
    orientation: Orientation;
    position: Point | null;
    zPosition?: number | null;
    target?: Point | null;
    fov?: { width: number; height: number } | null;
    onMove: (point: Point) => void;
  } = $props();

  let runs = $state<ScoutRunInfo[]>([]);
  let selectedIds = $state<string[]>([]);
  let loading = $state(false);
  let error = $state<string | null>(null);

  const CONTRAST_EXP = Math.log(0.1) / Math.log(0.5); // s=0.5 maps to 0.1 (bottom 10% across bottom 50% of slider)
  const sliderToNorm = (s: number) => Math.pow(Math.max(0, Math.min(1, s)), CONTRAST_EXP);
  const normToSlider = (u: number) => Math.pow(Math.max(0, Math.min(1, u)), 1 / CONTRAST_EXP);

  let zMode = $state<ZMode>('mean');
  let zIdx = $state(0);
  let maxDim = $state(2048);
  let vminSlider = $state(0.0);
  let vmaxSlider = $state(1.0);
  const activeRun = $derived(runs.find((r) => r.id === (selectedIds[0] ?? runs[0]?.id)) ?? null);
  const bitMax = $derived(activeRun?.dtype?.includes('16') ? 65535 : 255);
  const vmin = $derived(sliderToNorm(vminSlider) * bitMax);
  const vmax = $derived(sliderToNorm(vmaxSlider) * bitMax);
  let opacity = $state(0.85);
  let showHeatmap = $state(false);
  let showRoi = $state(true);
  let confidence = $state(0.2);
  let marginXMm = $state(1.0);
  let marginYMm = $state(1.0);
  let marginZMm = $state(0.5);
  let brushMode = $state<'add' | 'erase' | null>(null);
  let brushSizeMm = $state(4.0);
  let maskEdits = $state<MaskEdit[]>([]);
  let editVersion = $state(0);
  let planningRoi = $state(false);
  let roiDirty = $state(false);
  let userEditedRoi = $state(false);
  let autoApplyTimer: ReturnType<typeof setTimeout> | null = null;
  let planSummary = $state<string | null>(null);
  let roiPreview = $state<{
    strips_planned: number;
    z_min_um: number;
    z_max_um: number;
    strips: RoiStrip[];
  } | null>(null);
  let clickToMove = $state(true);
  let useCustomXyWindow = $state(false);
  let xMinMm = $state(20);
  let xMaxMm = $state(130);
  let yMinMm = $state(20);
  let yMaxMm = $state(82);

  let hiddenIds = $state<string[]>(
    typeof localStorage !== 'undefined'
      ? JSON.parse(localStorage.getItem(`voxel.scout.hidden.${stationId}`) ?? '[]')
      : []
  );
  const visibleRuns = $derived(runs.filter((r) => !hiddenIds.includes(r.id)));

  function persistHidden(next: string[]) {
    hiddenIds = next;
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(`voxel.scout.hidden.${stationId}`, JSON.stringify(next));
    }
  }

  function hideRun(id: string) {
    selectedIds = selectedIds.filter((s) => s !== id);
    if (!hiddenIds.includes(id)) persistHidden([...hiddenIds, id]);
  }

  function clearAllRuns() {
    selectedIds = [];
    const next = [...new Set([...hiddenIds, ...runs.map((r) => r.id)])];
    persistHidden(next);
  }

  function restoreHiddenRuns() {
    persistHidden([]);
  }

  let browseOpen = $state(false);
  let browseDir = $state<string>('');
  let browseParent = $state<string | null>(null);
  let browseFolders = $state<string[]>([]);
  let browseZarrs = $state<string[]>([]);
  let browseError = $state<string | null>(null);
  let customZarrPath = $state('');

  async function loadBrowse(dir?: string) {
    browseError = null;
    try {
      const q = dir ? `?dir=${encodeURIComponent(dir)}` : '';
      const res = await fetch(`/api/stations/${encodeURIComponent(stationId)}/scouts/browse${q}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      browseDir = data.dir;
      browseParent = data.parent;
      browseFolders = data.folders;
      browseZarrs = data.zarrs;
      customZarrPath = data.dir;
    } catch (e) {
      browseError = e instanceof Error ? e.message : String(e);
    }
  }

  async function openZarrPath(path: string) {
    browseError = null;
    try {
      const res = await fetch(`/api/stations/${encodeURIComponent(stationId)}/scouts/register`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path })
      });
      if (!res.ok) {
        const msg = await res.json().catch(() => ({}));
        throw new Error(msg.detail ?? `HTTP ${res.status}`);
      }
      const info: ScoutRunInfo = await res.json();
      if (hiddenIds.includes(info.id)) persistHidden(hiddenIds.filter((id) => id !== info.id));
      await loadRuns();
      if (!selectedIds.includes(info.id)) selectedIds = [info.id, ...selectedIds];
      browseOpen = false;
    } catch (e) {
      browseError = e instanceof Error ? e.message : String(e);
    }
  }
  let scoutRunning = $state(false);
  let scoutProgress = $state('');
  let activeRunId = $state<string | null>(null);
  let scoutOnTissue = $state<boolean | null>(null);
  let scoutCurrentZUm = $state<number | null>(null);
  let scoutElapsedS = $state(0);
  let scoutEtaS = $state<number | null>(null);
  let scoutWarnings = $state<string[]>([]);
  let scoutExpMs = $state(10);
  let scoutLaserId = $state('laser_488');
  let scoutPowerMw = $state(50);
  let zPlanesMmInput = $state('');
  let scout3dBracket = $state(true);
  let liveTick = $state(0);
  let viewport = $state<Viewport | null>(null);

  function fmtDuration(seconds: number | null): string {
    if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return '--:--';
    const total = Math.round(seconds);
    const hrs = Math.floor(total / 3600);
    const mins = Math.floor((total % 3600) / 60);
    const secs = total % 60;
    const mm = String(mins).padStart(2, '0');
    const ss = String(secs).padStart(2, '0');
    return hrs > 0 ? `${hrs}:${mm}:${ss}` : `${mm}:${ss}`;
  }

  function fmtZSummary(zs: number[]): string {
    if (!zs.length) return '—';
    const lo = Math.min(...zs) / 1000;
    const hi = Math.max(...zs) / 1000;
    return Math.abs(hi - lo) < 0.005 ? `${lo.toFixed(2)} mm` : `${lo.toFixed(2)}–${hi.toFixed(2)} mm`;
  }

  function parseZPositionsUm(): number[] | null {
    const raw = zPlanesMmInput.trim();
    if (!raw) return null;
    const vals = raw
      .split(',')
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n))
      .map((mm) => mm * 1000);
    return vals.length > 0 ? vals : null;
  }

  $effect(() => {
    if (!scoutRunning) return;
    const id = setInterval(() => {
      scoutElapsedS += 1;
      if (scoutEtaS != null && scoutEtaS > 0) scoutEtaS = Math.max(0, scoutEtaS - 1);
    }, 1000);
    return () => clearInterval(id);
  });

  async function startScout() {
    const base = `/api/stations/${encodeURIComponent(stationId)}/sessions/${encodeURIComponent(sessionId)}/instrument`;
    try {
      const zPositionsUm = parseZPositionsUm();
      const res = await fetch(`${base}/scout`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          exposure_ms: scoutExpMs > 0 ? scoutExpMs : null,
          laser_id: scoutLaserId || null,
          laser_power_mw: scoutPowerMw > 0 ? scoutPowerMw : null,
          z_positions_um: zPositionsUm,
          z_probe_points: scout3dBracket ? 9 : 0,
          z_probe_span_um: scout3dBracket ? 2000 : 0,
          ...(useCustomXyWindow && xMaxMm > xMinMm && yMaxMm > yMinMm
            ? {
                x_range_um: [xMinMm * 1000, xMaxMm * 1000],
                y_range_um: [yMinMm * 1000, yMaxMm * 1000]
              }
            : {})
        })
      });
      if (!res.ok) {
        error = `Scout failed: HTTP ${res.status}`;
        return;
      }
      const initSt: {
        latest_overview_id: string | null;
        elapsed_s?: number;
        eta_s?: number | null;
        current_z_um?: number | null;
        z_positions_um?: number[];
      } = await res.json();
      scoutRunning = true;
      activeRunId = initSt.latest_overview_id;
      scoutOnTissue = null;
      scoutCurrentZUm = initSt.current_z_um ?? initSt.z_positions_um?.[0] ?? zPosition ?? null;
      scoutElapsedS = initSt.elapsed_s ?? 0;
      scoutEtaS = initSt.eta_s ?? null;
      scoutWarnings = [];
      scoutProgress = 'starting…';
      await loadRuns();
      selectedIds = initSt.latest_overview_id ? [initSt.latest_overview_id] : [];
      const poll = async () => {
        const stRes = await fetch(`${base}/scout`);
        if (!stRes.ok) {
          scoutRunning = false;
          return;
        }
        const st: {
          running: boolean;
          rows_done: number;
          rows_total: number;
          current_y_um: number | null;
          current_z_um: number | null;
          on_tissue: boolean | null;
          elapsed_s: number;
          eta_s: number | null;
          latest_overview_id: string | null;
          warnings?: string[];
          error: string | null;
        } = await stRes.json();
        scoutRunning = st.running;
        if (st.latest_overview_id) activeRunId = st.latest_overview_id;
        scoutOnTissue = st.on_tissue;
        if (st.current_z_um != null) scoutCurrentZUm = st.current_z_um;
        scoutElapsedS = st.elapsed_s;
        scoutEtaS = st.eta_s;
        if (st.warnings) scoutWarnings = st.warnings;
        const yTxt = st.current_y_um != null ? ` · y=${(st.current_y_um / 1000).toFixed(1)}mm` : '';
        scoutProgress = st.running ? `${st.rows_done}/${st.rows_total || '?'}${yTxt}` : '';
        if (st.error) error = st.error;
        if (st.latest_overview_id) {
          const inRuns = runs.some((r) => r.id === st.latest_overview_id);
          const isSelected = selectedIds.includes(st.latest_overview_id);
          if (!inRuns || !isSelected) {
            await loadRuns();
            selectedIds = [st.latest_overview_id];
          }
        }
        liveTick += 1;
        if (st.running) {
          setTimeout(() => void poll(), 1000);
        } else {
          await loadRuns();
          await loadSavedRoi();
        }
      };
      setTimeout(() => void poll(), 1000);
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
      scoutRunning = false;
    }
  }

  async function cancelScout() {
    const base = `/api/stations/${encodeURIComponent(stationId)}/sessions/${encodeURIComponent(sessionId)}/instrument`;
    await fetch(`${base}/scout/cancel`, { method: 'POST' });
    scoutProgress = 'cancelling…';
  }

  let images = $state<Record<string, { img: HTMLImageElement; rev: number }>>({});
  let heatmapImages = $state<Record<string, { img: HTMLImageElement; rev: number }>>({});
  const imageSeq: Record<string, number> = {};
  const heatmapSeq: Record<string, number> = {};

  const OVERLAY_COLORS = ['#38bdf8', '#f472b6', '#34d399', '#fbbf24', '#a78bfa'];

  let knownLiveIds = new Set<string>();
  const lastLiveMtime: Record<string, string> = {};

  async function loadRuns(quiet = false) {
    if (!quiet) {
      loading = true;
      error = null;
    }
    try {
      const res = await fetch(`/api/stations/${encodeURIComponent(stationId)}/scouts`);
      if (!res.ok) {
        if (!quiet) throw new Error(`HTTP ${res.status}`);
        return;
      }
      const list: ScoutRunInfo[] = await res.json();
      runs = list;
      const liveNow = list.filter((r) => r.live);
      let shouldTick = false;
      let shouldAutoContrast = false;
      for (const r of liveNow) {
        if (!knownLiveIds.has(r.id)) {
          // Auto-select newly started live 2D overview so it appears immediately on the stage map.
          if (hiddenIds.includes(r.id)) persistHidden(hiddenIds.filter((id) => id !== r.id));
          if (!selectedIds.includes(r.id)) selectedIds = [r.id, ...selectedIds];
          shouldTick = true;
          shouldAutoContrast = true;
        } else if (lastLiveMtime[r.id] !== r.modified_at) {
          shouldTick = true;
        }
        lastLiveMtime[r.id] = r.modified_at;
      }
      for (const oldId of knownLiveIds) {
        if (!liveNow.some((r) => r.id === oldId)) {
          // Transitioned from live snapshot to final full-res OME-Zarr: reload once.
          delete lastLiveMtime[oldId];
          shouldTick = true;
        }
      }
      knownLiveIds = new Set(liveNow.map((r) => r.id));
      if (selectedIds.length === 0 && list.length > 0) {
        selectedIds = [list[0].id];
      } else {
        selectedIds = selectedIds.filter((id) => list.some((r) => r.id === id));
      }
      if (shouldAutoContrast) void autoContrast();
      if (shouldTick) liveTick += 1;
    } catch (e) {
      if (!quiet) error = e instanceof Error ? e.message : String(e);
    } finally {
      if (!quiet) loading = false;
    }
  }

  async function autoContrast() {
    const rid = selectedIds[0] ?? runs[0]?.id;
    if (!rid) return;
    try {
      const params = new URLSearchParams({ z_mode: zMode, z_idx: String(zIdx) });
      const res = await fetch(
        `/api/stations/${encodeURIComponent(stationId)}/scouts/${encodeURIComponent(rid)}/stats?${params}`
      );
      if (!res.ok) return;
      const stats: { min: number; max: number; p1: number; p99: number } = await res.json();
      const maxScale = bitMax;
      const uMin = Math.max(0, Math.min(1, stats.min / maxScale));
      const uMax = Math.max(uMin + 1 / maxScale, Math.min(1, stats.p99 / maxScale));
      vminSlider = normToSlider(uMin);
      vmaxSlider = normToSlider(uMax);
    } catch {
      // ignore transient errors
    }
  }

  async function loadSavedRoi() {
    try {
      const base = `/api/stations/${encodeURIComponent(stationId)}/sessions/${encodeURIComponent(sessionId)}/instrument`;
      const res = await fetch(`${base}/scouts/current-roi`);
      if (!res.ok) return;
      const data: {
        task_id: string;
        strips_planned: number;
        z_min_um: number;
        z_max_um: number;
        strips: RoiStrip[];
      } = await res.json();
      roiPreview = {
        strips_planned: data.strips_planned,
        z_min_um: data.z_min_um,
        z_max_um: data.z_max_um,
        strips: data.strips ?? []
      };
      roiDirty = false;
    } catch {
      // ignore if no saved scout-roi yet
    }
  }

  function scheduleAutoApply() {
    userEditedRoi = true;
    roiDirty = true;
    if (autoApplyTimer) clearTimeout(autoApplyTimer);
    autoApplyTimer = setTimeout(() => {
      autoApplyTimer = null;
      void applyConfidenceRoi();
    }, 350);
  }

  async function applyConfidenceRoi() {
    const rid = selectedIds[0] ?? runs[0]?.id;
    if (!rid) return;
    planningRoi = true;
    planSummary = null;
    error = null;
    try {
      const base = `/api/stations/${encodeURIComponent(stationId)}/sessions/${encodeURIComponent(sessionId)}/instrument`;
      const res = await fetch(`${base}/scouts/${encodeURIComponent(rid)}/plan`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          confidence,
          margin_x_um: Math.max(0, marginXMm) * 1000,
          margin_y_um: Math.max(0, marginYMm) * 1000,
          margin_z_um: Math.max(0, marginZMm) * 1000,
          edits: maskEdits.length > 0 ? maskEdits : null
        })
      });
      if (!res.ok) {
        const msg = await res.text();
        error = `ROI plan failed: ${msg || `HTTP ${res.status}`}`;
        return;
      }
      const data: {
        task_id: string;
        strips_planned: number;
        x_min_um: number;
        x_max_um: number;
        y_min_um: number;
        y_max_um: number;
        z_min_um: number;
        z_max_um: number;
        strips: RoiStrip[];
      } = await res.json();
      roiPreview = {
        strips_planned: data.strips_planned,
        z_min_um: data.z_min_um,
        z_max_um: data.z_max_um,
        strips: data.strips
      };
      const zTxt =
        Math.abs(data.z_max_um - data.z_min_um) < 5
          ? `Z ${(data.z_min_um / 1000).toFixed(2)} mm`
          : `Z ${(data.z_min_um / 1000).toFixed(2)}–${(data.z_max_um / 1000).toFixed(2)} mm`;
      roiDirty = false;
      planSummary = `Saved ${data.task_id}: ${data.strips_planned} strips · ${zTxt}`;
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
    } finally {
      planningRoi = false;
    }
  }

  function toggleRun(id: string) {
    if (selectedIds.includes(id)) {
      selectedIds = selectedIds.filter((item) => item !== id);
    } else {
      selectedIds = [...selectedIds, id];
    }
  }

  function toStageBounds(b: ScoutRunInfo['bounds']): Bounds {
    return {
      minX: b.x,
      maxX: b.x + b.width,
      minY: b.y,
      maxY: b.y + b.height
    };
  }

  function clampPoint(p: Point): Point {
    const b = travelBounds ?? bounds;
    return {
      x: Math.max(b.minX, Math.min(b.maxX, p.x)),
      y: Math.max(b.minY, Math.min(b.maxY, p.y))
    };
  }

  const maxZCount = $derived.by(() => {
    let m = 1;
    for (const run of runs) {
      if (selectedIds.includes(run.id)) m = Math.max(m, run.z_positions.length);
    }
    return m;
  });

  $effect(() => {
    if (zIdx >= maxZCount) zIdx = Math.max(0, maxZCount - 1);
  });

  $effect(() => {
    const ids = [...selectedIds];
    const mode = zMode;
    const zi = zIdx;
    const md = maxDim;
    const lo = vmin;
    const hi = vmax;
    const sid = stationId;
    const _tick = liveTick;

    const timer = setTimeout(() => {
      for (const id of ids) {
        const params = new URLSearchParams({
          z_mode: mode,
          z_idx: String(zi),
          max_dim: String(md),
          vmin: String(lo),
          vmax: String(hi),
          t: String(_tick)
        });
        const seq = (imageSeq[id] ?? 0) + 1;
        imageSeq[id] = seq;
        const url = `/api/stations/${encodeURIComponent(sid)}/scouts/${encodeURIComponent(id)}/image?${params}`;
        const el = new globalThis.Image();
        el.crossOrigin = 'anonymous';
        el.onload = () => {
          if (imageSeq[id] !== seq) return;
          const prevRev = images[id]?.rev ?? 0;
          images = { ...images, [id]: { img: el, rev: prevRev + 1 } };
        };
        el.src = url;

        if (showHeatmap) {
          const hmSeq = (heatmapSeq[id] ?? 0) + 1;
          heatmapSeq[id] = hmSeq;
          const hmParams = new URLSearchParams({
            z_mode: mode,
            z_idx: String(zi),
            confidence: String(confidence),
            max_dim: String(md),
            t: String(_tick)
          });
          const hmUrl = `/api/stations/${encodeURIComponent(sid)}/scouts/${encodeURIComponent(id)}/heatmap?${hmParams}`;
          const hmEl = new globalThis.Image();
          hmEl.crossOrigin = 'anonymous';
          hmEl.onload = () => {
            if (heatmapSeq[id] !== hmSeq) return;
            const prevRev = heatmapImages[id]?.rev ?? 0;
            heatmapImages = { ...heatmapImages, [id]: { img: hmEl, rev: prevRev + 1 } };
          };
          hmEl.src = hmUrl;
        }
      }
    }, 60);
    return () => clearTimeout(timer);
  });

  let roiSeq = 0;
  $effect(() => {
    const rid = selectedIds[0] ?? runs[0]?.id;
    const conf = confidence;
    const mx = Math.max(0, marginXMm) * 1000;
    const my = Math.max(0, marginYMm) * 1000;
    const mz = Math.max(0, marginZMm) * 1000;
    void editVersion;
    const editsSnapshot = maskEdits;
    const sid = stationId;
    const enabled = showRoi;
    const running = scoutRunning;
    const edited = userEditedRoi;
    if (!enabled || !rid || running) {
      if (!enabled) roiPreview = null;
      return;
    }
    if (!edited) return;
    const seq = ++roiSeq;
    const params = new URLSearchParams({
      session_id: sessionId,
      confidence: String(conf),
      margin_x_um: String(mx),
      margin_y_um: String(my),
      margin_z_um: String(mz)
    });
    if (editsSnapshot.length > 0) params.set('edits', JSON.stringify(editsSnapshot));
    roiDirty = true;
    void fetch(`/api/stations/${encodeURIComponent(sid)}/scouts/${encodeURIComponent(rid)}/roi?${params}`)
      .then(async (res) => {
        if (!res.ok || seq !== roiSeq) {
          if (seq === roiSeq && res.status === 422) roiPreview = null;
          return;
        }
        const data = await res.json();
        if (seq !== roiSeq) return;
        roiPreview = {
          strips_planned: data.strips_planned,
          z_min_um: data.z_min_um,
          z_max_um: data.z_max_um,
          strips: data.strips ?? []
        };
      })
      .catch(() => {
        // ignore transient preview errors
      });
  });

  onMount(() => {
    void loadRuns();
    void loadSavedRoi();
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const tick = async () => {
      if (cancelled) return;
      await loadRuns(true);
      if (cancelled) return;
      const delay = runs.some((r) => r.live) ? 1000 : 2500;
      timer = setTimeout(() => void tick(), delay);
    };
    timer = setTimeout(() => void tick(), 2500);
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  });
</script>

<div class="bg-panel flex h-full min-h-96 flex-col overflow-hidden rounded-md border border-line">
  <div class="flex flex-wrap items-center justify-between gap-2 border-b border-line-faint px-3 py-2">
    <div class="flex flex-wrap items-center gap-2">
      <span class="text-sm font-medium text-fg">Scout Navigator</span>
      <span class="text-xs text-fg-muted">1 cm grid</span>
      <label
        class="flex items-center gap-1 text-xs text-fg-muted"
        title="Temporary scout camera exposure (restored after scout)"
      >
        Exp:
        <input
          type="number"
          min="0.5"
          max="200"
          step="1"
          bind:value={scoutExpMs}
          class="w-12 rounded border border-line bg-canvas px-1 py-0.5 font-mono text-xs text-fg"
        />
        ms
      </label>
      <label
        class="flex items-center gap-1 text-xs text-fg-muted"
        title="Temporary scout laser selection and setpoint (restored after scout)"
      >
        Laser:
        <select
          bind:value={scoutLaserId}
          class="rounded border border-line bg-canvas px-1 py-0.5 font-mono text-xs text-fg"
        >
          <option value="laser_488">488 nm</option>
          <option value="laser_561">561 nm</option>
          <option value="laser_594">594 nm</option>
          <option value="laser_660">660 nm</option>
          <option value="">Profile</option>
        </select>
        <input
          type="number"
          min="1"
          max="500"
          step="10"
          bind:value={scoutPowerMw}
          class="w-14 rounded border border-line bg-canvas px-1 py-0.5 font-mono text-xs text-fg"
        />
        mW
      </label>
      <label
        class="flex items-center gap-1 text-xs text-fg-muted"
        title="Z height(s) in mm to scout (leave blank for current stage Z, or comma-separate for multiple planes)"
      >
        Z:
        <input
          type="text"
          bind:value={zPlanesMmInput}
          placeholder={zPosition != null ? (zPosition / 1000).toFixed(2) : 'cur'}
          class="w-20 rounded border border-line bg-canvas px-1 py-0.5 font-mono text-xs text-fg"
        />
        mm
      </label>
      <label
        class="flex cursor-pointer items-center gap-1 text-xs text-fg-muted"
        title="Scan at your set Z level and search up to ±1 mm vertically for brightness / 3D Z bounds"
      >
        <input type="checkbox" bind:checked={scout3dBracket} class="accent-primary" />
        3D (±1mm)
      </label>
      <label
        class="flex cursor-pointer items-center gap-1 text-xs text-fg-muted"
        title="Override default Scout X/Y bounds"
      >
        <input type="checkbox" bind:checked={useCustomXyWindow} class="accent-primary" />
        use custom XY window
      </label>
      {#if useCustomXyWindow}
        <label class="flex items-center gap-1 text-xs text-fg-muted">
          X:
          <input
            type="number"
            step="1"
            bind:value={xMinMm}
            class="w-14 rounded border border-line bg-canvas px-1 py-0.5 font-mono text-xs text-fg"
          />
          –
          <input
            type="number"
            step="1"
            bind:value={xMaxMm}
            class="w-14 rounded border border-line bg-canvas px-1 py-0.5 font-mono text-xs text-fg"
          />
          mm
        </label>
        <label class="flex items-center gap-1 text-xs text-fg-muted">
          Y:
          <input
            type="number"
            step="1"
            bind:value={yMinMm}
            class="w-14 rounded border border-line bg-canvas px-1 py-0.5 font-mono text-xs text-fg"
          />
          –
          <input
            type="number"
            step="1"
            bind:value={yMaxMm}
            class="w-14 rounded border border-line bg-canvas px-1 py-0.5 font-mono text-xs text-fg"
          />
          mm
        </label>
      {/if}
      {#if scoutRunning}
        <div
          class="flex flex-wrap items-center gap-2 rounded border border-line bg-canvas px-2 py-0.5 font-mono text-xs"
        >
          {#if activeRunId}
            <span class="font-medium text-fg">{activeRunId}</span>
          {/if}
          {#if scoutOnTissue === true}
            <span class="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[11px] font-medium text-emerald-400"
              >On tissue</span
            >
          {:else if scoutOnTissue === false}
            <span class="rounded bg-fg-muted/15 px-1.5 py-0.5 text-[11px] text-fg-muted">Off tissue</span>
          {/if}
          {#if scoutCurrentZUm != null}
            <span class="text-fg-muted">Z {(scoutCurrentZUm / 1000).toFixed(2)} mm</span>
          {/if}
          <span class="text-fg-muted">Elapsed {fmtDuration(scoutElapsedS)}</span>
          {#if scoutEtaS != null}
            <span class="text-fg-muted">ETA ~{fmtDuration(scoutEtaS)}</span>
          {/if}
        </div>
        <Button variant="quiet" size="xs" onclick={() => void cancelScout()} title="Cancel running scout">
          <span class="text-danger">Cancel {scoutProgress}</span>
        </Button>
      {:else}
        <Button
          variant="quiet"
          size="xs"
          onclick={() => void startScout()}
          title="Start gentle seeded edge-following scout from current stage position"
        >
          Start Scout
        </Button>
      {/if}
      <Button variant="quiet" size="xs" onclick={() => void loadRuns()} disabled={loading} title="Refresh scout runs">
        <RefreshCw class="size-3.5" />
      </Button>
    </div>

    <div class="flex flex-wrap items-center gap-3 text-xs">
      <label class="flex items-center gap-1 text-fg-muted">
        Z:
        <select bind:value={zMode} class="rounded border border-line bg-canvas px-1.5 py-0.5 text-xs text-fg">
          <option value="mean">Mean</option>
          <option value="max">Max</option>
          <option value="slice">Slice</option>
        </select>
      </label>

      {#if zMode === 'slice' && maxZCount > 1}
        <label class="flex items-center gap-1 text-fg-muted">
          Plane:
          <input type="range" min="0" max={maxZCount - 1} bind:value={zIdx} class="accent-primary w-16" />
          <span class="font-mono text-fg">{zIdx + 1}/{maxZCount}</span>
        </label>
      {/if}

      <label class="flex items-center gap-1 text-fg-muted">
        Max dim:
        <select bind:value={maxDim} class="rounded border border-line bg-canvas px-1.5 py-0.5 text-xs text-fg">
          <option value={2048}>2048 px</option>
          <option value={1024}>1024 px</option>
          <option value={512}>512 px</option>
          <option value={0}>Full</option>
        </select>
      </label>

      <label class="flex items-center gap-1 text-fg-muted">
        Min:
        <input
          type="range"
          min="0"
          max="1"
          step="0.0005"
          bind:value={vminSlider}
          class="accent-primary w-20"
          title={`Black level (nonlinear: bottom 10% across 50% of slider, 0–${bitMax})`}
        />
        <span class="w-12 text-right font-mono text-xs text-fg">{Math.round(vmin)}</span>
      </label>

      <label class="flex items-center gap-1 text-fg-muted">
        Max:
        <input
          type="range"
          min="0"
          max="1"
          step="0.0005"
          bind:value={vmaxSlider}
          class="accent-primary w-20"
          title={`White level (nonlinear: bottom 10% across 50% of slider, 0–${bitMax})`}
        />
        <span class="w-12 text-right font-mono text-xs text-fg">{Math.round(vmax)}</span>
      </label>

      <Button
        variant="quiet"
        size="xs"
        onclick={() => void autoContrast()}
        title="Auto brightness/contrast from image min/max"
      >
        Auto
      </Button>

      <label class="flex items-center gap-1 text-fg-muted">
        Opacity:
        <input type="range" min="0.1" max="1" step="0.05" bind:value={opacity} class="accent-primary w-14" />
      </label>

      <label
        class="flex cursor-pointer items-center gap-1 text-fg-muted"
        title="Overlay predicted tissue confidence heatmap"
      >
        <input type="checkbox" bind:checked={showHeatmap} class="accent-primary" />
        Heatmap
      </label>

      <label
        class="flex cursor-pointer items-center gap-1 text-fg-muted"
        title="Overlay planned ROI strips on top of the scout image"
      >
        <input type="checkbox" bind:checked={showRoi} class="accent-primary" />
        ROI
      </label>

      <label
        class="flex items-center gap-1 text-fg-muted"
        title="Tissue confidence threshold for heatmap and ROI planning"
      >
        Conf:
        <input
          type="range"
          min="0.01"
          max="0.95"
          step="0.01"
          bind:value={confidence}
          oninput={() => scheduleAutoApply()}
          class="accent-primary w-16"
        />
        <span class="font-mono text-fg">{Math.round(confidence * 100)}%</span>
      </label>

      <label class="flex items-center gap-1 text-fg-muted" title="Extra X safety margin on each side (mm)">
        +X:
        <input
          type="number"
          min="0"
          max="10"
          step="0.25"
          bind:value={marginXMm}
          oninput={() => scheduleAutoApply()}
          class="w-12 rounded border border-line bg-canvas px-1 py-0.5 font-mono text-xs text-fg"
        />
      </label>
      <label class="flex items-center gap-1 text-fg-muted" title="Extra Y safety margin on each end (mm)">
        +Y:
        <input
          type="number"
          min="0"
          max="10"
          step="0.25"
          bind:value={marginYMm}
          oninput={() => scheduleAutoApply()}
          class="w-12 rounded border border-line bg-canvas px-1 py-0.5 font-mono text-xs text-fg"
        />
      </label>
      <label class="flex items-center gap-1 text-fg-muted" title="Extra Z safety margin on each side (mm)">
        +Z:
        <input
          type="number"
          min="0"
          max="5"
          step="0.1"
          bind:value={marginZMm}
          oninput={() => scheduleAutoApply()}
          class="w-12 rounded border border-line bg-canvas px-1 py-0.5 font-mono text-xs text-fg"
        />
        mm
      </label>

      <Button
        variant="quiet"
        size="xs"
        onclick={() => {
          brushMode = brushMode === 'add' ? null : 'add';
        }}
        title="Paint extra tissue into the ROI mask"
      >
        <span class={brushMode === 'add' ? 'font-medium text-emerald-400' : ''}>Brush</span>
      </Button>
      <Button
        variant="quiet"
        size="xs"
        onclick={() => {
          brushMode = brushMode === 'erase' ? null : 'erase';
        }}
        title="Erase unwanted areas from the ROI mask"
      >
        <span class={brushMode === 'erase' ? 'font-medium text-rose-400' : ''}>Erase</span>
      </Button>
      {#if brushMode}
        <label class="flex items-center gap-1 text-fg-muted" title="Brush/erase diameter in mm">
          Size:
          <input type="range" min="1" max="15" step="0.5" bind:value={brushSizeMm} class="accent-primary w-14" />
          <span class="font-mono text-fg">{brushSizeMm.toFixed(1)}mm</span>
        </label>
      {/if}
      {#if maskEdits.length > 0}
        <Button
          variant="quiet"
          size="xs"
          onclick={() => {
            maskEdits = [];
            editVersion += 1;
            scheduleAutoApply();
          }}
          title="Clear all brush and erase edits"
        >
          Clear Edits
        </Button>
      {/if}

      {#if roiPreview}
        <span class="font-mono text-[11px] text-fg-muted">
          {roiPreview.strips_planned} strips · Z {Math.abs(roiPreview.z_max_um - roiPreview.z_min_um) < 5
            ? `${(roiPreview.z_min_um / 1000).toFixed(2)} mm`
            : `${(roiPreview.z_min_um / 1000).toFixed(2)}–${(roiPreview.z_max_um / 1000).toFixed(2)} mm`}
        </span>
      {/if}

      <Button
        variant="quiet"
        size="xs"
        disabled={planningRoi || scoutRunning || (selectedIds.length === 0 && runs.length === 0)}
        onclick={() => void applyConfidenceRoi()}
        title="Re-plan scout-roi in state.json using this confidence threshold"
      >
        <span class={roiDirty ? 'text-amber-300' : ''}
          >{planningRoi ? 'Planning…' : roiDirty ? 'Apply ROI *' : 'Apply ROI'}</span
        >
      </Button>
      {#if planSummary}
        <span class="font-mono text-[11px] text-emerald-400">{planSummary}</span>
      {/if}

      <label class="flex cursor-pointer items-center gap-1.5 text-fg">
        <input type="checkbox" bind:checked={clickToMove} class="accent-primary" />
        Click to move
      </label>
    </div>
  </div>

  <div class="grid min-h-0 flex-1 grid-cols-1 md:grid-cols-[240px_minmax(0,1fr)]">
    <div class="flex flex-col gap-1.5 overflow-y-auto border-b border-line-faint p-2 md:border-r md:border-b-0">
      <div class="flex items-center justify-between gap-1">
        <span class="text-xs font-medium text-fg-muted">Scout Runs ({visibleRuns.length})</span>
        <div class="flex items-center gap-1">
          <Button
            variant="quiet"
            size="xs"
            onclick={() => {
              browseOpen = !browseOpen;
              if (browseOpen && !browseDir) void loadBrowse();
            }}
            title="Open an .ome.zarr overview from server file browser"
          >
            Open…
          </Button>
          {#if visibleRuns.length > 0}
            <Button variant="quiet" size="xs" onclick={clearAllRuns} title="Clear all items from this list">
              Clear
            </Button>
          {/if}
          {#if hiddenIds.length > 0}
            <Button
              variant="quiet"
              size="xs"
              onclick={restoreHiddenRuns}
              title={`Restore ${hiddenIds.length} cleared item(s)`}
            >
              +{hiddenIds.length}
            </Button>
          {/if}
        </div>
      </div>
      {#if browseOpen}
        <div
          class="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
          role="dialog"
          aria-modal="true"
          aria-label="Open overview OME-Zarr"
          tabindex="-1"
          onclick={(e) => {
            if (e.target === e.currentTarget) browseOpen = false;
          }}
          onkeydown={(e) => {
            if (e.key === 'Escape') browseOpen = false;
          }}
        >
          <div
            class="bg-panel flex max-h-[80vh] w-full max-w-3xl flex-col gap-3 frame-dialog rounded-lg border border-line p-4"
          >
            <div class="flex items-center justify-between gap-2">
              <h3 class="text-sm font-medium text-fg">Open OME-Zarr</h3>
              <Button variant="quiet" size="xs" onclick={() => (browseOpen = false)}>Close</Button>
            </div>
            <div class="flex items-center gap-2">
              {#if browseParent}
                <Button variant="outline" size="xs" onclick={() => void loadBrowse(browseParent!)}>Up</Button>
              {/if}
              <input
                type="text"
                bind:value={customZarrPath}
                placeholder="/data/.../*.ome.zarr"
                onkeydown={(e) => {
                  if (e.key === 'Enter') {
                    if (customZarrPath.endsWith('.ome.zarr')) void openZarrPath(customZarrPath);
                    else void loadBrowse(customZarrPath);
                  }
                }}
                class="min-w-0 flex-1 rounded border border-line bg-canvas px-2 py-1 font-mono text-xs text-fg"
              />
              <Button
                variant="outline"
                size="xs"
                onclick={() => {
                  if (customZarrPath.endsWith('.ome.zarr')) void openZarrPath(customZarrPath);
                  else void loadBrowse(customZarrPath);
                }}
              >
                Go
              </Button>
            </div>
            <div class="font-mono text-[11px] break-all text-fg-muted">{browseDir}</div>
            {#if browseError}
              <div class="text-xs text-danger">{browseError}</div>
            {/if}
            <div
              class="min-h-48 flex-1 overflow-y-auto rounded border border-line-faint bg-canvas p-1 font-mono text-xs"
            >
              {#if browseParent}
                <button
                  type="button"
                  class="block w-full rounded px-2 py-1 text-left text-fg-muted hover:bg-element-hover"
                  onclick={() => void loadBrowse(browseParent!)}
                >
                  ..
                </button>
              {/if}
              {#each browseZarrs as zp (zp)}
                <button
                  type="button"
                  class="block w-full rounded px-2 py-1 text-left break-all text-emerald-400 hover:bg-element-hover"
                  title={zp}
                  onclick={() => void openZarrPath(zp)}
                >
                  {zp.split('/').pop()}
                </button>
              {/each}
              {#each browseFolders as fp (fp)}
                <button
                  type="button"
                  class="block w-full rounded px-2 py-1 text-left break-all text-fg hover:bg-element-hover"
                  title={fp}
                  onclick={() => void loadBrowse(fp)}
                >
                  {fp.split('/').pop()}/
                </button>
              {/each}
              {#if !browseParent && browseZarrs.length === 0 && browseFolders.length === 0}
                <div class="px-2 py-4 text-center text-fg-muted">Empty directory</div>
              {/if}
            </div>
          </div>
        </div>
      {/if}
      {#if error}
        <div class="text-xs text-danger">Failed to load: {error}</div>
      {:else if scoutWarnings.length > 0}
        <div
          class="flex flex-col gap-0.5 rounded border border-amber-500/30 bg-amber-500/10 px-2 py-1 text-[11px] text-amber-300"
        >
          {#each scoutWarnings as w}
            <span>{w}</span>
          {/each}
        </div>
      {/if}
      {#if !error && visibleRuns.length === 0}
        <div class="text-xs text-fg-muted">
          No overview images shown. Use <strong>Open…</strong> or run Scout/Overview.
        </div>
      {:else}
        {#each visibleRuns as run, idx (run.id)}
          {@const checked = selectedIds.includes(run.id)}
          {@const swatch = OVERLAY_COLORS[idx % OVERLAY_COLORS.length]}
          <div class="flex items-start gap-1 rounded px-1.5 py-1 text-xs hover:bg-element-hover" title={run.path}>
            <label class="flex min-w-0 flex-1 cursor-pointer items-start gap-2">
              <input type="checkbox" {checked} onchange={() => toggleRun(run.id)} class="accent-primary mt-0.5" />
              <span class="mt-1 size-2 shrink-0 rounded-full" style:background={swatch}></span>
              <span class="min-w-0 flex-1">
                <span class="flex items-center gap-1.5 font-medium text-fg">
                  <span class="truncate">{run.name}</span>
                  {#if run.live}
                    <span
                      class="shrink-0 rounded bg-emerald-500/20 px-1 py-px text-[9px] font-semibold text-emerald-400"
                    >
                      LIVE
                    </span>
                  {/if}
                </span>
                <span class="block font-mono text-[11px] text-fg-muted">
                  {run.shape[1]}Z × {run.shape[2]}Y × {run.shape[3]}X · Z {fmtZSummary(run.z_positions)}
                </span>
              </span>
            </label>
            <button
              type="button"
              class="shrink-0 rounded px-1 text-fg-muted hover:bg-element-selected hover:text-fg"
              title="Remove from list"
              onclick={() => hideRun(run.id)}
            >
              ×
            </button>
          </div>
        {/each}
      {/if}
    </div>

    <div class="relative min-h-80 min-w-0">
      <StageCanvas
        {bounds}
        {orientation}
        bind:viewport
        onstageclick={(point) => {
          if (brushMode) return;
          if (clickToMove) onMove(clampPoint(point));
        }}
      >
        <CentimeterGrid />
        <Group {opacity}>
          {#each runs as run, idx (run.id)}
            {#if selectedIds.includes(run.id)}
              {@const loaded = images[run.id]}
              <Image
                id={`scout-${run.id}`}
                label={run.name}
                bounds={toStageBounds(run.bounds)}
                image={loaded?.img}
                revision={loaded?.rev ?? 0}
                color={OVERLAY_COLORS[idx % OVERLAY_COLORS.length]}
              />
              {#if showHeatmap && heatmapImages[run.id]}
                {@const hm = heatmapImages[run.id]}
                <Image
                  id={`scout-heatmap-${run.id}`}
                  label={`${run.name} heatmap`}
                  bounds={toStageBounds(run.bounds)}
                  image={hm.img}
                  revision={hm.rev}
                  color="#f59e0b"
                />
              {/if}
            {/if}
          {/each}
        </Group>
        <RoiOverlay
          strips={roiPreview?.strips ?? []}
          {bounds}
          yFovUm={fov?.height ?? 624}
          visible={showRoi && !scoutRunning}
          {brushMode}
          brushRadiusUm={brushSizeMm * 500}
          bind:edits={maskEdits}
          onStrokeEnd={() => {
            editVersion += 1;
            scheduleAutoApply();
          }}
        />
        <Position {position} {fov} {target} constrain={clampPoint} />

        {#snippet overlay(_view, _width, _height, cursor)}
          <div
            class="pointer-events-none absolute bottom-3 left-3 z-10 flex flex-wrap gap-3 frame-overlay rounded px-2 py-1 font-mono text-xs text-fg"
          >
            {#if cursor}
              <span>
                Cursor: {(cursor.x / 10_000).toFixed(2)}, {(cursor.y / 10_000).toFixed(2)} cm
                <span class="text-fg-muted">({(cursor.x / 1000).toFixed(2)}, {(cursor.y / 1000).toFixed(2)} mm)</span>
              </span>
            {/if}
            {#if position}
              <span class="text-fg-muted">
                Stage: {(position.x / 10_000).toFixed(2)}, {(position.y / 10_000).toFixed(2)} cm{#if zPosition != null}
                  · Z {(zPosition / 1000).toFixed(2)} mm{/if}
              </span>
            {/if}
          </div>
        {/snippet}
      </StageCanvas>
    </div>
  </div>
</div>
