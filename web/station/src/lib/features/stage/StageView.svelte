<script lang="ts">
  import type Konva from 'konva';
  import { onMount, untrack } from 'svelte';
  import { Group } from 'svelte-konva';

  import { getPreviewContext, getRegionSelection, getVoxelStation } from '$lib/context.svelte';
  import { createAreaTask, createPositionTask, NumericModel, type PlannedVolume, planningFov } from '$lib/core/model';
  import { planOverlap, prefs } from '$lib/core/prefs';
  import { formatSpatialDistance, formatSpatialValue } from '$lib/core/spatial-units';
  import { ContextMenu } from '@voxel/kit';
  import { reportFailure } from '@voxel/kit/failures';
  import { displayName } from '@voxel/kit/format';
  import { Brush, Crosshair, Focus, Fullscreen, Plus, RefreshCw, Square } from '@voxel/kit/icons';
  import { watchTheme } from '@voxel/kit/style';

  import CentimeterGrid from './CentimeterGrid.svelte';
  import Fov from './Fov.svelte';
  import type { Bounds, Point, Viewport } from './geometry';
  import Image from './Image.svelte';
  import { Tasks } from './plan';
  import Position from './Position.svelte';
  import Routing from './Routing.svelte';
  import RoutingRegions from './RoutingRegions.svelte';
  import StageCanvas from './StageCanvas.svelte';

  let { viewport = $bindable(null) }: { viewport?: Viewport | null } = $props();

  const app = getVoxelStation();
  const regionSelection = getRegionSelection();
  const routingRegionsVisible = prefs.stage.routingRegionsVisible;
  let tasksLayer = $state<Tasks>();
  let taskChooser = $state.raw<{ screen: Point; tasks: { id: string; order: number }[] } | null>(null);
  let editingTaskId = $state<string | null>(null);
  let editingSessionId: string | null = null;
  const previews = getPreviewContext();
  const routingVisibility = prefs.stage.routingVisible;
  const taskColors = prefs.stage.taskColors;
  const preview = $derived(previews.current);
  const instrument = $derived(app.instrument);
  const stage = $derived(instrument?.stage);
  const stageBounds = $derived(stage?.bounds(true));
  const travelBounds = $derived(stage?.bounds(false));
  const NICE_STEPS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000];
  const position = $derived.by(() => {
    const x = stage?.x.position?.value;
    const y = stage?.y.position?.value;
    return x == null || y == null ? null : { x, y };
  });
  const areaProfile = $derived(
    instrument?.activeProfileId ?? Object.keys(instrument?.imaging.profiles ?? {})[0] ?? null
  );
  const areaFov = $derived(areaProfile && instrument ? planningFov(instrument.profileFovs, [areaProfile]) : null);
  const areaZRange = $derived.by(() => {
    if (!instrument) return null;
    const key = `${instrument.stationId}/${instrument.id}`;
    const saved = prefs.plan.defaults.get()[key]?.zRange;
    if (saved) return saved;
    const z = instrument.stage.z.position?.value;
    return z != null && Number.isFinite(z) ? { start: z, end: z } : null;
  });
  const editingTask = $derived.by(() => {
    if (!editingTaskId) return null;
    return instrument?.plan.find(({ id }) => id === editingTaskId) ?? null;
  });
  function taskTargets(volumes: ReturnType<Tasks['destinations']>): { id: string; order: number }[] {
    const result: { id: string; order: number }[] = [];
    for (const volume of volumes) {
      if (result.some(({ id }) => id === volume.task)) continue;
      const order = volume.taskOrder ?? (instrument?.plan.findIndex(({ id }) => id === volume.task) ?? -1) + 1;
      if (order > 0) result.push({ id: volume.task, order });
    }
    return result;
  }
  const commandedTarget = $derived.by(() => {
    const target = stage?.target;
    if (!target || !position) return null;
    const x = target.x ?? position.x;
    const y = target.y ?? position.y;
    // Match Stage's arrival tolerance, considering only the displayed axes.
    return Math.abs(x - position.x) > 0.5 || Math.abs(y - position.y) > 0.5 ? { x, y } : null;
  });
  const fov = $derived(stage?.fov ? { width: stage.fov[0], height: stage.fov[1] } : null);

  let seriesColors = $state<string[]>([]);
  watchTheme(() => {
    const styles = getComputedStyle(document.documentElement);
    seriesColors = [1, 2, 3, 4].map((n) => styles.getPropertyValue(`--series-${n}`).trim());
  });

  type RoutingSide = 'lower' | 'upper';

  /** Map selected routing sides to two colors for one axis or four for both. */
  export function routingColor(x?: RoutingSide, y?: RoutingSide): string | undefined {
    if (x === undefined && y === undefined) return;
    const index = (x === 'upper' ? 1 : 0) + (y === 'upper' ? (x === undefined ? 1 : 2) : 0);
    return seriesColors[index];
  }
  const routingSplits = $derived(
    Array.from(instrument?.routingDimensions.values() ?? []).flatMap((dimension) =>
      dimension.axis && dimension.model instanceof NumericModel && Number.isFinite(dimension.model.value)
        ? [
            {
              model: dimension.model,
              threshold: dimension.model.value,
              axis: dimension.axis,
              id: dimension.id,
              label: displayName(dimension.id),
              lower: dimension.routeLabel('lower'),
              upper: dimension.routeLabel('upper')
            }
          ]
        : []
    )
  );
  const colorGroups = $derived(
    (['x', 'y'] as const)
      .map((axis) => ({
        axis,
        dimensions: Array.from(instrument?.routingDimensions.values() ?? []).filter(
          (dimension) => dimension.axis === axis
        )
      }))
      .filter(({ dimensions }) => dimensions.length > 0)
  );
  const colorSplits = $derived.by(() => {
    const selected = instrument ? taskColors.get()[`${instrument.stationId}/${instrument.id}`] : undefined;
    return {
      x: routingSplits.find((split) => split.axis === 'x' && split.id === selected?.x),
      y: routingSplits.find((split) => split.axis === 'y' && split.id === selected?.y)
    };
  });
  const routingRegions = $derived.by(() => {
    if (!stageBounds) return [];
    const { x, y } = colorSplits;
    if (!x && !y) return [];
    const edges = (min: number, max: number, threshold?: number) =>
      threshold === undefined ? [min, max] : [min, Math.max(min, Math.min(max, threshold)), max];
    const xs = edges(stageBounds.minX, stageBounds.maxX, x?.threshold);
    const ys = edges(stageBounds.minY, stageBounds.maxY, y?.threshold);
    const regions = [];
    for (let j = 0; j < ys.length - 1; j++) {
      for (let i = 0; i < xs.length - 1; i++) {
        if (xs[i + 1] <= xs[i] || ys[j + 1] <= ys[j]) continue;
        const color = routingColor(
          x ? (i === 0 ? 'lower' : 'upper') : undefined,
          y ? (j === 0 ? 'lower' : 'upper') : undefined
        );
        if (!color) continue;
        regions.push({
          bounds: { minX: xs[i], maxX: xs[i + 1], minY: ys[j], maxY: ys[j + 1] },
          color
        });
      }
    }
    return regions;
  });

  function taskColor(volume: PlannedVolume): string | undefined {
    const x = colorSplits.x && volume.routes[colorSplits.x.id];
    const y = colorSplits.y && volume.routes[colorSplits.y.id];
    if (colorSplits.x && x !== 'lower' && x !== 'upper') return;
    if (colorSplits.y && y !== 'lower' && y !== 'upper') return;
    return routingColor(x === 'lower' || x === 'upper' ? x : undefined, y === 'lower' || y === 'upper' ? y : undefined);
  }

  function clampPosition(point: Point): Point {
    if (!travelBounds) return point;
    return {
      x: Math.max(travelBounds.minX, Math.min(travelBounds.maxX, point.x)),
      y: Math.max(travelBounds.minY, Math.min(travelBounds.maxY, point.y))
    };
  }

  function withinTravelBounds(point: Point): boolean {
    return (
      !travelBounds ||
      (point.x >= travelBounds.minX &&
        point.x <= travelBounds.maxX &&
        point.y >= travelBounds.minY &&
        point.y <= travelBounds.maxY)
    );
  }

  function goToPosition(point: Point) {
    if (!stage || !travelBounds) return;
    reportFailure(stage.moveTo(clampPosition(point)));
  }

  function handleStageClick(point: Point, hits: readonly Konva.Shape[], screen: Point): void {
    if (hits.some((hit) => hit.hasName('task-geometry'))) return;
    const tasks = taskTargets(tasksLayer?.destinations(hits) ?? []);
    if (tasks.length === 1) {
      taskChooser = null;
      editingTaskId = tasks[0].id;
    } else if (tasks.length > 1) {
      taskChooser = { screen, tasks };
    } else {
      taskChooser = null;
      editingTaskId = null;
      regionSelection.clear();
      if (scoutClickToMove) goToPosition(point);
    }
  }

  function chooseTask(taskId: string): void {
    taskChooser = null;
    editingTaskId = taskId;
  }

  function stopEditing(): void {
    taskChooser = null;
    editingTaskId = null;
  }

  async function createTaskInRegion(bounds: Bounds) {
    const inst = instrument;
    const profile = areaProfile;
    const fov = areaFov;
    const z = areaZRange;
    if (!inst || !profile || !fov || !z || inst.busy || inst.edits.pending) return;

    const preferenceKey = `${inst.stationId}/${inst.id}`;
    const overlap = planOverlap(prefs.plan.defaults.get()[preferenceKey]?.overlap);
    const task = createAreaTask(bounds, overlap, profile, z);
    await inst.addTask(task);
    prefs.plan.defaults.set({
      ...prefs.plan.defaults.get(),
      [preferenceKey]: { region: { ...bounds }, zRange: z, overlap }
    });
    regionSelection.clear();
    if (instrument !== inst) return;
    editingTaskId = task.id;
  }

  async function createTaskAtPosition(point: Point) {
    const inst = instrument;
    const profile = areaProfile;
    const z = areaZRange;
    if (!inst || !profile || !z || inst.busy || inst.edits.pending) return;

    const task = createPositionTask([point], profile, z);
    await inst.addTask(task);
    const preferenceKey = `${inst.stationId}/${inst.id}`;
    const defaults = prefs.plan.defaults.get();
    if (!defaults[preferenceKey]) {
      prefs.plan.defaults.set({
        ...defaults,
        [preferenceKey]: { zRange: z, overlap: { x: 0.1, y: 0.1 } }
      });
    }
    if (instrument === inst) editingTaskId = task.id;
  }

  $effect(() => {
    const sessionId = instrument?.sessionId ?? null;
    if (sessionId === editingSessionId) return;
    editingSessionId = sessionId;
    editingTaskId = null;
    taskChooser = null;
  });

  $effect(() => {
    const taskId = editingTaskId;
    const taskExists = !taskId || !!instrument?.plan.some(({ id }) => id === taskId);
    if (!taskExists) untrack(stopEditing);
  });

  function scaleBar(scale: number, width: number) {
    const targetUm = (width * 0.2) / scale;
    const barUm = NICE_STEPS.findLast((step) => step <= targetUm) ?? NICE_STEPS[0];
    return { barPx: barUm * scale, label: barUm >= 1000 ? `${barUm / 1000} mm` : `${barUm} µm` };
  }

  interface ScoutRunInfo {
    id: string;
    name: string;
    path: string;
    shape: [number, number, number, number];
    bounds: { x: number; y: number; width: number; height: number };
    z_positions: number[];
    dtype?: string;
    live?: boolean;
  }

  const SCOUT_COLORS = ['#38bdf8', '#f472b6', '#34d399', '#fbbf24', '#a78bfa'];
  const CONTRAST_EXP = Math.log(0.1) / Math.log(0.5); // s=0.5 maps to 0.1 (bottom 10% across bottom 50% of slider)
  const sliderToNorm = (s: number) => Math.pow(Math.max(0, Math.min(1, s)), CONTRAST_EXP);
  const normToSlider = (u: number) => Math.pow(Math.max(0, Math.min(1, u)), 1 / CONTRAST_EXP);

  let scoutRuns = $state<ScoutRunInfo[]>([]);
  let scoutSelectedIds = $state<string[]>([]);
  let scoutZMode = $state<'mean' | 'max' | 'slice'>('mean');
  let scoutZIdx = $state(0);
  let scoutMaxDim = $state(2048);
  let scoutVminSlider = $state(0.0);
  let scoutVmaxSlider = $state(1.0);
  const scoutActiveRun = $derived(scoutRuns.find((r) => r.id === (scoutSelectedIds[0] ?? scoutRuns[0]?.id)) ?? null);
  const scoutBitMax = $derived(scoutActiveRun?.dtype?.includes('16') ? 65535 : 255);
  const scoutVmin = $derived(sliderToNorm(scoutVminSlider) * scoutBitMax);
  const scoutVmax = $derived(sliderToNorm(scoutVmaxSlider) * scoutBitMax);
  let scoutOpacity = $state(0.85);
  let scoutClickToMove = $state(false);
  let scoutOpen = $state(true);
  let scoutRunning = $state(false);
  let scoutProgress = $state('');
  let scoutExpMs = $state(10);
  let scoutPowerMw = $state(150);
  let scoutLiveTick = $state(0);
  let scoutImages = $state<Record<string, { img: HTMLImageElement; rev: number }>>({});

  async function startInServerScout() {
    if (!instrument) return;
    const base = `/api/stations/${encodeURIComponent(instrument.stationId)}/sessions/${encodeURIComponent(instrument.sessionId)}/instrument`;
    try {
      const res = await fetch(`${base}/scout`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          exposure_ms: scoutExpMs > 0 ? scoutExpMs : null,
          laser_power_mw: scoutPowerMw > 0 ? scoutPowerMw : null
        })
      });
      if (!res.ok) return;
      const initSt: { latest_overview_id: string | null } = await res.json();
      scoutRunning = true;
      scoutProgress = 'starting…';
      await loadScoutRuns(instrument.stationId);
      if (initSt.latest_overview_id && !scoutSelectedIds.includes(initSt.latest_overview_id)) {
        scoutSelectedIds = [initSt.latest_overview_id, ...scoutSelectedIds];
      }
      const poll = async () => {
        if (!instrument) return;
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
          latest_overview_id: string | null;
        } = await stRes.json();
        scoutRunning = st.running;
        const yTxt = st.current_y_um != null ? ` · y=${(st.current_y_um / 1000).toFixed(1)}mm` : '';
        scoutProgress = st.running ? `${st.rows_done}/${st.rows_total || '?'}${yTxt}` : '';
        if (st.latest_overview_id && !scoutSelectedIds.includes(st.latest_overview_id)) {
          await loadScoutRuns(instrument.stationId);
          scoutSelectedIds = [st.latest_overview_id, ...scoutSelectedIds];
        }
        scoutLiveTick += 1;
        if (st.running) {
          setTimeout(() => void poll(), 1500);
        } else {
          await loadScoutRuns(instrument.stationId);
        }
      };
      setTimeout(() => void poll(), 1500);
    } catch {
      scoutRunning = false;
    }
  }

  async function cancelInServerScout() {
    if (!instrument) return;
    const base = `/api/stations/${encodeURIComponent(instrument.stationId)}/sessions/${encodeURIComponent(instrument.sessionId)}/instrument`;
    await fetch(`${base}/scout/cancel`, { method: 'POST' });
    scoutProgress = 'cancelling…';
  }

  async function loadScoutRuns(stationId: string) {
    try {
      const res = await fetch(`/api/stations/${encodeURIComponent(stationId)}/scouts`);
      if (!res.ok) return;
      const list: ScoutRunInfo[] = await res.json();
      scoutRuns = list;
      if (scoutSelectedIds.length === 0 && list.length > 0) {
        scoutSelectedIds = [list[0].id];
      } else {
        scoutSelectedIds = scoutSelectedIds.filter((id) => list.some((r) => r.id === id));
      }
    } catch {
      // ignore transient network errors during startup
    }
  }

  async function autoScoutContrast(stationId: string) {
    const rid = scoutSelectedIds[0] ?? scoutRuns[0]?.id;
    if (!rid) return;
    try {
      const params = new URLSearchParams({ z_mode: scoutZMode, z_idx: String(scoutZIdx) });
      const res = await fetch(
        `/api/stations/${encodeURIComponent(stationId)}/scouts/${encodeURIComponent(rid)}/stats?${params}`
      );
      if (!res.ok) return;
      const stats: { min: number; max: number; p1: number; p99: number } = await res.json();
      const maxScale = scoutBitMax;
      const uMin = Math.max(0, Math.min(1, stats.min / maxScale));
      const uMax = Math.max(uMin + 1 / maxScale, Math.min(1, stats.p99 / maxScale));
      scoutVminSlider = normToSlider(uMin);
      scoutVmaxSlider = normToSlider(uMax);
    } catch {
      // ignore transient errors
    }
  }

  function toggleScoutRun(id: string) {
    scoutSelectedIds = scoutSelectedIds.includes(id)
      ? scoutSelectedIds.filter((item) => item !== id)
      : [...scoutSelectedIds, id];
  }

  $effect(() => {
    const sid = instrument?.stationId;
    if (sid) void loadScoutRuns(sid);
  });

  $effect(() => {
    const sid = instrument?.stationId;
    if (!sid) return;
    const ids = [...scoutSelectedIds];
    const mode = scoutZMode;
    const zi = scoutZIdx;
    const md = scoutMaxDim;
    const lo = scoutVmin;
    const hi = scoutVmax;
    const _tick = scoutLiveTick;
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
        const el = new globalThis.Image();
        el.crossOrigin = 'anonymous';
        el.onload = () => {
          const prev = scoutImages[id]?.rev ?? 0;
          scoutImages = { ...scoutImages, [id]: { img: el, rev: prev + 1 } };
        };
        el.src = `/api/stations/${encodeURIComponent(sid)}/scouts/${encodeURIComponent(id)}/image?${params}`;
      }
    }, 60);
    return () => clearTimeout(timer);
  });
</script>

{#snippet movementAction(label: string, target: Point, preview: (point: Point | null) => void)}
  <ContextMenu.Item
    onpointerenter={() => preview(target)}
    onpointerleave={() => preview(null)}
    onfocus={() => preview(target)}
    onblur={() => preview(null)}
    onSelect={() => goToPosition(target)}
  >
    {label}
  </ContextMenu.Item>
{/snippet}

{#if instrument && stageBounds && stage}
  <StageCanvas
    bounds={stageBounds}
    orientation={stage.orientation}
    bind:viewport
    bind:marquee={() => regionSelection.bounds, (bounds) => regionSelection.setBounds(bounds)}
    onstageclick={(point, hits, screen) => handleStageClick(point, hits, screen)}
    onescape={stopEditing}
    onmenuopen={() => (taskChooser = null)}
  >
    {#snippet overlay(view, width, height, cursor)}
      <div
        class="absolute top-3 left-3 z-20 flex max-w-72 flex-col gap-1.5 frame-overlay rounded border border-line p-2 text-xs"
      >
        <div class="flex items-center justify-between gap-2">
          <button type="button" class="font-medium text-fg hover:underline" onclick={() => (scoutOpen = !scoutOpen)}>
            Scout Overlays ({scoutRuns.length})
          </button>
          <div class="flex items-center gap-1">
            {#if scoutRunning}
              <button
                type="button"
                class="rounded border border-danger/50 bg-danger/10 px-1.5 py-0.5 text-[10px] font-medium text-danger hover:bg-danger/20"
                onclick={() => void cancelInServerScout()}
              >
                Cancel {scoutProgress}
              </button>
            {:else}
              <button
                type="button"
                class="rounded border border-line bg-canvas px-1.5 py-0.5 text-[10px] font-medium text-fg hover:bg-element-hover"
                onclick={() => void startInServerScout()}
                title="Run gentle seeded edge-following scout from current stage position"
              >
                Scout
              </button>
            {/if}
            <button
              type="button"
              class="rounded p-0.5 text-fg-muted hover:bg-element-hover hover:text-fg"
              title="Refresh scout runs"
              onclick={() => instrument && void loadScoutRuns(instrument.stationId)}
            >
              <RefreshCw class="size-3.5" />
            </button>
          </div>
        </div>
        {#if scoutOpen}
          {#if scoutRuns.length === 0}
            <div class="text-fg-muted">No scout overviews found.</div>
          {:else}
            <div class="flex max-h-28 flex-col gap-1 overflow-y-auto">
              {#each scoutRuns as run, idx (run.id)}
                <label class="flex cursor-pointer items-center gap-1.5 rounded px-1 py-0.5 hover:bg-element-hover">
                  <input
                    type="checkbox"
                    checked={scoutSelectedIds.includes(run.id)}
                    onchange={() => toggleScoutRun(run.id)}
                    class="accent-primary"
                  />
                  <span class="size-2 shrink-0 rounded-full" style:background={SCOUT_COLORS[idx % SCOUT_COLORS.length]}
                  ></span>
                  <span class="truncate text-fg" title={run.path}>{run.name}</span>
                </label>
              {/each}
            </div>
            <div class="grid grid-cols-2 gap-1.5 border-t border-line-faint pt-1.5 text-[11px] text-fg-muted">
              <label
                class="flex items-center justify-between gap-1"
                title="Temporary scout camera exposure (restored after)"
              >
                Exp:
                <input
                  type="number"
                  min="0.5"
                  max="200"
                  step="1"
                  bind:value={scoutExpMs}
                  class="w-12 rounded border border-line bg-canvas px-1 py-0.5 font-mono text-fg"
                />
              </label>
              <label
                class="flex items-center justify-between gap-1"
                title="Temporary scout laser setpoint mW (restored after)"
              >
                mW:
                <input
                  type="number"
                  min="1"
                  max="500"
                  step="10"
                  bind:value={scoutPowerMw}
                  class="w-12 rounded border border-line bg-canvas px-1 py-0.5 font-mono text-fg"
                />
              </label>
              <label class="flex items-center justify-between gap-1">
                Z:
                <select bind:value={scoutZMode} class="rounded border border-line bg-canvas px-1 py-0.5 text-fg">
                  <option value="mean">Mean</option>
                  <option value="max">Max</option>
                  <option value="slice">Slice</option>
                </select>
              </label>
              <label class="flex items-center justify-between gap-1">
                Dim:
                <select bind:value={scoutMaxDim} class="rounded border border-line bg-canvas px-1 py-0.5 text-fg">
                  <option value={2048}>2048</option>
                  <option value={1024}>1024</option>
                  <option value={512}>512</option>
                  <option value={0}>Full</option>
                </select>
              </label>
              <div class="col-span-2 flex flex-col gap-1">
                <div class="flex items-center justify-between">
                  <span>Contrast ({Math.round(scoutVmin)}–{Math.round(scoutVmax)})</span>
                  <button
                    type="button"
                    class="rounded border border-line bg-canvas px-1.5 py-0.5 text-[10px] font-medium text-fg hover:bg-element-hover"
                    onclick={() => instrument && void autoScoutContrast(instrument.stationId)}
                    title="Auto brightness/contrast from image min/max percentiles"
                  >
                    Auto
                  </button>
                </div>
                <label class="flex items-center gap-1">
                  <span class="w-7">Min</span>
                  <input
                    type="range"
                    min="0"
                    max="1"
                    step="0.0005"
                    bind:value={scoutVminSlider}
                    title={`Black level (nonlinear: bottom 10% across 50% of slider, 0–${scoutBitMax})`}
                    class="accent-primary min-w-0 flex-1"
                  />
                  <span class="w-12 text-right font-mono text-[11px] text-fg">{Math.round(scoutVmin)}</span>
                </label>
                <label class="flex items-center gap-1">
                  <span class="w-7">Max</span>
                  <input
                    type="range"
                    min="0"
                    max="1"
                    step="0.0005"
                    bind:value={scoutVmaxSlider}
                    title={`White level (nonlinear: bottom 10% across 50% of slider, 0–${scoutBitMax})`}
                    class="accent-primary min-w-0 flex-1"
                  />
                  <span class="w-12 text-right font-mono text-[11px] text-fg">{Math.round(scoutVmax)}</span>
                </label>
              </div>
              <label class="col-span-2 flex items-center gap-1">
                Opacity:
                <input
                  type="range"
                  min="0.1"
                  max="1"
                  step="0.05"
                  bind:value={scoutOpacity}
                  class="accent-primary flex-1"
                />
              </label>
              <label class="col-span-2 flex cursor-pointer items-center gap-1.5 text-fg">
                <input type="checkbox" bind:checked={scoutClickToMove} class="accent-primary" />
                Click to move
              </label>
            </div>
          {/if}
        {/if}
      </div>
      {#if taskChooser}
        {@const chooserHeight = 29 + taskChooser.tasks.length * 30}
        <div
          class="absolute z-20 w-32 overflow-hidden frame-floating py-1"
          style:left={`${Math.max(8, Math.min(taskChooser.screen.x + 8, width - 136))}px`}
          style:top={`${Math.max(8, Math.min(taskChooser.screen.y + 8, height - chooserHeight - 8))}px`}
          role="menu"
          aria-label="Edit task"
        >
          <div class="px-2 py-1 text-sm text-fg-muted">Edit task</div>
          {#each taskChooser.tasks as task (task.id)}
            <button
              type="button"
              class="flex h-7 w-full items-center px-2 text-left text-base text-fg hover:bg-element-hover"
              role="menuitem"
              onclick={() => chooseTask(task.id)}
            >
              Task {task.order}
            </button>
          {/each}
        </div>
      {/if}
      {#if cursor}
        {@const inBounds =
          !travelBounds ||
          (cursor.x >= travelBounds.minX &&
            cursor.x <= travelBounds.maxX &&
            cursor.y >= travelBounds.minY &&
            cursor.y <= travelBounds.maxY)}
        <div
          class="pointer-events-none absolute bottom-4 left-4 z-10 flex gap-2 font-mono tabular-nums halo {inBounds
            ? 'text-fg-muted'
            : 'text-fg-faint'}"
        >
          <span>{stage.label('x')} {formatSpatialValue(cursor.x, prefs.spatialUnit.get())}</span>
          <span>{stage.label('y')} {formatSpatialDistance(cursor.y, prefs.spatialUnit.get())}</span>
          {#if !inBounds}<span>· out of range</span>{/if}
        </div>
      {/if}
      {@const bar = scaleBar(view.scale, width)}
      <div class="pointer-events-none absolute right-4 bottom-4 z-10 flex flex-col items-end gap-0.5 halo">
        <span class="font-mono text-fg-muted">{bar.label}</span>
        <div class="h-1 rounded-full bg-fg-muted" style:width="{bar.barPx}px"></div>
      </div>
    {/snippet}
    {#snippet menu(selection, taskTargets, goToTargets, fitTargets, center, fitBounds, previewDestination)}
      <ContextMenu.Sub>
        <ContextMenu.SubTrigger><Plus width="14" height="14" />Add task</ContextMenu.SubTrigger>
        <ContextMenu.SubContent class="min-w-44">
          <ContextMenu.Item
            disabled={instrument.busy ||
              instrument.edits.pending ||
              stage.anyMoving ||
              !position ||
              !areaProfile ||
              !areaZRange}
            onSelect={() => position && reportFailure(createTaskAtPosition(position))}
          >
            Current stage position
          </ContextMenu.Item>
          <ContextMenu.Item
            disabled={instrument.busy ||
              instrument.edits.pending ||
              !areaProfile ||
              !areaZRange ||
              !withinTravelBounds(selection.point)}
            onSelect={() => reportFailure(createTaskAtPosition(selection.point))}
          >
            Clicked position
          </ContextMenu.Item>
          {#each taskTargets as target (target.id)}
            <ContextMenu.Item
              disabled={instrument.busy ||
                instrument.edits.pending ||
                !areaProfile ||
                !areaZRange ||
                !withinTravelBounds(target.point)}
              onSelect={() => reportFailure(createTaskAtPosition(target.point))}
            >
              {target.label}
            </ContextMenu.Item>
          {/each}
          {#if selection.region}
            {@const selectedRegion = selection.region}
            <ContextMenu.Item
              disabled={instrument.busy || instrument.edits.pending || !areaProfile || !areaFov || !areaZRange}
              onSelect={() => reportFailure(createTaskInRegion(selectedRegion))}
            >
              Selected region
            </ContextMenu.Item>
          {/if}
        </ContextMenu.SubContent>
      </ContextMenu.Sub>
      {#if stage.anyMoving}
        <ContextMenu.Item variant="destructive" onSelect={() => reportFailure(stage.halt())}>
          <Square width="14" height="14" />
          Halt
        </ContextMenu.Item>
      {:else}
        <ContextMenu.Sub>
          <ContextMenu.SubTrigger><Crosshair width="14" height="14" />Go to</ContextMenu.SubTrigger>
          <ContextMenu.SubContent class="min-w-44">
            {@render movementAction('Clicked position', clampPosition(selection.point), previewDestination)}
            {#each goToTargets as target (target.id)}
              {@render movementAction(target.label, clampPosition(target.point), previewDestination)}
            {/each}
          </ContextMenu.SubContent>
        </ContextMenu.Sub>
      {/if}
      <ContextMenu.Sub>
        <ContextMenu.SubTrigger><Fullscreen width="14" height="14" />Fit</ContextMenu.SubTrigger>
        <ContextMenu.SubContent class="min-w-44">
          <ContextMenu.Item onSelect={() => fitBounds(stageBounds)}>Stage</ContextMenu.Item>
          {#each fitTargets as target (target.id)}
            <ContextMenu.Item onSelect={() => fitBounds(target.bounds)}>{target.label}</ContextMenu.Item>
          {/each}
          {#if selection.region}
            {@const selectedRegion = selection.region}
            <ContextMenu.Item onSelect={() => fitBounds(selectedRegion)}>Selected region</ContextMenu.Item>
          {/if}
        </ContextMenu.SubContent>
      </ContextMenu.Sub>
      {#if position && fov}
        <ContextMenu.Item onSelect={() => center(position)}>
          <Focus width="14" height="14" />
          Recenter on live
        </ContextMenu.Item>
      {/if}
      {#if colorGroups.length}
        {@const key = `${instrument.stationId}/${instrument.id}`}
        <ContextMenu.Sub>
          <ContextMenu.SubTrigger><Brush width="14" height="14" />Task colors</ContextMenu.SubTrigger>
          <ContextMenu.SubContent class="min-w-44">
            {#each colorGroups as { axis, dimensions }, index (axis)}
              {@const selected = taskColors.get()[key]?.[axis] ?? ''}
              {#if index}<ContextMenu.Separator />{/if}
              <ContextMenu.RadioGroup
                aria-label={`${stage.qualifiedLabel(axis)} split`}
                value={dimensions.some((dimension) => dimension.id === selected) ? selected : ''}
                onValueChange={(value) =>
                  taskColors.set({
                    ...taskColors.get(),
                    [key]: { ...taskColors.get()[key], [axis]: value }
                  })}
              >
                <ContextMenu.GroupHeading>{stage.qualifiedLabel(axis)} split</ContextMenu.GroupHeading>
                <ContextMenu.RadioItem value="" closeOnSelect={false}>None</ContextMenu.RadioItem>
                {#each dimensions as dimension (dimension.id)}
                  <ContextMenu.RadioItem value={dimension.id} closeOnSelect={false}>
                    {displayName(dimension.id)}
                  </ContextMenu.RadioItem>
                {/each}
              </ContextMenu.RadioGroup>
            {/each}
          </ContextMenu.SubContent>
        </ContextMenu.Sub>
      {/if}
    {/snippet}
    <CentimeterGrid />
    <Group opacity={scoutOpacity}>
      {#each scoutRuns as run, idx (run.id)}
        {#if scoutSelectedIds.includes(run.id)}
          {@const loaded = scoutImages[run.id]}
          <Image
            id={`stage-scout-${run.id}`}
            label={run.name}
            bounds={{
              minX: run.bounds.x,
              maxX: run.bounds.x + run.bounds.width,
              minY: run.bounds.y,
              maxY: run.bounds.y + run.bounds.height
            }}
            image={loaded?.img}
            revision={loaded?.rev ?? 0}
            color={SCOUT_COLORS[idx % SCOUT_COLORS.length]}
          />
        {/if}
      {/each}
    </Group>
    <RoutingRegions
      regions={routingRegions}
      bind:visible={() => routingRegionsVisible.get(), (value) => routingRegionsVisible.set(value)}
    />
    <Fov {preview} bind:visible={() => prefs.stage.liveVisible.get(), (value) => prefs.stage.liveVisible.set(value)} />
    <Tasks bind:this={tasksLayer} {instrument} editingTask={editingTask?.id ?? null} fill={taskColor} />
    <Group>
      {#each routingSplits as rule, index (rule.model)}
        {@const visibilityKey = `${instrument.stationId}/${instrument.id}/${rule.id}`}
        <Routing
          {rule}
          {index}
          disabled={rule.model.disabled}
          resolveThreshold={(value) => rule.model.resolve(value)}
          onedit={({ phase, threshold }) => {
            if (phase === 'start') rule.model.beginEdit();
            else if (phase === 'move') rule.model.patch(threshold, { throttled: true });
            else rule.model.endEdit(threshold);
          }}
          bind:visible={
            () => routingVisibility.get()[visibilityKey] ?? true,
            (visible) => routingVisibility.set({ ...routingVisibility.get(), [visibilityKey]: visible })
          }
          formatDistance={(value) => formatSpatialDistance(value, prefs.spatialUnit.get())}
        />
      {/each}
    </Group>
    <Position {position} {fov} target={commandedTarget} constrain={clampPosition} />
  </StageCanvas>
{:else}
  <div class="flex h-full items-center justify-center text-fg-muted">Waiting for stage limits…</div>
{/if}
