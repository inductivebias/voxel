<script lang="ts">
  import { onMount } from 'svelte';
  import { Group } from 'svelte-konva';

  import { Button } from '@voxel/kit';
  import { RefreshCw } from '@voxel/kit/icons';

  import CentimeterGrid from './CentimeterGrid.svelte';
  import type { Bounds, Orientation, Point, Viewport } from './geometry';
  import Image from './Image.svelte';
  import Position from './Position.svelte';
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
  }

  type ZMode = 'mean' | 'max' | 'slice';

  let {
    stationId,
    bounds,
    travelBounds,
    orientation,
    position,
    target = null,
    fov = null,
    onMove
  }: {
    stationId: string;
    bounds: Bounds;
    travelBounds?: Bounds | null;
    orientation: Orientation;
    position: Point | null;
    target?: Point | null;
    fov?: { width: number; height: number } | null;
    onMove: (point: Point) => void;
  } = $props();

  let runs = $state<ScoutRunInfo[]>([]);
  let selectedIds = $state<string[]>([]);
  let loading = $state(false);
  let error = $state<string | null>(null);

  let zMode = $state<ZMode>('mean');
  let zIdx = $state(0);
  let maxDim = $state(2048);
  let vmin = $state(19);
  let vmax = $state(60);
  let opacity = $state(0.85);
  let clickToMove = $state(true);
  let viewport = $state<Viewport | null>(null);

  let images = $state<Record<string, { img: HTMLImageElement; rev: number }>>({});

  const OVERLAY_COLORS = ['#38bdf8', '#f472b6', '#34d399', '#fbbf24', '#a78bfa'];

  async function loadRuns() {
    loading = true;
    error = null;
    try {
      const res = await fetch(`/api/stations/${encodeURIComponent(stationId)}/scouts`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const list: ScoutRunInfo[] = await res.json();
      runs = list;
      if (selectedIds.length === 0 && list.length > 0) {
        selectedIds = [list[0].id];
      } else {
        selectedIds = selectedIds.filter((id) => list.some((r) => r.id === id));
      }
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
    } finally {
      loading = false;
    }
  }

  async function autoContrast() {
    const rid = selectedIds[0] ?? runs[0]?.id;
    if (!rid) return;
    try {
      const params = new URLSearchParams({ z_mode: zMode, z_idx: String(zIdx) });
      const res = await fetch(`/api/stations/${encodeURIComponent(stationId)}/scouts/${encodeURIComponent(rid)}/stats?${params}`);
      if (!res.ok) return;
      const stats: { min: number; max: number; p1: number; p99: number } = await res.json();
      vmin = Math.round(stats.p1 * 4) / 4;
      vmax = Math.max(vmin + 0.5, Math.round(stats.p99 * 4) / 4);
    } catch {
      // ignore transient errors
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
    const ids = selectedIds;
    const mode = zMode;
    const zi = zIdx;
    const md = maxDim;
    const lo = vmin;
    const hi = vmax;
    const sid = stationId;

    for (const id of ids) {
      const params = new URLSearchParams({
        z_mode: mode,
        z_idx: String(zi),
        max_dim: String(md),
        vmin: String(lo),
        vmax: String(hi)
      });
      const url = `/api/stations/${encodeURIComponent(sid)}/scouts/${encodeURIComponent(id)}/image?${params}`;
      const el = new globalThis.Image();
      el.crossOrigin = 'anonymous';
      el.onload = () => {
        const prevRev = images[id]?.rev ?? 0;
        images = { ...images, [id]: { img: el, rev: prevRev + 1 } };
      };
      el.src = url;
    }
  });

  onMount(() => {
    void loadRuns();
  });
</script>

<div class="flex h-full min-h-96 flex-col overflow-hidden rounded-md border border-line bg-panel">
  <div class="flex flex-wrap items-center justify-between gap-2 border-b border-line-faint px-3 py-2">
    <div class="flex items-center gap-2">
      <span class="text-sm font-medium text-fg">Scout Navigator</span>
      <span class="text-xs text-fg-muted">1 cm grid</span>
      <Button variant="quiet" size="xs" onclick={() => void loadRuns()} disabled={loading} title="Refresh scout runs">
        <RefreshCw class="size-3.5" />
      </Button>
    </div>

    <div class="flex flex-wrap items-center gap-3 text-xs">
      <label class="flex items-center gap-1 text-fg-muted">
        Z:
        <select
          bind:value={zMode}
          class="rounded border border-line bg-canvas px-1.5 py-0.5 text-xs text-fg"
        >
          <option value="mean">Mean</option>
          <option value="max">Max</option>
          <option value="slice">Slice</option>
        </select>
      </label>

      {#if zMode === 'slice' && maxZCount > 1}
        <label class="flex items-center gap-1 text-fg-muted">
          Plane:
          <input
            type="range"
            min="0"
            max={maxZCount - 1}
            bind:value={zIdx}
            class="w-16 accent-primary"
          />
          <span class="font-mono text-fg">{zIdx + 1}/{maxZCount}</span>
        </label>
      {/if}

      <label class="flex items-center gap-1 text-fg-muted">
        Max dim:
        <select
          bind:value={maxDim}
          class="rounded border border-line bg-canvas px-1.5 py-0.5 text-xs text-fg"
        >
          <option value={2048}>2048 px</option>
          <option value={1024}>1024 px</option>
          <option value={512}>512 px</option>
          <option value={0}>Full</option>
        </select>
      </label>

      <label class="flex items-center gap-1 text-fg-muted">
        Min:
        <input type="range" min="0" max="254" step="0.25" bind:value={vmin} class="w-20 accent-primary" title="Black level" />
        <input type="number" min="0" max="254" step="0.25" bind:value={vmin} class="w-14 rounded border border-line bg-canvas px-1 py-0.5 font-mono text-xs text-fg" />
      </label>

      <label class="flex items-center gap-1 text-fg-muted">
        Max:
        <input type="range" min="0.5" max="255" step="0.25" bind:value={vmax} class="w-20 accent-primary" title="White level" />
        <input type="number" min="0.5" max="255" step="0.25" bind:value={vmax} class="w-14 rounded border border-line bg-canvas px-1 py-0.5 font-mono text-xs text-fg" />
      </label>

      <Button variant="quiet" size="xs" onclick={() => void autoContrast()} title="Auto brightness/contrast from image min/max">
        Auto
      </Button>

      <label class="flex items-center gap-1 text-fg-muted">
        Opacity:
        <input type="range" min="0.1" max="1" step="0.05" bind:value={opacity} class="w-14 accent-primary" />
      </label>

      <label class="flex cursor-pointer items-center gap-1.5 text-fg">
        <input type="checkbox" bind:checked={clickToMove} class="accent-primary" />
        Click to move
      </label>
    </div>
  </div>

  <div class="grid min-h-0 flex-1 grid-cols-1 md:grid-cols-[220px_minmax(0,1fr)]">
    <div class="flex flex-col gap-1.5 overflow-y-auto border-b border-line-faint p-2 md:border-r md:border-b-0">
      <div class="text-xs font-medium text-fg-muted">Scout Runs ({runs.length})</div>
      {#if error}
        <div class="text-xs text-danger">Failed to load: {error}</div>
      {:else if runs.length === 0}
        <div class="text-xs text-fg-muted">
          No scout OME-Zarr runs found yet. Run <code class="font-mono">vxl scout</code> to create one.
        </div>
      {:else}
        {#each runs as run, idx (run.id)}
          {@const checked = selectedIds.includes(run.id)}
          {@const swatch = OVERLAY_COLORS[idx % OVERLAY_COLORS.length]}
          <label
            class="flex cursor-pointer items-start gap-2 rounded px-1.5 py-1 text-xs hover:bg-element-hover"
            title={run.path}
          >
            <input
              type="checkbox"
              {checked}
              onchange={() => toggleRun(run.id)}
              class="mt-0.5 accent-primary"
            />
            <span class="mt-1 size-2 shrink-0 rounded-full" style:background={swatch}></span>
            <span class="min-w-0 flex-1">
              <span class="block truncate font-medium text-fg">{run.name}</span>
              <span class="block font-mono text-[11px] text-fg-muted">
                {run.shape[1]}Z × {run.shape[2]}Y × {run.shape[3]}X
              </span>
            </span>
          </label>
        {/each}
      {/if}
    </div>

    <div class="relative min-h-80 min-w-0">
      <StageCanvas
        {bounds}
        {orientation}
        bind:viewport
        onstageclick={(point) => {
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
            {/if}
          {/each}
        </Group>
        <Position {position} {fov} {target} constrain={clampPoint} />

        {#snippet overlay(_view, _width, _height, cursor)}
          <div class="pointer-events-none absolute bottom-3 left-3 z-10 flex flex-wrap gap-3 rounded bg-panel/85 px-2 py-1 font-mono text-xs text-fg backdrop-blur-xs">
            {#if cursor}
              <span>
                Cursor: {(cursor.x / 10_000).toFixed(2)}, {(cursor.y / 10_000).toFixed(2)} cm
                <span class="text-fg-muted">({(cursor.x / 1000).toFixed(2)}, {(cursor.y / 1000).toFixed(2)} mm)</span>
              </span>
            {/if}
            {#if position}
              <span class="text-fg-muted">
                Stage: {(position.x / 10_000).toFixed(2)}, {(position.y / 10_000).toFixed(2)} cm
              </span>
            {/if}
          </div>
        {/snippet}
      </StageCanvas>
    </div>
  </div>
</div>
