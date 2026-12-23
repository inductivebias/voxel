<script lang="ts">
  import { RefreshCw } from '@voxel/kit/icons';

  import { SCOUT_COLORS, type ScoutController } from './scout.svelte';

  let { scout, lasers = [] }: { scout: ScoutController; lasers?: string[] } = $props();

  const fmtZ = (zs: number[]) =>
    zs.length === 0
      ? '—'
      : zs.length === 1
        ? `${(zs[0] / 1000).toFixed(2)} mm`
        : `${(Math.min(...zs) / 1000).toFixed(2)}–${(Math.max(...zs) / 1000).toFixed(2)} mm`;
  const numCls = 'w-14 rounded border border-line bg-canvas px-1 py-0.5 font-mono text-fg';
</script>

<div class="absolute top-3 left-3 z-20 flex w-76 flex-col gap-1.5 frame-overlay rounded border border-line p-2 text-xs">
  <div class="flex items-center justify-between gap-2">
    <button
      type="button"
      class="font-medium text-fg hover:underline"
      onclick={() => (scout.panelOpen = !scout.panelOpen)}
    >
      Scout &amp; Overviews ({scout.visibleRuns.length})
    </button>
    <div class="flex items-center gap-1">
      <button
        type="button"
        class="rounded border border-line bg-canvas px-1.5 py-0.5 text-[10px] font-medium text-fg hover:bg-element-hover"
        onclick={() => {
          scout.browseOpen = true;
          void scout.loadBrowse(scout.browseDir || undefined);
        }}
        title="Open an OME-Zarr overview from station storage"
      >
        Open…
      </button>
      <button
        type="button"
        class="rounded p-0.5 text-fg-muted hover:bg-element-hover hover:text-fg"
        title="Refresh scout runs"
        onclick={() => void scout.refreshRuns()}
      >
        <RefreshCw class="size-3.5" />
      </button>
    </div>
  </div>

  {#if scout.panelOpen}
    <div class="grid grid-cols-3 gap-0.5 rounded bg-canvas p-0.5 text-[11px]">
      {#each [['layers', 'Layers'], ['scout', 'Scout'], ['roi', 'ROI']] as const as [tab, label] (tab)}
        <button
          type="button"
          class="rounded py-0.5 font-medium transition-colors {scout.activeTab === tab
            ? 'bg-element-selected text-fg'
            : 'text-fg-muted hover:text-fg'}"
          onclick={() => (scout.activeTab = tab)}
        >
          {label}
        </button>
      {/each}
    </div>

    {#if scout.activeTab === 'layers'}
      {#if scout.visibleRuns.length === 0}
        <div class="text-fg-muted">
          No visible overviews.
          {#if scout.hiddenIds.length > 0}
            <button type="button" class="underline hover:text-fg" onclick={() => scout.restoreHiddenRuns()}>
              Restore {scout.hiddenIds.length} hidden
            </button>
          {/if}
        </div>
      {:else}
        <div class="flex max-h-28 flex-col gap-0.5 overflow-y-auto">
          {#each scout.visibleRuns as run, idx (run.id)}
            <div class="flex items-center gap-1 rounded px-1 py-0.5 hover:bg-element-hover">
              <label class="flex min-w-0 flex-1 cursor-pointer items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={scout.selectedIds.includes(run.id)}
                  onchange={() => scout.toggleRun(run.id)}
                  class="accent-primary"
                />
                <span class="size-2 shrink-0 rounded-full" style:background={SCOUT_COLORS[idx % SCOUT_COLORS.length]}
                ></span>
                <span
                  class="truncate text-fg"
                  title={`${run.shape[1]}Z × ${run.shape[2]}Y × ${run.shape[3]}X · Z ${fmtZ(run.z_positions)}`}
                >
                  {run.live ? '● ' : ''}{run.name}
                </span>
              </label>
              <button
                type="button"
                class="rounded px-1 text-[10px] text-fg-muted hover:bg-canvas hover:text-fg"
                title="Hide overlay"
                onclick={() => scout.hideRun(run.id)}
              >
                ×
              </button>
            </div>
          {/each}
        </div>
        <div class="flex items-center justify-between text-[10px] text-fg-muted">
          <button type="button" class="hover:text-fg hover:underline" onclick={() => scout.clearAllRuns()}
            >Hide all</button
          >
          {#if scout.hiddenIds.length > 0}
            <button type="button" class="hover:text-fg hover:underline" onclick={() => scout.restoreHiddenRuns()}>
              Restore ({scout.hiddenIds.length})
            </button>
          {/if}
        </div>
      {/if}

      <div class="grid grid-cols-2 gap-1.5 border-t border-line-faint pt-1.5 text-[11px] text-fg-muted">
        <label class="flex items-center justify-between gap-1">
          Z:
          <select bind:value={scout.zMode} class="rounded border border-line bg-canvas px-1 py-0.5 text-fg">
            <option value="mean">Mean</option>
            <option value="max">Max</option>
            <option value="slice">Slice</option>
          </select>
        </label>
        <label class="flex items-center justify-between gap-1">
          Dim:
          <select bind:value={scout.maxDim} class="rounded border border-line bg-canvas px-1 py-0.5 text-fg">
            {#each [[2048, '2048'], [1024, '1024'], [512, '512'], [0, 'Full']] as const as [v, lbl] (v)}
              <option value={v}>{lbl}</option>
            {/each}
          </select>
        </label>
        {#if scout.zMode === 'slice' && scout.maxZSlices > 1}
          <label class="col-span-2 flex items-center gap-1">
            <span class="w-10">Slice</span>
            <input
              type="range"
              min="0"
              max={scout.maxZSlices - 1}
              step="1"
              bind:value={scout.zIdx}
              class="accent-primary min-w-0 flex-1"
            />
            <span class="w-10 text-right font-mono text-fg">{scout.zIdx + 1}/{scout.maxZSlices}</span>
          </label>
        {/if}
        <div class="col-span-2 flex flex-col gap-1">
          <div class="flex items-center justify-between">
            <span>Contrast ({Math.round(scout.vmin)}–{Math.round(scout.vmax)})</span>
            <button
              type="button"
              class="rounded border border-line bg-canvas px-1.5 py-0.5 text-[10px] font-medium text-fg hover:bg-element-hover"
              onclick={() => void scout.autoContrast()}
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
              bind:value={scout.vminSlider}
              class="accent-primary min-w-0 flex-1"
            />
            <span class="w-12 text-right font-mono text-fg">{Math.round(scout.vmin)}</span>
          </label>
          <label class="flex items-center gap-1">
            <span class="w-7">Max</span>
            <input
              type="range"
              min="0"
              max="1"
              step="0.0005"
              bind:value={scout.vmaxSlider}
              class="accent-primary min-w-0 flex-1"
            />
            <span class="w-12 text-right font-mono text-fg">{Math.round(scout.vmax)}</span>
          </label>
        </div>
        <label class="col-span-2 flex items-center gap-1">
          Opacity:
          <input type="range" min="0.1" max="1" step="0.05" bind:value={scout.opacity} class="accent-primary flex-1" />
        </label>
        <label class="col-span-2 flex cursor-pointer items-center gap-1.5 text-fg">
          <input type="checkbox" bind:checked={scout.clickToMove} class="accent-primary" />
          Click empty stage to move
        </label>
      </div>
    {:else if scout.activeTab === 'scout'}
      <div class="grid grid-cols-2 gap-1.5 text-[11px] text-fg-muted">
        <label class="flex items-center justify-between gap-1">
          Exp (ms)
          <input type="number" min="0.5" max="200" step="1" bind:value={scout.expMs} class={numCls} />
        </label>
        <label class="flex items-center justify-between gap-1">
          Power (mW)
          <input type="number" min="1" max="500" step="10" bind:value={scout.powerMw} class={numCls} />
        </label>
        <label class="col-span-2 flex items-center justify-between gap-1">
          Laser
          <select bind:value={scout.laserId} class="w-36 rounded border border-line bg-canvas px-1 py-0.5 text-fg">
            <option value="">Profile lasers</option>
            {#each lasers as lid (lid)}
              <option value={lid}>{lid}</option>
            {/each}
          </select>
        </label>
        <label class="col-span-2 flex items-center justify-between gap-1">
          Z (mm)
          <input
            type="text"
            placeholder="current Z (or e.g. 20, 22)"
            bind:value={scout.zPositionsText}
            class="w-44 rounded border border-line bg-canvas px-1 py-0.5 font-mono text-fg"
          />
        </label>
        <label class="flex cursor-pointer items-center gap-1 text-fg">
          <input type="checkbox" bind:checked={scout.bracket3d} class="accent-primary" />
          3D Z bracket
        </label>
        <label class="flex cursor-pointer items-center gap-1 text-fg">
          <input type="checkbox" bind:checked={scout.useCustomXy} class="accent-primary" />
          Custom XY
        </label>
        {#if scout.useCustomXy}
          <label class="flex items-center justify-between gap-1"
            >X min <input type="number" step="1" bind:value={scout.xMinMm} class={numCls} /></label
          >
          <label class="flex items-center justify-between gap-1"
            >X max <input type="number" step="1" bind:value={scout.xMaxMm} class={numCls} /></label
          >
          <label class="flex items-center justify-between gap-1"
            >Y min <input type="number" step="1" bind:value={scout.yMinMm} class={numCls} /></label
          >
          <label class="flex items-center justify-between gap-1"
            >Y max <input type="number" step="1" bind:value={scout.yMaxMm} class={numCls} /></label
          >
        {/if}
        <div class="col-span-2 flex items-center gap-1 pt-0.5">
          {#if scout.scoutStatus.running}
            <button
              type="button"
              class="flex-1 rounded border border-danger/50 bg-danger/10 py-1 font-medium text-danger hover:bg-danger/20"
              onclick={() => void scout.cancelScout()}
            >
              Cancel {scout.progressLabel}
            </button>
          {:else}
            <button
              type="button"
              class="flex-1 rounded border border-line bg-canvas py-1 font-medium text-fg hover:bg-element-hover"
              onclick={() => void scout.startScout()}
            >
              Start Scout
            </button>
          {/if}
        </div>
        {#if scout.scoutStatus.error}
          <div class="col-span-2 rounded bg-danger/10 px-1.5 py-1 text-[10px] text-danger">
            {scout.scoutStatus.error}
          </div>
        {/if}
      </div>
    {:else}
      <div class="flex flex-col gap-1.5 text-[11px] text-fg-muted">
        <div class="flex items-center gap-3 text-fg">
          <label class="flex cursor-pointer items-center gap-1"
            ><input type="checkbox" bind:checked={scout.showHeatmap} class="accent-primary" /> Heatmap</label
          >
          <label class="flex cursor-pointer items-center gap-1"
            ><input type="checkbox" bind:checked={scout.showRoi} class="accent-primary" /> ROI strips</label
          >
        </div>
        <label class="flex items-center gap-1">
          <span class="w-10">Conf</span>
          <input
            type="range"
            min="0"
            max="1"
            step="0.01"
            bind:value={scout.confidence}
            oninput={() => scout.schedulePreviewRoi()}
            class="accent-primary min-w-0 flex-1"
          />
          <span class="w-8 text-right font-mono text-fg">{scout.confidence.toFixed(2)}</span>
        </label>
        <div class="grid grid-cols-3 gap-1">
          <label class="flex flex-col gap-0.5"
            >mX (mm) <input
              type="number"
              min="0"
              step="0.5"
              bind:value={scout.marginXMm}
              onchange={() => scout.schedulePreviewRoi()}
              class="rounded border border-line bg-canvas px-1 py-0.5 font-mono text-fg"
            /></label
          >
          <label class="flex flex-col gap-0.5"
            >mY (mm) <input
              type="number"
              min="0"
              step="0.5"
              bind:value={scout.marginYMm}
              onchange={() => scout.schedulePreviewRoi()}
              class="rounded border border-line bg-canvas px-1 py-0.5 font-mono text-fg"
            /></label
          >
          <label class="flex flex-col gap-0.5"
            >mZ (mm) <input
              type="number"
              min="0"
              step="0.25"
              bind:value={scout.marginZMm}
              onchange={() => scout.schedulePreviewRoi()}
              class="rounded border border-line bg-canvas px-1 py-0.5 font-mono text-fg"
            /></label
          >
        </div>
        <div class="flex items-center gap-1">
          {#each [['add', '+ Add', 'border-emerald-500 bg-emerald-500/20 text-fg'], ['erase', '− Erase', 'border-rose-500 bg-rose-500/20 text-fg']] as const as [mode, lbl, activeCls] (mode)}
            <button
              type="button"
              class="flex-1 rounded border py-0.5 {scout.brushMode === mode
                ? activeCls
                : 'border-line bg-canvas text-fg-muted hover:text-fg'}"
              onclick={() => (scout.brushMode = scout.brushMode === mode ? null : mode)}
            >
              {lbl}
            </button>
          {/each}
          <button
            type="button"
            class="rounded border border-line bg-canvas px-1.5 py-0.5 text-fg-muted hover:text-fg"
            disabled={scout.maskEdits.length === 0}
            onclick={() => scout.clearBrushEdits()}
          >
            Clear
          </button>
        </div>
        <label class="flex items-center gap-1">
          <span class="w-10">Brush</span>
          <input
            type="range"
            min="0.5"
            max="10"
            step="0.5"
            bind:value={scout.brushSizeMm}
            class="accent-primary flex-1"
          />
          <span class="w-12 text-right font-mono text-fg">{scout.brushSizeMm.toFixed(1)} mm</span>
        </label>
        <button
          type="button"
          class="rounded border border-line bg-canvas py-1 font-medium text-fg hover:bg-element-hover disabled:opacity-50"
          disabled={scout.roiBusy || !scout.activeRun || scout.activeRun.live}
          onclick={() => void scout.applyRoi()}
        >
          {scout.roiBusy ? 'Applying…' : 'Apply ROI to Task'}
        </button>
        {#if scout.roiSummary}<div class="text-[10px] text-fg">{scout.roiSummary}</div>{/if}
        {#if scout.roiError}<div class="rounded bg-danger/10 px-1.5 py-1 text-[10px] text-danger">
            {scout.roiError}
          </div>{/if}
      </div>
    {/if}
  {/if}
</div>

{#if scout.browseOpen}
  <div
    class="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
    role="dialog"
    aria-label="Open OME-Zarr overview"
  >
    <div class="flex max-h-[75vh] w-full max-w-md flex-col gap-2 frame-dialog p-3 text-xs">
      <div class="flex items-center justify-between gap-2">
        <span class="font-medium text-fg">Open OME-Zarr Overview</span>
        <button
          type="button"
          class="rounded px-1.5 py-0.5 text-fg-muted hover:bg-element-hover hover:text-fg"
          onclick={() => (scout.browseOpen = false)}>Close</button
        >
      </div>
      <div class="flex items-center gap-1.5">
        {#if scout.browseParent}
          <button
            type="button"
            class="rounded border border-line px-1.5 py-0.5 text-fg hover:bg-element-hover"
            onclick={() => void scout.loadBrowse(scout.browseParent ?? undefined)}>↑ Up</button
          >
        {/if}
        <span class="min-w-0 flex-1 truncate font-mono text-[10px] text-fg-muted" title={scout.browseDir}
          >{scout.browseDir}</span
        >
      </div>
      {#if scout.browseError}<div class="rounded bg-danger/10 px-2 py-1 text-danger">{scout.browseError}</div>{/if}
      <div class="flex min-h-32 flex-col gap-1 overflow-y-auto rounded border border-line-faint p-1.5">
        {#each scout.browseZarrs as zp (zp)}
          <button
            type="button"
            class="rounded px-2 py-1 text-left font-mono text-fg hover:bg-element-selected"
            onclick={() => void scout.openZarrPath(zp)}>▣ {zp.split('/').pop()}</button
          >
        {/each}
        {#each scout.browseFolders as fp (fp)}
          <button
            type="button"
            class="rounded px-2 py-1 text-left text-fg-muted hover:bg-element-hover hover:text-fg"
            onclick={() => void scout.loadBrowse(fp)}>▸ {fp.split('/').pop()}</button
          >
        {/each}
        {#if scout.browseZarrs.length === 0 && scout.browseFolders.length === 0}
          <div class="p-2 text-fg-muted">Empty directory</div>
        {/if}
      </div>
    </div>
  </div>
{/if}
