<script lang="ts">
  import { useEventListener } from 'runed';
  import type { Snippet } from 'svelte';

  import type { ColormapCatalog } from '$lib/core/model';
  import { ContextMenu, NumberInput } from '@voxel/kit';
  import { EyeOff } from '@voxel/kit/icons';

  import { resolveColormapStops } from './render';

  interface Props {
    label: string;
    histData: number[] | null;
    levelsMin: number;
    levelsMax: number;
    onLevelsChange: (min: number, max: number) => void;
    onAutoLevel: () => void;
    colormap: string | null;
    catalog: ColormapCatalog;
    centerControl: Snippet<[columnWidth: number]>;
    dataTypeMax?: number;
    svgHeight?: number;
    visible?: boolean;
    onVisibilityChange?: (visible: boolean) => void;
  }

  let {
    label,
    histData,
    levelsMin,
    levelsMax,
    onLevelsChange,
    onAutoLevel,
    colormap,
    catalog,
    centerControl,
    dataTypeMax = 65535,
    svgHeight = 52,
    visible,
    onVisibilityChange
  }: Props = $props();

  // ── Constants ─────────────────────────────────────────────────────

  const labelGap = 4;
  const gradientId = `ch-grad-${Array.from(crypto.getRandomValues(new Uint8Array(4)), (b) => b.toString(16).padStart(2, '0')).join('')}`;

  // ── State ─────────────────────────────────────────────────────────

  let windowMin = $state(0);
  let windowMax = $state(0);
  let svgWidth = $state(256);
  let columnWidth = $state(288);
  let dragging = $state<'min' | 'max' | null>(null);
  let histContainerEl = $state<HTMLElement | null>(null);
  // The width of a level number, measured, so the 2 numbers do not overlap.
  let labelWidth = $state(36);

  // ── Derived: Domain ───────────────────────────────────────────────

  const colors = $derived(resolveColormapStops(colormap, catalog));

  const hasValidData = $derived(!!histData && histData.length > 0);
  const numBins = $derived(histData?.length || 1);
  const startBin = $derived(Math.max(0, Math.min(numBins - 2, Math.floor((windowMin / dataTypeMax) * (numBins - 1)))));
  const endBin = $derived(
    Math.max(startBin + 1, Math.min(numBins - 1, Math.ceil((windowMax / dataTypeMax) * (numBins - 1))))
  );
  const isZoomedWindow = $derived(windowMin > 0 || windowMax < dataTypeMax);
  const minIntensity = $derived(Math.round(levelsMin * dataTypeMax));
  const maxIntensity = $derived(Math.round(levelsMax * dataTypeMax));

  // ── Mapping: level ↔ pixel X ──────────────────────────────────────

  function levelToX(level: number): number {
    if (windowMax === windowMin) return 0;
    const intensity = level * dataTypeMax;
    return ((intensity - windowMin) / (windowMax - windowMin)) * svgWidth;
  }

  function xToLevel(clientX: number, rect: DOMRect): number {
    const x = Math.max(0, Math.min(svgWidth, clientX - rect.left));
    const rel = x / svgWidth;
    const intensity = windowMin + rel * (windowMax - windowMin);
    return intensity / dataTypeMax;
  }

  // ── Derived: Geometry ─────────────────────────────────────────────

  const minHandleX = $derived(Math.max(0, Math.min(svgWidth, levelToX(levelsMin))));
  const maxHandleX = $derived(Math.max(0, Math.min(svgWidth - 2, levelToX(levelsMax))));

  const displayHist = $derived.by(() => {
    if (!hasValidData || !histData) return [];
    const slice = histData.slice(startBin, endBin + 1);
    const peak = Math.max(...slice);
    if (peak === 0) return slice.map(() => 0);
    return slice.map((c) => c / peak);
  });

  const bgPoints = $derived.by(() => {
    if (displayHist.length === 0) return '';
    return displayHist
      .map((v, i) => {
        const x = (i / (displayHist.length - 1 || 1)) * svgWidth;
        const y = svgHeight - v * svgHeight;
        return `${x},${y}`;
      })
      .join(' ');
  });

  const fgEntries = $derived.by(() => {
    if (displayHist.length < 2 || svgWidth <= 0) return [];
    const step = svgWidth / (displayHist.length - 1);
    const yAt = (x: number): number => {
      const fIdx = x / step;
      const i0 = Math.max(0, Math.min(displayHist.length - 1, Math.floor(fIdx)));
      const i1 = Math.min(i0 + 1, displayHist.length - 1);
      const t = fIdx - i0;
      const v = displayHist[i0] + (displayHist[i1] - displayHist[i0]) * t;
      return svgHeight - v * svgHeight;
    };
    const entries: { x: number; y: number }[] = [{ x: minHandleX, y: yAt(minHandleX) }];
    for (let i = 0; i < displayHist.length; i++) {
      const x = i * step;
      if (x > minHandleX && x < maxHandleX) {
        entries.push({ x, y: svgHeight - displayHist[i] * svgHeight });
      }
    }
    entries.push({ x: maxHandleX, y: yAt(maxHandleX) });
    return entries;
  });

  const fgPoints = $derived(fgEntries.map((p) => `${p.x},${p.y}`).join(' '));

  const fgPolygon = $derived.by(() => {
    if (fgEntries.length < 2) return '';
    const first = fgEntries[0];
    const last = fgEntries[fgEntries.length - 1];
    return `${first.x},${svgHeight} ${fgEntries.map((p) => `${p.x},${p.y}`).join(' ')} ${last.x},${svgHeight}`;
  });

  const labelPositions = $derived.by(() => {
    const containerW = svgWidth;

    // Position left edge at handle X; CSS margin handles the visual offset
    let minLeft = minHandleX;
    let maxLeft = maxHandleX;

    // Ensure they don't overlap
    const minDist = labelWidth + labelGap;
    if (maxLeft - minLeft < minDist) {
      const mid = (minLeft + maxLeft) / 2;
      minLeft = mid - minDist / 2;
      maxLeft = mid + minDist / 2;
    }

    // Shift pair into bounds
    if (minLeft < 0) {
      const shift = -minLeft;
      minLeft += shift;
      maxLeft += shift;
    }
    if (maxLeft > containerW - labelWidth) {
      const shift = maxLeft - (containerW - labelWidth);
      maxLeft -= shift;
      minLeft -= shift;
    }

    // Final safety clamp
    minLeft = Math.max(0, minLeft);
    maxLeft = Math.min(containerW - labelWidth, maxLeft);

    return { minLeft, maxLeft };
  });

  // ── Handlers: Drag ────────────────────────────────────────────────

  function onHandleDown(e: PointerEvent, handle: 'min' | 'max') {
    e.preventDefault();
    (e.currentTarget as SVGElement).setPointerCapture(e.pointerId);
    dragging = handle;
  }

  function onHandleMove(e: PointerEvent) {
    if (!dragging) return;
    const svg = (e.currentTarget as SVGElement).closest('svg');
    if (!svg) return;
    const level = xToLevel(e.clientX, svg.getBoundingClientRect());

    const minGap = 1 / dataTypeMax;
    if (dragging === 'min') {
      onLevelsChange(Math.max(0, Math.min(level, levelsMax - minGap)), levelsMax);
    } else {
      onLevelsChange(levelsMin, Math.min(1, Math.max(level, levelsMin + minGap)));
    }
  }

  function onHandleUp(e: PointerEvent) {
    (e.currentTarget as SVGElement).releasePointerCapture(e.pointerId);
    dragging = null;
  }

  // ── Handlers: Wheel Zoom ──────────────────────────────────────────

  function onHistWheel(e: WheelEvent) {
    e.preventDefault();

    const range = windowMax - windowMin;
    const zoomFactor = e.deltaY > 0 ? 1.15 : 0.85;
    const newRange = Math.max(range * zoomFactor, dataTypeMax * 0.01);

    const rect = (e.currentTarget as HTMLElement).getBoundingClientRect();
    const mouseRel = (e.clientX - rect.left) / rect.width;
    const pivot = windowMin + range * mouseRel;

    windowMin = Math.max(0, Math.round(pivot - newRange * mouseRel));
    windowMax = Math.min(dataTypeMax, Math.round(pivot + newRange * (1 - mouseRel)));
  }

  useEventListener(() => histContainerEl, 'wheel', onHistWheel, { passive: false });

  // ── Handlers: Min/Max Fit & Auto Levels ───────────────────────────

  function imageBinRange(): { lo: number; hi: number } | null {
    if (!hasValidData || !histData) return null;
    let lo = -1;
    let hi = -1;
    for (let i = 0; i < numBins; i++) {
      if (histData[i] > 0) {
        lo = i;
        break;
      }
    }
    if (lo < 0) return null;
    for (let i = numBins - 1; i >= lo; i--) {
      if (histData[i] > 0) {
        hi = i;
        break;
      }
    }
    return { lo, hi };
  }

  function fitMinMax() {
    const range = imageBinRange();
    if (!range) return;
    const minSpan = Math.max(1, Math.ceil((dataTypeMax + 1) / numBins));
    let nextMin = Math.floor((range.lo / numBins) * (dataTypeMax + 1));
    let nextMax = Math.min(dataTypeMax, Math.ceil(((range.hi + 1) / numBins) * (dataTypeMax + 1)) - 1);
    if (nextMax - nextMin < minSpan) {
      if (nextMin + minSpan <= dataTypeMax) nextMax = nextMin + minSpan;
      else nextMin = Math.max(0, nextMax - minSpan);
    }
    windowMin = nextMin;
    windowMax = nextMax;
  }

  function autoFit() {
    const range = imageBinRange();
    if (!range) return;
    const minSpan = Math.max(1, Math.ceil((dataTypeMax + 1) / numBins));
    const pad = Math.max(1, (range.hi - range.lo) * 0.15);
    let nextMin = Math.round((Math.max(0, range.lo - pad) / (numBins - 1)) * dataTypeMax);
    let nextMax = Math.round((Math.min(numBins - 1, range.hi + pad) / (numBins - 1)) * dataTypeMax);
    if (nextMax - nextMin < minSpan) {
      if (nextMin + minSpan <= dataTypeMax) nextMax = nextMin + minSpan;
      else nextMin = Math.max(0, nextMax - minSpan);
    }
    windowMin = nextMin;
    windowMax = nextMax;
  }

  function resetWindow() {
    windowMin = 0;
    windowMax = dataTypeMax;
  }

  function autoLevels() {
    if (hasValidData) onAutoLevel();
  }

  // ── Handlers: Input Commits ───────────────────────────────────────

  // Each number takes the whole range of the data type, so the 4 numbers have 1 width. These keep min below max.
  function setLevel(kind: 'min' | 'max', intensity: number) {
    if (kind === 'min') onLevelsChange(Math.min(intensity, maxIntensity - 1) / dataTypeMax, levelsMax);
    else onLevelsChange(levelsMin, Math.max(intensity, minIntensity + 1) / dataTypeMax);
  }

  function setWindow(bound: 'min' | 'max', intensity: number) {
    if (bound === 'min') windowMin = Math.min(intensity, windowMax - 1);
    else windowMax = Math.max(intensity, windowMin + 1);
  }

  // ── Effects ───────────────────────────────────────────────────────

  $effect.pre(() => {
    resetWindow();
  });
</script>

{#snippet handle(x: number, colorClass: string, ariaLabel: string, value: number, kind: 'min' | 'max')}
  <line
    x1={x}
    y1="0"
    x2={x}
    y2={svgHeight}
    class={colorClass}
    stroke-width="1"
    stroke-opacity="0.9"
    pointer-events="none"
  />
  <line
    x1={x}
    y1="0"
    x2={x}
    y2={svgHeight}
    stroke="transparent"
    stroke-width="12"
    class="cursor-ew-resize"
    onpointerdown={(e) => onHandleDown(e, kind)}
    onpointermove={onHandleMove}
    onpointerup={onHandleUp}
    role="slider"
    tabindex="0"
    aria-label={ariaLabel}
    aria-valuenow={value}
  />
{/snippet}

{#snippet intensity(value: number, onChange: (value: number) => void, label: string, align: 'left' | 'right' = 'left')}
  <NumberInput {value} {onChange} min={0} max={dataTypeMax} step={1} {align} aria-label={label} />
{/snippet}

{#snippet floatingLabel(left: number, value: number, kind: 'min' | 'max')}
  <span class="hist-input floating-input" style:left="{left}px" bind:offsetWidth={labelWidth}>
    {@render intensity(
      value,
      (next) => setLevel(kind, next),
      kind === 'min' ? 'Minimum level value' : 'Maximum level value'
    )}
  </span>
{/snippet}

{#snippet histSvg()}
  {#if hasValidData}
    <svg
      width="100%"
      height={svgHeight}
      role="img"
      aria-label="Histogram for {label}"
      class="bg-canvas"
      bind:clientWidth={svgWidth}
    >
      <defs>
        <linearGradient id={gradientId} x1="0%" y1="0%" x2="100%" y2="0%">
          {#each colors as stop, i (i)}
            <stop offset="{colors.length === 1 ? 100 : (i / (colors.length - 1)) * 100}%" stop-color={stop} />
          {/each}
        </linearGradient>
      </defs>

      {#if bgPoints}
        <polyline points={bgPoints} fill="none" stroke-width="1" class="non-scaling stroke-fg-faint" />
      {/if}
      {#if fgPolygon}
        <polygon points={fgPolygon} fill="url(#{gradientId})" fill-opacity="0.15" stroke="none" />
      {/if}
      {#if fgPoints}
        <polyline points={fgPoints} fill="none" stroke="url(#{gradientId})" stroke-width="1.5" class="non-scaling" />
      {/if}

      {@render handle(minHandleX, 'stroke-success-fg', 'Minimum level', minIntensity, 'min')}
      {@render handle(maxHandleX, 'stroke-warning-fg', 'Maximum level', maxIntensity, 'max')}
    </svg>
  {:else}
    <div class="bg-canvas" style:height="{svgHeight}px"></div>
  {/if}
{/snippet}

<div class="relative flex flex-col" bind:clientWidth={columnWidth}>
  {#if visible === false && onVisibilityChange}
    <div class="absolute inset-0 z-10 flex items-center justify-center bg-backdrop">
      <button
        class="flex items-center justify-center rounded p-1 text-fg-muted transition-colors hover:text-fg"
        onclick={() => onVisibilityChange?.(true)}
        aria-label="Show channel"
      >
        <EyeOff width="14" height="14" />
      </button>
    </div>
  {/if}

  <div class="flex items-center justify-between gap-1">
    <span class="hist-input">
      {@render intensity(windowMin, (next) => setWindow('min', next), 'Window minimum')}
    </span>

    <div class="mx-1 min-w-0 flex-1">
      {@render centerControl(columnWidth)}
    </div>

    <div class="flex shrink-0 items-center gap-0.5">
      <button
        type="button"
        class="hist-btn"
        disabled={!hasValidData}
        title="Rescale histogram axis to the minimum and maximum values in the image"
        onclick={fitMinMax}
      >
        Min/Max
      </button>
      {#if isZoomedWindow}
        <button
          type="button"
          class="hist-btn"
          title="Reset histogram axis to full bit-depth range (0–{dataTypeMax})"
          onclick={resetWindow}
        >
          Full
        </button>
      {/if}
      <button
        type="button"
        class="hist-btn"
        disabled={!hasValidData}
        title="Auto-level contrast handles"
        onclick={autoLevels}
      >
        Auto
      </button>
    </div>

    <span class="hist-input hist-input-right">
      {@render intensity(windowMax, (next) => setWindow('max', next), 'Window maximum', 'right')}
    </span>
  </div>

  <ContextMenu.Root>
    <ContextMenu.Trigger class="relative bg-transparent" bind:ref={histContainerEl} ondblclick={resetWindow}>
      {@render histSvg()}
    </ContextMenu.Trigger>
    <ContextMenu.Content class="min-w-36" side="top" align="start">
      <ContextMenu.Item onSelect={fitMinMax} disabled={!hasValidData}>Fit Min/Max</ContextMenu.Item>
      <ContextMenu.Item onSelect={autoFit} disabled={!hasValidData}>Auto Fit (Padded)</ContextMenu.Item>
      <ContextMenu.Item onSelect={autoLevels} disabled={!hasValidData}>Auto Levels</ContextMenu.Item>
      <ContextMenu.Separator />
      <ContextMenu.Item onSelect={resetWindow}>Reset Window</ContextMenu.Item>
      {#if onVisibilityChange}
        <ContextMenu.Separator />
        <ContextMenu.Item onSelect={() => onVisibilityChange?.(!visible)}>
          {visible ? 'Hide' : 'Show'} Channel
        </ContextMenu.Item>
      {/if}
    </ContextMenu.Content>
  </ContextMenu.Root>

  <div class="floating-row relative">
    {#if hasValidData}
      {@render floatingLabel(labelPositions.minLeft, minIntensity, 'min')}
      {@render floatingLabel(labelPositions.maxLeft, maxIntensity, 'max')}
    {:else}
      <div class="flex h-full items-center justify-center text-[10px] text-fg-faint">No histogram data</div>
    {/if}
  </div>
</div>

<style>
  .non-scaling {
    vector-effect: non-scaling-stroke;
  }

  .floating-row {
    height: 14px;
    overflow: visible;
  }

  .hist-input {
    --char-offset: 3px;
    display: inline-flex;
    margin-left: calc(-1 * var(--char-offset));
    font-size: 0.75rem;
    line-height: 1;
    color: var(--color-fg-muted);
    border: 1px solid transparent;
    border-radius: 2px;
    transition: border-color 0.15s ease;
  }

  .hist-input-right {
    margin-left: 0;
    margin-right: calc(-1 * var(--char-offset));
  }

  .hist-input:hover {
    border-color: var(--color-control-line);
  }

  .hist-input:focus-within {
    color: var(--color-fg);
    border-color: var(--color-focus);
  }

  .floating-input {
    position: absolute;
    top: 0;
  }

  .hist-btn {
    padding: 1px 4px;
    font-size: 0.65rem;
    line-height: 1.25;
    color: var(--color-fg-muted);
    background: var(--color-element-bg);
    border: 1px solid var(--color-control-line);
    border-radius: 2px;
    cursor: pointer;
    white-space: nowrap;
    transition:
      color 0.15s ease,
      background-color 0.15s ease;
  }

  .hist-btn:hover:not(:disabled) {
    color: var(--color-fg);
    background: var(--color-element-hover);
  }

  .hist-btn:disabled {
    opacity: 0.4;
    cursor: default;
  }
</style>
