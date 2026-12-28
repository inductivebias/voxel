<script lang="ts">
  import { ElementSize, watch } from 'runed';
  import { onMount } from 'svelte';

  import { prefs } from '$lib/core/prefs';
  import { clampTopLeft } from '$lib/core/utils/vec';
  import { NumberBox } from '@voxel/kit';
  import { Activity, Camera, ChevronDown, Crosshair, GridLines, Loader, RotateCw, Ruler } from '@voxel/kit/icons';

  import { isFullViewport } from './render';
  import {
    DEFAULT_VIEWPORT,
    MAX_CAMERA_SCALE,
    MIN_CAMERA_SCALE,
    type PreviewSession,
    wheelZoomFactor
  } from './session.svelte';

  interface CrosshairCameraOption {
    id: string;
    label: string;
  }

  interface Props {
    previewer: PreviewSession;
    cameras?: CrosshairCameraOption[];
    activeCrosshairCamera?: string | 'all';
    onSelectCrosshairCamera?: (cameraId: string | 'all') => void;
    onCenterCrosshair?: () => void;
  }

  const ACTIONS = [
    ['snapshot', Camera, 'Take single-frame laser snapshot', 'saves .tif & keeps frame on screen'],
    ['snr', Activity, 'Run stationary SNR & photobleaching diagnostics', '32 frames + 8 dark, opens HTML report']
  ] as const;

  let {
    previewer,
    cameras = [],
    activeCrosshairCamera = 'all',
    onSelectCrosshairCamera,
    onCenterCrosshair
  }: Props = $props();

  const navigatorVisible = prefs.viewer.navigatorVisible;
  const crosshairVisible = prefs.viewer.crosshairVisible;
  const crosshairIndependent = prefs.viewer.crosshairIndependent;
  const axisTicksVisible = prefs.viewer.axisTicksVisible;
  const axisGridVisible = prefs.viewer.axisGridVisible;
  let minimapEl = $state<HTMLDivElement | null>(null);
  let canvasEl = $state<HTMLCanvasElement | null>(null);
  let drawing = false;
  let redraw = false;

  const canvasSize = new ElementSize(() => canvasEl);
  const minimapAspect = $derived.by(() => {
    const aspect = previewer.boundingBoxAspect;
    return Number.isFinite(aspect) && aspect > 0 ? aspect : 1;
  });
  const viewportZoomed = $derived(!isFullViewport(previewer.viewport));
  const primaryRotationDeg = $derived(previewer.getCameraRotationDeg(cameras[0]?.id));

  async function drawMinimap() {
    if (!navigatorVisible.get() || !canvasEl) return;
    if (drawing) {
      redraw = true;
      return;
    }
    drawing = true;
    try {
      do {
        redraw = false;
        // The minimap can close while a draw is running, which removes the canvas.
        const canvas = canvasEl;
        if (!canvas || !navigatorVisible.get()) break;
        await previewer.renderFull(canvas);
      } while (redraw);
    } finally {
      drawing = false;
    }
  }

  watch(
    () => [canvasSize.width, canvasSize.height] as const,
    ([width, height]) => {
      if (!canvasEl || width <= 0 || height <= 0) return;
      const dpr = devicePixelRatio;
      canvasEl.width = Math.round(width * dpr);
      canvasEl.height = Math.round(height * dpr);
      void drawMinimap();
    }
  );

  watch(
    () => previewer.redrawGeneration,
    () => void drawMinimap()
  );

  onMount(() => void drawMinimap());

  let dragging = false;
  let startX = 0;
  let startY = 0;
  let startViewport = { ...DEFAULT_VIEWPORT };

  function pointerDown(e: PointerEvent) {
    if (e.button !== 0) return;
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    dragging = true;
    startX = e.clientX;
    startY = e.clientY;
    startViewport = { ...previewer.viewport };
  }

  function pointerMove(e: PointerEvent) {
    if (!dragging || !minimapEl) return;
    const rect = minimapEl.getBoundingClientRect();
    const dx = (e.clientX - startX) / rect.width;
    const dy = (e.clientY - startY) / rect.height;
    const { w, h } = previewer.viewport;
    previewer.setViewport({
      x: clampTopLeft(startViewport.x + dx, w),
      y: clampTopLeft(startViewport.y + dy, h),
      w,
      h
    });
  }

  function pointerUp(e: PointerEvent) {
    if (e.button !== 0) return;
    (e.currentTarget as HTMLElement).releasePointerCapture(e.pointerId);
    dragging = false;
  }

  function recenter(e: PointerEvent) {
    if (e.button !== 0 || !minimapEl) return;
    const rect = minimapEl.getBoundingClientRect();
    const { w, h } = previewer.viewport;
    const x = (e.clientX - rect.left) / rect.width - w / 2;
    const y = (e.clientY - rect.top) / rect.height - h / 2;
    previewer.setViewport({ x: clampTopLeft(x, w), y: clampTopLeft(y, h), w, h });
  }

  function wheelZoom(e: WheelEvent) {
    e.preventDefault();
    const { x, y, w, h } = previewer.viewport;
    previewer.zoomBy(wheelZoomFactor(e), x + w / 2, y + h / 2, 0.5, 0.5);
  }
</script>

<div class="pointer-events-auto flex w-full flex-col overflow-hidden frame-overlay">
  <div class="flex items-center gap-0.75 p-1 font-mono text-base">
    <NumberBox model={previewer.panXModel} prefix="X" decimals={2} class="min-w-0 bg-transparent pr-0.5 pl-0" />
    <NumberBox model={previewer.panYModel} prefix="Y" decimals={2} class="min-w-0 bg-transparent pr-0.5 pl-0" />
    <NumberBox model={previewer.zoomModel} prefix="K" class="min-w-0 bg-transparent pr-0.5 pl-0" />
    <button
      type="button"
      onclick={() => previewer.rotateClockwise()}
      class="flex h-6 w-5 shrink-0 cursor-pointer items-center justify-center rounded text-fg-muted transition-colors hover:bg-element-hover hover:text-fg"
      aria-label="Rotate preview 90° clockwise"
      title="Rotate preview 90° clockwise ({primaryRotationDeg}°)"
    >
      <RotateCw width="14" height="14" />
    </button>
    <button
      type="button"
      onclick={() => crosshairVisible.set(!crosshairVisible.get())}
      class="flex h-6 w-5 shrink-0 cursor-pointer items-center justify-center rounded transition-colors hover:bg-element-hover hover:text-fg {crosshairVisible.get()
        ? 'bg-element-selected text-fg'
        : 'text-fg-muted'}"
      aria-pressed={crosshairVisible.get()}
      aria-label="Toggle pixel crosshair"
      title={crosshairVisible.get() ? 'Hide pixel crosshair' : 'Show pixel crosshair'}
    >
      <Crosshair width="14" height="14" />
    </button>
    {#each ACTIONS as [id, Icon, label, detail] (id)}
      <button
        type="button"
        onclick={() => void (id === 'snapshot' ? previewer.takeSnapshot() : previewer.runSnrDiagnostics(32, 8))}
        disabled={previewer.pendingAction !== null || previewer.previewing}
        class="flex h-6 w-5 shrink-0 cursor-pointer items-center justify-center rounded text-fg-muted transition-colors hover:bg-element-hover hover:text-fg disabled:cursor-not-allowed disabled:opacity-40"
        aria-label={label}
        title={previewer.previewing ? `Stop live preview first (${label.toLowerCase()})` : `${label} (${detail})`}
      >
        {#if previewer.pendingAction === id}
          <Loader width="14" height="14" class="animate-spin text-fg" />
        {:else}
          <Icon width="14" height="14" />
        {/if}
      </button>
    {/each}
    <button
      type="button"
      onclick={() => axisTicksVisible.set(!axisTicksVisible.get())}
      class="flex h-6 w-5 shrink-0 cursor-pointer items-center justify-center rounded transition-colors hover:bg-element-hover hover:text-fg {axisTicksVisible.get()
        ? 'bg-element-selected text-fg'
        : 'text-fg-muted'}"
      aria-pressed={axisTicksVisible.get()}
      aria-label="Toggle physical axis ticks"
      title={axisTicksVisible.get() ? 'Hide physical axis ticks' : 'Show physical axis ticks'}
    >
      <Ruler width="14" height="14" />
    </button>
    <button
      type="button"
      onclick={() => navigatorVisible.set(!navigatorVisible.get())}
      class="flex h-6 w-4 shrink-0 cursor-pointer items-center justify-center rounded text-fg-muted transition-colors hover:bg-element-hover hover:text-fg"
      aria-expanded={navigatorVisible.get()}
      aria-label={navigatorVisible.get() ? 'Hide navigator' : 'Show navigator'}
      title={navigatorVisible.get() ? 'Hide navigator' : 'Show navigator'}
    >
      <ChevronDown
        width="14"
        height="14"
        class="transition-transform {navigatorVisible.get() ? 'rotate-180' : '-rotate-90'}"
      />
    </button>
  </div>

  {#if cameras.length > 1 || (cameras.length === 1 && navigatorVisible.get())}
    <div class="flex flex-col gap-1 border-t border-line-muted p-1.5 text-xs">
      {#each cameras as cam (cam.id)}
        {@const rot = previewer.getCameraRotationDeg(cam.id)}
        <div class="flex items-center gap-1.5">
          <span class="min-w-0 flex-1 truncate text-fg-muted" title={cam.label}>{cam.label}</span>
          <button
            type="button"
            onclick={() => previewer.rotateClockwise(cam.id)}
            class="flex h-6 shrink-0 cursor-pointer items-center gap-0.5 rounded px-1 font-mono text-fg-muted transition-colors hover:bg-element-hover hover:text-fg"
            aria-label="Rotate {cam.label} 90° clockwise"
            title="Rotate {cam.label} 90° clockwise"
          >
            <RotateCw width="12" height="12" />
            <span>{rot}°</span>
          </button>
          <NumberBox
            value={previewer.getCameraScale(cam.id)}
            onChange={(value) => previewer.setCameraScale(cam.id, value)}
            min={MIN_CAMERA_SCALE}
            max={MAX_CAMERA_SCALE}
            step={0.01}
            bigStep={0.1}
            home={1}
            prefix="S"
            suffix="×"
            aria-label="{cam.label} scale"
            class="w-24 shrink-0"
          />
        </div>
      {/each}
    </div>
  {/if}

  {#if crosshairVisible.get()}
    <div class="flex flex-col gap-1 border-t border-line-muted p-1.5 text-xs">
      <div class="flex items-center justify-between gap-1">
        <button
          type="button"
          onclick={onCenterCrosshair}
          class="bg-element cursor-pointer rounded px-2 py-0.5 text-fg transition-colors hover:bg-element-hover"
        >
          Center
        </button>
        {#if cameras.length > 1}
          <div class="flex items-center gap-0.5 rounded bg-canvas/60 p-0.5">
            <button
              type="button"
              onclick={() => crosshairIndependent.set(true)}
              class="cursor-pointer rounded-xs px-1.5 py-0.5 transition-colors {crosshairIndependent.get()
                ? 'bg-element-selected text-fg'
                : 'text-fg-muted hover:text-fg'}"
              aria-pressed={crosshairIndependent.get()}
            >
              Per camera
            </button>
            <button
              type="button"
              onclick={() => crosshairIndependent.set(false)}
              class="cursor-pointer rounded-xs px-1.5 py-0.5 transition-colors {!crosshairIndependent.get()
                ? 'bg-element-selected text-fg'
                : 'text-fg-muted hover:text-fg'}"
              aria-pressed={!crosshairIndependent.get()}
            >
              Linked
            </button>
          </div>
        {/if}
      </div>
      {#if cameras.length > 1 && crosshairIndependent.get()}
        <div class="flex flex-wrap items-center gap-0.5">
          <button
            type="button"
            onclick={() => onSelectCrosshairCamera?.('all')}
            class="cursor-pointer rounded-xs px-1.5 py-0.5 transition-colors {activeCrosshairCamera === 'all'
              ? 'bg-element-selected text-fg'
              : 'text-fg-muted hover:text-fg'}"
            aria-pressed={activeCrosshairCamera === 'all'}
          >
            All
          </button>
          {#each cameras as cam (cam.id)}
            <button
              type="button"
              onclick={() => onSelectCrosshairCamera?.(cam.id)}
              class="cursor-pointer rounded-xs px-1.5 py-0.5 transition-colors {activeCrosshairCamera === cam.id
                ? 'bg-element-selected text-fg'
                : 'text-fg-muted hover:text-fg'}"
              aria-pressed={activeCrosshairCamera === cam.id}
            >
              {cam.label}
            </button>
          {/each}
        </div>
      {/if}
    </div>
  {/if}

  {#if axisTicksVisible.get()}
    <div class="flex items-center justify-between gap-1 border-t border-line-muted p-1.5 text-xs">
      <span class="text-fg-muted">Axis ticks</span>
      <button
        type="button"
        onclick={() => axisGridVisible.set(!axisGridVisible.get())}
        class="flex cursor-pointer items-center gap-1 rounded px-2 py-0.5 transition-colors {axisGridVisible.get()
          ? 'bg-element-selected text-fg'
          : 'bg-element text-fg-muted hover:bg-element-hover hover:text-fg'}"
        aria-pressed={axisGridVisible.get()}
      >
        <GridLines width="12" height="12" />
        <span>Grid</span>
      </button>
    </div>
  {/if}

  {#if navigatorVisible.get()}
    <div class="border-t border-line-muted p-1.5">
      <div
        bind:this={minimapEl}
        class="relative w-full overflow-hidden rounded-xs border border-line-faint"
        style:aspect-ratio={minimapAspect}
        onwheel={wheelZoom}
      >
        <canvas
          bind:this={canvasEl}
          role="button"
          tabindex={-1}
          aria-label="Recenter viewport"
          onpointerdown={recenter}
          class="absolute inset-0 size-full cursor-pointer"
        ></canvas>
        {#if viewportZoomed}
          <div
            role="slider"
            aria-label="Preview viewport"
            aria-valuenow={Math.round(previewer.viewport.x * 100)}
            tabindex="-1"
            class="absolute min-h-5 min-w-5 cursor-move border border-fg bg-tint halo transition-colors hover:bg-tint-hover"
            style:left="{previewer.viewport.x * 100}%"
            style:top="{previewer.viewport.y * 100}%"
            style:width="{previewer.viewport.w * 100}%"
            style:height="{previewer.viewport.h * 100}%"
            onpointerdown={pointerDown}
            onpointermove={pointerMove}
            onpointerup={pointerUp}
          ></div>
        {/if}
      </div>
    </div>
  {/if}
</div>
