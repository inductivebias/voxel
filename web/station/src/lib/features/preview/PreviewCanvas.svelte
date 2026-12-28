<script lang="ts">
  import { watch } from 'runed';
  import { onMount } from 'svelte';
  import { SvelteMap } from 'svelte/reactivity';

  import type { Instrument } from '$lib/core/model';
  import { prefs } from '$lib/core/prefs';
  import { clampTopLeft, fittedDrawBounds } from '$lib/core/utils/vec';
  import { RadioBar } from '@voxel/kit';
  import { displayName } from '@voxel/kit/format';
  import { pref } from '@voxel/kit/pref';

  import {
    AXIS_GUTTER_X,
    AXIS_GUTTER_Y,
    channelRectInBoundingBox,
    computePhysicalExtent,
    type ImagePhysicalExtent,
    type NormalizedRect,
    resolvePhysicalStageAxis,
    zProjectionFactor
  } from './axis-ticks';
  import PreviewAxisTicks from './PreviewAxisTicks.svelte';
  import PreviewChannels from './PreviewChannels.svelte';
  import PreviewNavigationControls from './PreviewNavigationControls.svelte';
  import { channelBoundingBox } from './render';
  import { channelCameraKey, type PreviewChannel, type PreviewSession, wheelZoomFactor } from './session.svelte';

  interface Props {
    previewer: PreviewSession;
    /** Field of view as a `[width, height]` µm tuple (`instrument.fov`), or null when unavailable. */
    fov: [number, number] | null;
    /** Active instrument for live stage positions, camera pixel sizes, binning, ROI, and magnification. */
    instrument?: Instrument;
  }

  let { previewer, fov, instrument }: Props = $props();

  const cameraLayout = pref<'separate' | 'overlay'>('preview:camera-layout', 'separate');
  const crosshairVisible = prefs.viewer.crosshairVisible;
  const crosshairIndependent = prefs.viewer.crosshairIndependent;
  const axisTicksVisible = prefs.viewer.axisTicksVisible;
  const axisGridVisible = prefs.viewer.axisGridVisible;
  const DEFAULT_CROSSHAIR_POS = { normX: 0.5, normY: 0.5 } as const;
  let sharedCrosshairPos = $state.raw<{ normX: number; normY: number }>(DEFAULT_CROSSHAIR_POS);
  const crosshairPositions = new SvelteMap<string, { normX: number; normY: number }>();
  let activeCrosshairCamera = $state<string | 'all'>('all');

  const visibleChannels = $derived(previewer.channels.filter((channel) => channel.name && channel.visible));
  const cameraKey = channelCameraKey;
  const cameraOptions = $derived.by(() => {
    const options: { id: string; label: string }[] = [];
    for (const channel of visibleChannels) {
      const id = cameraKey(channel);
      if (options.some((opt) => opt.id === id)) continue;
      options.push({ id, label: displayName(id) });
    }
    return options;
  });
  // Channels sharing one sensor remain composited; independent cameras get individual canvases.
  const hasMultipleCameras = $derived(cameraOptions.length > 1);
  const showSeparate = $derived(hasMultipleCameras && cameraLayout.get() === 'separate');

  function getCrosshairPos(cameraId?: string): { normX: number; normY: number } {
    if (!crosshairIndependent.get() || !cameraId) return sharedCrosshairPos;
    return crosshairPositions.get(cameraId) ?? DEFAULT_CROSSHAIR_POS;
  }

  function setCrosshairPos(pos: { normX: number; normY: number }, cameraId?: string | 'all') {
    if (!crosshairIndependent.get() || !cameraId || cameraId === 'all') {
      sharedCrosshairPos = pos;
      for (const cam of cameraOptions) crosshairPositions.set(cam.id, pos);
      return;
    }
    crosshairPositions.set(cameraId, pos);
  }

  function centerCrosshair() {
    setCrosshairPos(DEFAULT_CROSSHAIR_POS, activeCrosshairCamera);
  }

  let canvasEl = $state<HTMLCanvasElement | null>(null);
  const separateCanvases = new SvelteMap<number, HTMLCanvasElement>();
  let isRendering = false;
  let needsRedraw = false;
  let drawPending = false;
  let animFrameId: number | null = null;

  // Live image size, measured from the active canvas each frame (see syncSize).
  let viewW = $state(0);
  let viewH = $state(0);

  watch(
    () => previewer.redrawGeneration,
    () => {
      needsRedraw = true;
    }
  );

  // Measure the container from the DOM and keep the backing store + model aspect in sync. A ResizeObserver
  // can latch a 0 size when this canvas remounts inside the mode-switch fade; clientWidth never does.
  function syncSize() {
    const canvases = showSeparate ? [...separateCanvases.values()] : canvasEl ? [canvasEl] : [];
    if (!canvases.length) return;
    const dpr = devicePixelRatio;
    for (const canvas of canvases) {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (w <= 0 || h <= 0) continue;
      const width = Math.round(w * dpr);
      const height = Math.round(h * dpr);
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
        needsRedraw = true;
      }
    }
    const w = canvases[0].clientWidth;
    const h = canvases[0].clientHeight;
    if (w !== viewW || h !== viewH) {
      viewW = w;
      viewH = h;
      if (w > 0 && h > 0) previewer.setDisplayAspect(w / h);
    }
  }

  // Pan/zoom on the canvas element itself, so overlay siblings (controls, navigator) never trip it.
  function setupPanZoom(el: HTMLCanvasElement, cameraId?: string): () => void {
    let isPanning = false;
    let isDraggingCrosshair = false;
    let dragTargetCamera: string | 'all' | undefined = cameraId;
    let panStartX = 0;
    let panStartY = 0;
    let startViewport = { ...previewer.viewport };

    const normalizedPoint = (e: MouseEvent) => {
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      return {
        normX: Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)),
        normY: Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height))
      };
    };

    const resolveOverlayTarget = (pt: { normX: number; normY: number }): string | 'all' | undefined => {
      if (cameraId) return cameraId;
      if (!crosshairIndependent.get() || cameraOptions.length <= 1) return cameraOptions[0]?.id ?? 'all';
      if (activeCrosshairCamera !== 'all') return activeCrosshairCamera;
      // In overlay mode with "All" selected and per-camera enabled, pick the nearest camera crosshair.
      let nearestId = cameraOptions[0].id;
      let nearestDist = Infinity;
      for (const cam of cameraOptions) {
        const pos = getCrosshairPos(cam.id);
        const dist = Math.hypot(pt.normX - pos.normX, pt.normY - pos.normY);
        if (dist < nearestDist) {
          nearestDist = dist;
          nearestId = cam.id;
        }
      }
      return nearestId;
    };

    const updateCrosshair = (e: MouseEvent) => {
      const pt = normalizedPoint(e);
      if (!pt) return;
      setCrosshairPos(pt, dragTargetCamera ?? activeCrosshairCamera);
    };

    const pointerDown = (e: PointerEvent) => {
      if (e.button !== 0) return;
      el.setPointerCapture(e.pointerId);
      if (crosshairVisible.get()) {
        const pt = normalizedPoint(e);
        dragTargetCamera = pt ? resolveOverlayTarget(pt) : cameraId;
        if (cameraId && crosshairIndependent.get()) {
          activeCrosshairCamera = cameraId;
        }
        isDraggingCrosshair = true;
        if (pt) setCrosshairPos(pt, dragTargetCamera);
        return;
      }
      isPanning = true;
      panStartX = e.clientX;
      panStartY = e.clientY;
      startViewport = { ...previewer.viewport };
    };

    const pointerMove = (e: PointerEvent) => {
      if (isDraggingCrosshair) {
        updateCrosshair(e);
        return;
      }
      if (!isPanning) return;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const bounds = fittedDrawBounds(rect.width / rect.height, startViewport, previewer.boundingBoxAspect);
      const dx = ((e.clientX - panStartX) / (rect.width * bounds.w)) * startViewport.w;
      const dy = ((e.clientY - panStartY) / (rect.height * bounds.h)) * startViewport.h;
      const newX = clampTopLeft(startViewport.x - dx, startViewport.w);
      const newY = clampTopLeft(startViewport.y - dy, startViewport.h);
      previewer.setViewport({ x: newX, y: newY, w: startViewport.w, h: startViewport.h });
    };

    const pointerUp = (e: PointerEvent) => {
      if (e.button !== 0) return;
      if (el.hasPointerCapture(e.pointerId)) el.releasePointerCapture(e.pointerId);
      isPanning = false;
      isDraggingCrosshair = false;
    };

    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const vp = previewer.viewport;
      const bounds = fittedDrawBounds(rect.width / rect.height, vp, previewer.boundingBoxAspect);
      // Keep the sensor point under the cursor fixed on screen.
      const mouseX = (e.clientX - rect.left) / rect.width;
      const mouseY = (e.clientY - rect.top) / rect.height;
      const u = Math.max(0, Math.min(1, (mouseX - bounds.x) / bounds.w));
      const v = Math.max(0, Math.min(1, (mouseY - bounds.y) / bounds.h));
      previewer.zoomBy(wheelZoomFactor(e), vp.x + u * vp.w, vp.y + v * vp.h, u, v);
    };

    el.addEventListener('pointerdown', pointerDown, { passive: true });
    el.addEventListener('pointermove', pointerMove, { passive: true });
    el.addEventListener('pointerup', pointerUp, { passive: true });
    el.addEventListener('pointercancel', pointerUp, { passive: true });
    el.addEventListener('wheel', wheel, { passive: false });

    return () => {
      el.removeEventListener('pointerdown', pointerDown);
      el.removeEventListener('pointermove', pointerMove);
      el.removeEventListener('pointerup', pointerUp);
      el.removeEventListener('pointercancel', pointerUp);
      el.removeEventListener('wheel', wheel);
    };
  }

  function panZoomAction(el: HTMLCanvasElement) {
    needsRedraw = true;
    const teardown = setupPanZoom(el);
    return { destroy: teardown };
  }

  function registerChannelCanvas(el: HTMLCanvasElement, channel: PreviewChannel) {
    separateCanvases.set(channel.idx, el);
    needsRedraw = true;
    const teardown = setupPanZoom(el, cameraKey(channel));
    return {
      destroy() {
        separateCanvases.delete(channel.idx);
        teardown();
      }
    };
  }

  function frameLoop() {
    if (!isRendering) return;
    syncSize();
    // draw() picks the overlay canvas or the side-by-side canvases; canvasEl is null side by side.
    if (needsRedraw && !drawPending) void draw();
    animFrameId = requestAnimationFrame(frameLoop);
  }

  async function draw() {
    drawPending = true;
    try {
      do {
        needsRedraw = false;
        if (showSeparate) {
          for (const channel of visibleChannels) {
            const canvas = separateCanvases.get(channel.idx);
            if (canvas && channel.name) await previewer.renderChannel(canvas, channel.name);
          }
        } else if (canvasEl) {
          await previewer.render(canvasEl);
        }
      } while (needsRedraw && isRendering);
    } catch (error) {
      console.error('[preview] WebGPU render failed:', error);
    } finally {
      drawPending = false;
    }
  }

  onMount(() => {
    syncSize(); // seed size + aspect before the first frame
    isRendering = true;
    frameLoop();

    return () => {
      isRendering = false;
      if (animFrameId !== null) cancelAnimationFrame(animFrameId);
    };
  });

  function sampleAtCrosshair(pos: { normX: number; normY: number }, channelName?: string, cameraId?: string) {
    void previewer.redrawGeneration;
    const aspect = viewW > 0 && viewH > 0 ? viewW / viewH : 1;
    const samples = previewer.samplePixel(pos.normX, pos.normY, aspect, channelName);
    if (!channelName && cameraId && crosshairIndependent.get() && hasMultipleCameras) {
      return samples.filter((s) =>
        visibleChannels.some((ch) => cameraKey(ch) === cameraId && ch.name === s.channelName)
      );
    }
    return samples;
  }

  // ── Physical axis ticks ──
  const stagePos = $derived.by(() => {
    const stage = instrument?.stage;
    if (!stage) return null;
    const yAxis = resolvePhysicalStageAxis(stage.labels, 'y');
    const zAxis = resolvePhysicalStageAxis(stage.labels, 'z');
    return { yUm: stage.position(yAxis), zUm: stage.position(zAxis) };
  });

  function cameraExtent(channel?: PreviewChannel): ImagePhysicalExtent | null {
    const cameraId = channel ? cameraKey(channel) : cameraOptions[0]?.id;
    const camera = cameraId ? instrument?.cameras.get(cameraId) : undefined;
    const det = cameraId ? instrument?.hal.detection[cameraId] : undefined;
    const rotationDeg = channel?.rotationDeg ?? det?.rotation_deg ?? 0;

    // `frameAreaUm` is the camera's physical ROI area on the sensor (binning-independent, matching backend FOV).
    if (camera?.frameAreaUm && det) {
      const extent = computePhysicalExtent(
        camera.frameAreaUm,
        det.magnification,
        rotationDeg,
        zProjectionFactor(det.acquisition_geometry)
      );
      if (extent) return extent;
    }

    // No physical frame area (or magnification): label the image in output pixels rather than guessing a scale.
    const px =
      camera?.outputFrameSizePx ??
      camera?.frameSizePx ??
      (channel?.overviewFrame
        ? { x: channel.overviewFrame.width, y: channel.overviewFrame.height }
        : channel && channel.sensorWidth > 0 && channel.sensorHeight > 0
          ? { x: channel.sensorWidth, y: channel.sensorHeight }
          : null);
    if (!px) return null;
    const pxExtent = computePhysicalExtent(px, 1, rotationDeg);
    return pxExtent ? { ...pxExtent, unit: 'px' } : null;
  }

  /** Renderer dimensions for a channel, falling back to the camera's live frame size before streaming starts. */
  function channelRenderDims(channel: PreviewChannel): {
    rotationDeg: number;
    sensorWidth: number;
    sensorHeight: number;
    scale: number;
  } {
    if (channel.sensorWidth > 0 && channel.sensorHeight > 0) {
      return {
        rotationDeg: channel.rotationDeg,
        sensorWidth: channel.sensorWidth,
        sensorHeight: channel.sensorHeight,
        scale: channel.scale
      };
    }
    const camera = instrument?.cameras.get(cameraKey(channel));
    const dims = camera?.outputFrameSizePx ?? camera?.frameSizePx ?? camera?.sensorSizePx;
    return {
      rotationDeg: channel.rotationDeg,
      sensorWidth: dims?.x ?? 0,
      sensorHeight: dims?.y ?? 0,
      scale: channel.scale
    };
  }

  /** Shared bounding box for axis ticks: matches live rendered frames once streaming, and camera geometry when idle. */
  const tickBox = $derived.by(() => {
    const live = channelBoundingBox(previewer.channels);
    if (live.maxW > 0 && live.maxH > 0) return live;
    return channelBoundingBox(visibleChannels.map((ch) => ({ ...channelRenderDims(ch), visible: true })));
  });

  const tickBoundingAspect = $derived(
    tickBox.maxW > 0 && tickBox.maxH > 0 ? tickBox.maxW / tickBox.maxH : previewer.boundingBoxAspect
  );

  /** Where the renderer draws this channel inside the shared bounding box of all visible channels. */
  function channelImageRect(channel: PreviewChannel | undefined): NormalizedRect | null {
    if (!channel) return null;
    return channelRectInBoundingBox(channelRenderDims(channel), tickBox);
  }

  function overlayTicksMatch(channels: PreviewChannel[]): boolean {
    if (channels.length <= 1) return true;
    const refExtent = cameraExtent(channels[0]);
    const refRect = channelImageRect(channels[0]);
    if (!refExtent || !refRect) return false;
    return channels.slice(1).every((ch) => {
      const ext = cameraExtent(ch);
      const rect = channelImageRect(ch);
      if (!ext || !rect) return false;
      return (
        (ext.unit ?? 'µm') === (refExtent.unit ?? 'µm') &&
        Math.abs(ext.widthUm - refExtent.widthUm) <= 1e-3 &&
        Math.abs(ext.heightZUm - refExtent.heightZUm) <= 1e-3 &&
        Math.abs(rect.x - refRect.x) <= 1e-4 &&
        Math.abs(rect.y - refRect.y) <= 1e-4 &&
        Math.abs(rect.w - refRect.w) <= 1e-4 &&
        Math.abs(rect.h - refRect.h) <= 1e-4
      );
    });
  }

  const showOverlayTicks = $derived(axisTicksVisible.get() && !showSeparate && overlayTicksMatch(visibleChannels));

  // ── Scale bar ──
  // Pick a "nice" round bar length that fits ~15-25% of the canvas width.
  const NICE_STEPS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000];

  const scaleBar = $derived.by(() => {
    const [fovW, fovH] = fov ?? [0, 0];
    if (!Number.isFinite(fovW) || !Number.isFinite(fovH) || fovW <= 0 || fovH <= 0) return null;

    const cw = viewW;
    const ch = viewH;
    if (cw <= 0 || ch <= 0) return null;

    const vp = previewer.viewport;
    // Use the same frame-or-FOV geometry as the navigation controls, including before streaming.
    const bounds = fittedDrawBounds(cw / ch, vp, previewer.boundingBoxAspect);
    const drawW = bounds.w * cw;

    const umPerPx = (vp.w * fovW) / drawW;
    if (!Number.isFinite(umPerPx) || umPerPx <= 0) return null;

    const targetUm = umPerPx * cw * 0.2;
    const barUm = NICE_STEPS.findLast((s) => s <= targetUm) ?? NICE_STEPS[0];
    const barPx = barUm / umPerPx;

    const label = barUm >= 1000 ? `${barUm / 1000} mm` : `${barUm} µm`;
    return { barPx, label };
  });
</script>

{#snippet scaleBarBadge(bar: { barPx: number; label: string } | null)}
  <span class="font-mono text-fg">{bar?.label ?? '--'}</span>
  <div class="h-2 rounded-full bg-fg" style:width="{bar?.barPx ?? 0}px"></div>
{/snippet}

{#snippet crosshairOverlay(opts?: { channelName?: string; cameraId?: string; cameraLabel?: string })}
  {#if crosshairVisible.get()}
    {@const pos = getCrosshairPos(opts?.cameraId)}
    {@const samples = sampleAtCrosshair(pos, opts?.channelName, opts?.cameraId)}
    <div class="pointer-events-none absolute inset-x-0 z-10 h-px bg-fg/70 halo" style:top="{pos.normY * 100}%"></div>
    <div class="pointer-events-none absolute inset-y-0 z-10 w-px bg-fg/70 halo" style:left="{pos.normX * 100}%"></div>
    <div
      class="pointer-events-none absolute z-10 flex flex-col gap-0.5 frame-overlay px-2 py-1 font-mono text-xs text-fg tabular-nums {pos.normX >
      0.7
        ? '-translate-x-2'
        : 'translate-x-2'} {pos.normY > 0.8 ? '-translate-y-2' : 'translate-y-2'}"
      style:left={pos.normX > 0.7 ? undefined : `${pos.normX * 100}%`}
      style:right={pos.normX > 0.7 ? `${(1 - pos.normX) * 100}%` : undefined}
      style:top={pos.normY > 0.8 ? undefined : `${pos.normY * 100}%`}
      style:bottom={pos.normY > 0.8 ? `${(1 - pos.normY) * 100}%` : undefined}
    >
      {#if opts?.cameraLabel}
        <span class="text-2xs font-sans text-fg-muted">{opts.cameraLabel}</span>
      {/if}
      {#if samples.length > 0}
        <span class="text-fg-muted">({samples[0].sensorX}, {samples[0].sensorY})</span>
        {#if samples.length === 1}
          <span>I = {samples[0].value}</span>
        {:else}
          {#each samples as sample (sample.channelName)}
            <div class="flex items-center gap-1.5">
              {#if sample.color}
                <span class="size-2 rounded-full" style:background-color={sample.color}></span>
              {/if}
              <span class="text-fg-muted">{sample.label}</span>
              <span class="ml-auto">{sample.value}</span>
            </div>
          {/each}
        {/if}
      {:else}
        <span class="text-fg-muted">--</span>
      {/if}
    </div>
  {/if}
{/snippet}

<div class="relative size-full {showOverlayTicks ? 'bg-black' : ''}">
  {#if showSeparate}
    {@const gutterX = axisTicksVisible.get() ? AXIS_GUTTER_X : 0}
    {@const gutterY = axisTicksVisible.get() ? AXIS_GUTTER_Y : 0}
    <div class="grid size-full grid-cols-2 gap-2 p-2">
      {#each visibleChannels as channel (channel.idx)}
        {@const extent = cameraExtent(channel)}
        <div class="relative min-h-0 min-w-0 overflow-hidden rounded-md bg-black">
          <div
            class="absolute"
            style:top="{gutterY}px"
            style:bottom="{gutterY}px"
            style:left="{gutterX}px"
            style:right="{gutterX}px"
          >
            <canvas
              use:registerChannelCanvas={channel}
              class="size-full {crosshairVisible.get() ? 'cursor-crosshair' : ''}"
            ></canvas>
            {@render crosshairOverlay({ channelName: channel.name, cameraId: cameraKey(channel) })}
          </div>
          {#if axisTicksVisible.get()}
            <PreviewAxisTicks
              {extent}
              viewport={previewer.viewport}
              boundingAspect={tickBoundingAspect}
              imageRect={channelImageRect(channel)}
              canvasW={viewW}
              canvasH={viewH}
              {stagePos}
              showGrid={axisGridVisible.get()}
            />
          {/if}
          <div class="pointer-events-none absolute top-2 left-2 rounded bg-canvas/80 px-2 py-1 text-sm text-fg">
            {displayName(channel.config?.detection ?? channel.name ?? '')} · {channel.label}
          </div>
        </div>
      {/each}
    </div>
  {:else}
    {@const primaryChannel = visibleChannels[0]}
    {@const primaryExtent = cameraExtent(primaryChannel)}
    {@const gutterX = showOverlayTicks ? AXIS_GUTTER_X : 0}
    {@const gutterY = showOverlayTicks ? AXIS_GUTTER_Y : 0}
    <div
      class="absolute"
      style:top="{gutterY}px"
      style:bottom="{gutterY}px"
      style:left="{gutterX}px"
      style:right="{gutterX}px"
    >
      <canvas
        bind:this={canvasEl}
        use:panZoomAction
        class="size-full {crosshairVisible.get() ? 'cursor-crosshair' : ''}"
      ></canvas>
      {#if hasMultipleCameras && crosshairIndependent.get()}
        {#each cameraOptions as cam (cam.id)}
          {@render crosshairOverlay({ cameraId: cam.id, cameraLabel: cam.label })}
        {/each}
      {:else}
        {@render crosshairOverlay({ cameraId: cameraOptions[0]?.id })}
      {/if}
    </div>
    {#if showOverlayTicks}
      <PreviewAxisTicks
        extent={primaryExtent}
        viewport={previewer.viewport}
        boundingAspect={tickBoundingAspect}
        imageRect={channelImageRect(primaryChannel)}
        canvasW={viewW}
        canvasH={viewH}
        {stagePos}
        showGrid={axisGridVisible.get()}
      />
    {:else if axisTicksVisible.get() && visibleChannels.length > 1}
      <div
        class="text-2xs pointer-events-none absolute top-11 left-1/2 z-20 -translate-x-1/2 rounded bg-canvas/80 px-2 py-0.5 text-fg-muted"
      >
        Axis ticks hidden: cameras differ in extent
      </div>
    {/if}
  {/if}

  {#if hasMultipleCameras}
    <div class="pointer-events-auto absolute top-3 left-1/2 z-20 -translate-x-1/2 frame-floating">
      <RadioBar
        value={showSeparate ? 'separate' : 'overlay'}
        options={['separate', 'overlay'] as const}
        formatLabel={(layout) => (layout === 'separate' ? 'Side by side' : 'Overlay')}
        onChange={(layout) => cameraLayout.set(layout)}
        size="sm"
        aria-label="Camera layout"
      />
    </div>
  {/if}

  {#if previewer.error}
    <div
      class="absolute inset-x-4 top-pane-header z-10 rounded border border-danger-muted bg-overlay px-3 py-2 text-danger-fg"
    >
      {previewer.error}
    </div>
  {/if}

  <!-- Center the ui-sm toolbar, including its p-1 padding and panel border; the minimap expands below it. -->
  <!-- top-[calc((var(--pane-header-height)-var(--ui-sm))/2-var(--spacing)-1px)] -->
  <div class="pointer-events-none absolute top-2 left-3 z-10 w-74">
    <PreviewNavigationControls
      {previewer}
      cameras={cameraOptions}
      {activeCrosshairCamera}
      onSelectCrosshairCamera={(id) => (activeCrosshairCamera = id)}
      onCenterCrosshair={centerCrosshair}
    />
  </div>

  <div class="pointer-events-none absolute bottom-3 left-3 z-10 w-58">
    <PreviewChannels {previewer} />
  </div>

  <!-- Isolated scale bar. -->
  <div class="pointer-events-none absolute right-4 bottom-4 z-10 flex h-6 flex-col items-end justify-end gap-0.5 halo">
    {#if scaleBar}
      {@render scaleBarBadge(scaleBar)}
    {:else}
      {@render scaleBarBadge(null)}
    {/if}
  </div>
</div>
