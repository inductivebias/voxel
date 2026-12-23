<script lang="ts">
  import type { PreviewViewport } from '$lib/core/model/types';
  import { fittedDrawBounds } from '$lib/core/utils/vec';

  import {
    AXIS_GUTTER_X,
    AXIS_GUTTER_Y,
    computeAxisTicks,
    computeEdgeRanges,
    type ImagePhysicalExtent,
    type NormalizedRect,
    type TickTier,
    visibleImageWindow
  } from './axis-ticks';

  interface Props {
    /** Physical image extent (µm) along horizontal Y and vertical stage Z. */
    extent: ImagePhysicalExtent | null;
    /** Current pan/zoom viewport in normalized [0, 1] image coordinates. */
    viewport: PreviewViewport;
    /** Aspect ratio (width / height) of the renderer's shared bounding box (`previewer.boundingBoxAspect`). */
    boundingAspect: number;
    /** Where the renderer draws this image inside the bounding box (normalized; default: the whole box). */
    imageRect?: NormalizedRect | null;
    /** Inner camera canvas CSS width in pixels (excluding gutters). */
    canvasW: number;
    /** Inner camera canvas CSS height in pixels (excluding gutters). */
    canvasH: number;
    /** Live physical stage Y and Z positions (µm) for absolute top/left ticks. */
    stagePos: { yUm: number; zUm: number } | null;
    /** Draw a faint 100 µm grid and relative center crosshair inside the image frame. */
    showGrid?: boolean;
  }

  let {
    extent,
    viewport,
    boundingAspect,
    imageRect = null,
    canvasW,
    canvasH,
    stagePos,
    showGrid = false
  }: Props = $props();

  const FULL_RECT: NormalizedRect = { x: 0, y: 0, w: 1, h: 1 };

  const TICK_LEN: Record<TickTier, number> = { major: 8, medium: 5.5, minor: 3 };
  const TICK_OPACITY: Record<TickTier, number> = { major: 0.9, medium: 0.65, minor: 0.4 };
  const REL_Y_OPTS = { anchorUm: 0, minLabelSpacingPx: 54, signed: true } as const;
  const REL_Z_OPTS = { anchorUm: 0, minLabelSpacingPx: 22, signed: true } as const;

  const layout = $derived.by(() => {
    if (!extent || canvasW <= 0 || canvasH <= 0 || boundingAspect <= 0) return null;

    // Same fit as the renderer: the bounding box is fitted to the canvas, and this image sits inside it.
    const bounds = fittedDrawBounds(canvasW / canvasH, viewport, boundingAspect);
    const win = visibleImageWindow(imageRect ?? FULL_RECT, viewport);
    if (!win) return null;

    const outerW = canvasW + AXIS_GUTTER_X * 2;
    const outerH = canvasH + AXIS_GUTTER_Y * 2;
    const left = AXIS_GUTTER_X + (bounds.x + win.screen.x * bounds.w) * canvasW;
    const top = AXIS_GUTTER_Y + (bounds.y + win.screen.y * bounds.h) * canvasH;
    const drawW = win.screen.w * bounds.w * canvasW;
    const drawH = win.screen.h * bounds.h * canvasH;
    if (drawW < 40 || drawH < 40) return null;

    // Without a pixel size the extent is in image pixels: absolute edges count from 0 at the top-left corner.
    const pixels = extent.unit === 'px';
    const origin = pixels ? { yUm: extent.widthUm / 2, zUm: extent.heightZUm / 2 } : stagePos;
    const ranges = computeEdgeRanges(extent, win.local, origin);
    const absYOpts = origin ? { anchorUm: pixels ? 0 : origin.yUm, minLabelSpacingPx: 54, pixels } : undefined;
    const absZOpts = origin ? { anchorUm: pixels ? 0 : origin.zUm, minLabelSpacingPx: 22, pixels } : undefined;
    const topTicks = ranges.absY ? computeAxisTicks(ranges.absY[0], ranges.absY[1], drawW, absYOpts) : null;
    const leftTicks = ranges.absZ ? computeAxisTicks(ranges.absZ[0], ranges.absZ[1], drawH, absZOpts) : null;
    const bottomTicks = computeAxisTicks(ranges.relY[0], ranges.relY[1], drawW, { ...REL_Y_OPTS, pixels });
    const rightTicks = computeAxisTicks(ranges.relZ[0], ranges.relZ[1], drawH, { ...REL_Z_OPTS, pixels });

    const centerFracX = (0.5 - win.local.x) / win.local.w;
    const centerFracY = (0.5 - win.local.y) / win.local.h;

    return {
      outerW,
      outerH,
      left,
      top,
      drawW,
      drawH,
      topTicks,
      leftTicks,
      bottomTicks,
      rightTicks,
      centerFracX,
      centerFracY
    };
  });
</script>

{#if layout}
  {@const { outerW, outerH, left, top, drawW, drawH } = layout}
  {@const { topTicks, leftTicks, bottomTicks, rightTicks, centerFracX, centerFracY } = layout}
  {@const right = left + drawW}
  {@const bottom = top + drawH}
  {@const midX = left + drawW / 2}
  {@const midY = top + drawH / 2}
  <svg
    class="pointer-events-none absolute inset-0 size-full font-mono text-[10px] tabular-nums"
    viewBox="0 0 {outerW} {outerH}"
    aria-hidden="true"
  >
    <!-- Optional faint physical grid (100 µm major lines + relative center lines) -->
    {#if showGrid}
      <g>
        {#if topTicks}
          {#each topTicks.ticks as tick (`gy-${tick.valueUm}`)}
            {#if tick.tier === 'major' && !tick.isCorner}
              {@const x = left + tick.frac * drawW}
              <line x1={x} y1={top} x2={x} y2={bottom} stroke="white" stroke-opacity="0.09" stroke-width="1" />
            {/if}
          {/each}
        {/if}
        {#if leftTicks}
          {#each leftTicks.ticks as tick (`gz-${tick.valueUm}`)}
            {#if tick.tier === 'major' && !tick.isCorner}
              {@const y = top + tick.frac * drawH}
              <line x1={left} y1={y} x2={right} y2={y} stroke="white" stroke-opacity="0.09" stroke-width="1" />
            {/if}
          {/each}
        {/if}
        {#if centerFracX >= 0 && centerFracX <= 1}
          {@const cx = left + centerFracX * drawW}
          <line
            x1={cx}
            y1={top}
            x2={cx}
            y2={bottom}
            class="stroke-accent-fg/30"
            stroke-width="1"
            stroke-dasharray="4 4"
          />
        {/if}
        {#if centerFracY >= 0 && centerFracY <= 1}
          {@const cy = top + centerFracY * drawH}
          <line
            x1={left}
            y1={cy}
            x2={right}
            y2={cy}
            class="stroke-accent-fg/30"
            stroke-width="1"
            stroke-dasharray="4 4"
          />
        {/if}
      </g>
    {/if}

    <!-- Crisp image frame border -->
    <rect
      x={left - 0.5}
      y={top - 0.5}
      width={drawW + 1}
      height={drawH + 1}
      fill="none"
      stroke="white"
      stroke-opacity="0.35"
      stroke-width="1"
    />

    <!-- Top edge: absolute Y stage position (white) -->
    {#if topTicks}
      <g class="fill-white/90 stroke-white">
        {#each topTicks.ticks as tick (`t-${tick.frac}-${tick.valueUm}`)}
          {@const x = left + tick.frac * drawW}
          <line
            x1={x}
            y1={top}
            x2={x}
            y2={top - TICK_LEN[tick.tier]}
            stroke-width={tick.tier === 'major' ? 1.2 : 1}
            stroke-opacity={TICK_OPACITY[tick.tier]}
          />
          {#if tick.label !== null}
            <text {x} y={top - 12} text-anchor="middle" stroke="none">{tick.label}</text>
          {/if}
        {/each}
        <g class="font-sans font-medium" font-size="11" stroke="none">
          <text x={midX} y={top - 28} text-anchor="middle" opacity="0.7">Y [{topTicks.unit}]</text>
        </g>
      </g>
    {/if}

    <!-- Left edge: absolute Z stage position (white) -->
    {#if leftTicks}
      <g class="fill-white/90 stroke-white">
        {#each leftTicks.ticks as tick (`l-${tick.frac}-${tick.valueUm}`)}
          {@const y = top + tick.frac * drawH}
          <line
            x1={left}
            y1={y}
            x2={left - TICK_LEN[tick.tier]}
            y2={y}
            stroke-width={tick.tier === 'major' ? 1.2 : 1}
            stroke-opacity={TICK_OPACITY[tick.tier]}
          />
          {#if tick.label !== null}
            <text x={left - 11} y={y + 3.5} text-anchor="end" stroke="none">{tick.label}</text>
          {/if}
        {/each}
        <g
          transform="translate({left - 56} {midY}) rotate(-90)"
          class="font-sans font-medium"
          font-size="11"
          stroke="none"
        >
          <text text-anchor="middle" opacity="0.7">Z [{leftTicks.unit}]</text>
        </g>
      </g>
    {/if}

    <!-- Bottom edge: relative ΔY (0 at center, follows Voxel theme accent colorscheme) -->
    <g class="fill-accent-fg stroke-accent-fg">
      {#each bottomTicks.ticks as tick (`b-${tick.frac}-${tick.valueUm}`)}
        {@const x = left + tick.frac * drawW}
        <line
          x1={x}
          y1={bottom}
          x2={x}
          y2={bottom + TICK_LEN[tick.tier]}
          stroke-width={tick.tier === 'major' ? 1.2 : 1}
          stroke-opacity={TICK_OPACITY[tick.tier]}
        />
        {#if tick.label !== null}
          <text {x} y={bottom + 19} text-anchor="middle" stroke="none">{tick.label}</text>
        {/if}
      {/each}
      <g class="font-sans font-medium" font-size="11" stroke="none">
        <text x={midX} y={bottom + 34} text-anchor="middle" opacity="0.8">ΔY [{bottomTicks.unit}]</text>
      </g>
    </g>

    <!-- Right edge: relative ΔZ (0 at center, follows Voxel theme accent colorscheme) -->
    <g class="fill-accent-fg stroke-accent-fg">
      {#each rightTicks.ticks as tick (`r-${tick.frac}-${tick.valueUm}`)}
        {@const y = top + tick.frac * drawH}
        <line
          x1={right}
          y1={y}
          x2={right + TICK_LEN[tick.tier]}
          y2={y}
          stroke-width={tick.tier === 'major' ? 1.2 : 1}
          stroke-opacity={TICK_OPACITY[tick.tier]}
        />
        {#if tick.label !== null}
          <text x={right + 11} y={y + 3.5} text-anchor="start" stroke="none">{tick.label}</text>
        {/if}
      {/each}
      <g
        transform="translate({right + 56} {midY}) rotate(90)"
        class="font-sans font-medium"
        font-size="11"
        stroke="none"
      >
        <text text-anchor="middle" opacity="0.8">ΔZ [{rightTicks.unit}]</text>
      </g>
    </g>
  </svg>
{/if}
