<script lang="ts">
  import { prefs } from '$lib/core/prefs';
  import { ChevronDown } from '@voxel/kit/icons';

  import PreviewChannelPrefs from './PreviewChannelPrefs.svelte';
  import type { PreviewSession } from './session.svelte';

  interface Props {
    previewer: PreviewSession;
  }

  let { previewer }: Props = $props();

  const DEFAULT_WIDTH = 288;
  const DEFAULT_HEIGHT = 52;
  const MIN_WIDTH = 232;
  const MAX_WIDTH = 860;
  const MIN_HEIGHT = 36;
  const MAX_HEIGHT = 220;

  const channelsVisible = prefs.viewer.channelsVisible;
  const channelsWidth = prefs.viewer.channelsWidth;
  const histogramHeight = prefs.viewer.histogramHeight;
  const namedChannels = $derived(previewer.channels.filter((c) => c.name));

  let resizing = $state<'x' | 'y' | 'xy' | null>(null);
  let dragStartX = 0;
  let dragStartY = 0;
  let startWidth = DEFAULT_WIDTH;
  let startHeight = DEFAULT_HEIGHT;

  function startResize(e: PointerEvent, axis: 'x' | 'y' | 'xy'): void {
    e.preventDefault();
    e.stopPropagation();
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    resizing = axis;
    dragStartX = e.clientX;
    dragStartY = e.clientY;
    startWidth = channelsWidth.get();
    startHeight = histogramHeight.get();
  }

  function onResizeMove(e: PointerEvent): void {
    if (!resizing) return;
    if (resizing === 'x' || resizing === 'xy') {
      const maxW = Math.min(MAX_WIDTH, Math.max(MIN_WIDTH, Math.round(window.innerWidth * 0.72)));
      channelsWidth.set(Math.max(MIN_WIDTH, Math.min(maxW, Math.round(startWidth + (e.clientX - dragStartX)))));
    }
    if (resizing === 'y' || resizing === 'xy') {
      const n = Math.max(1, namedChannels.length);
      // Dragging the top edge upward (negative clientY delta) increases each histogram's height.
      const dy = (dragStartY - e.clientY) / n;
      histogramHeight.set(Math.max(MIN_HEIGHT, Math.min(MAX_HEIGHT, Math.round(startHeight + dy))));
    }
  }

  function onResizeUp(e: PointerEvent): void {
    if (!resizing) return;
    (e.currentTarget as HTMLElement).releasePointerCapture(e.pointerId);
    resizing = null;
  }

  function resetSize(): void {
    channelsWidth.set(DEFAULT_WIDTH);
    histogramHeight.set(DEFAULT_HEIGHT);
  }
</script>

<div
  class="pointer-events-auto relative flex flex-col overflow-hidden frame-overlay"
  style:width="{channelsWidth.get()}px"
  style:max-width="calc(100vw - 2rem)"
>
  {#if channelsVisible.get()}
    <!-- Top edge resize handle (vertical histogram height stretch) -->
    <div
      role="separator"
      aria-orientation="horizontal"
      aria-label="Resize histogram height"
      class="absolute inset-x-0 top-0 z-20 h-1.5 cursor-ns-resize transition-colors hover:bg-focus/30"
      title="Drag to stretch histogram height (double-click to reset)"
      onpointerdown={(e) => startResize(e, 'y')}
      onpointermove={onResizeMove}
      onpointerup={onResizeUp}
      ondblclick={resetSize}
    ></div>

    <!-- Right edge resize handle (horizontal width stretch) -->
    <div
      role="separator"
      aria-orientation="vertical"
      aria-label="Resize histogram width"
      class="absolute inset-y-0 right-0 z-20 w-1.5 cursor-ew-resize transition-colors hover:bg-focus/30"
      title="Drag to stretch histogram width (double-click to reset)"
      onpointerdown={(e) => startResize(e, 'x')}
      onpointermove={onResizeMove}
      onpointerup={onResizeUp}
      ondblclick={resetSize}
    ></div>

    <!-- Top-right corner resize grip (diagonal width + height stretch) -->
    <div
      role="separator"
      aria-label="Resize histogram box"
      class="absolute top-0 right-0 z-30 flex size-3.5 cursor-nesw-resize items-start justify-end p-0.5 text-fg-muted/60 transition-colors hover:text-fg"
      title="Drag to resize histogram box (double-click to reset)"
      onpointerdown={(e) => startResize(e, 'xy')}
      onpointermove={onResizeMove}
      onpointerup={onResizeUp}
      ondblclick={resetSize}
    >
      <svg width="8" height="8" viewBox="0 0 8 8" aria-hidden="true">
        <path d="M1 1 H7 V7 M4 1 V4 H7" fill="none" stroke="currentColor" stroke-width="1.2" />
      </svg>
    </div>

    <div class="divide-y divide-line-faint border-b border-line-muted">
      {#each namedChannels as channel (channel.idx)}
        <div class="px-2.5 py-2">
          <PreviewChannelPrefs {previewer} {channel} histogramHeight={histogramHeight.get()} />
        </div>
      {/each}
    </div>
  {/if}

  <div class="flex items-center gap-2 px-2.5 py-1">
    <span class="flex-1 text-sm text-fg-muted">
      {namedChannels.length}
      {namedChannels.length === 1 ? 'channel' : 'channels'}
    </span>
    <button
      type="button"
      onclick={() => channelsVisible.set(!channelsVisible.get())}
      class="flex h-6 w-4 shrink-0 cursor-pointer items-center justify-center rounded text-fg-muted transition-colors hover:bg-element-hover hover:text-fg"
      aria-expanded={channelsVisible.get()}
      aria-label={channelsVisible.get() ? 'Hide channels' : 'Show channels'}
      title={channelsVisible.get() ? 'Hide channels' : 'Show channels'}
    >
      <ChevronDown width="14" height="14" class="transition-transform {channelsVisible.get() ? '' : 'rotate-180'}" />
    </button>
  </div>
</div>
