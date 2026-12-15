<script lang="ts">
  import { getLiveView } from '$lib/context.svelte';
  import { Button, NumberBox } from '@voxel/kit';
  import { Pin } from '@voxel/kit/icons';

  import ChannelDisplayMenu from './ChannelDisplayMenu.svelte';
  import LevelsPlot from './LevelsPlot.svelte';

  /** 1 camera's card on the image: its levels plot, and its display menu under its name. Double-click to pin/expand. */
  let { camera }: { camera: string } = $props();
  const liveView = getLiveView();

  const channel = $derived(liveView.channel(camera));
  const name = $derived(channel);
  const autoLeveled = $derived(liveView.autoLeveled(camera));
  const range = $derived(liveView.window(camera));
  const max = $derived(liveView.cameras.get(camera)?.maxValue ?? 65535);
  let pinned = $state(false);
</script>

<div
  role="group"
  aria-label="{name} histogram"
  ondblclick={() => (pinned = !pinned)}
  title={pinned ? 'Double-click to unpin histogram' : 'Double-click to pin & expand histogram'}
  class={[
    'card min-w-0 rounded-[2px] bg-image-card px-1.5 pt-1.5 pb-1 transition-all',
    pinned && 'pinned !w-64',
    !liveView.inPreview(camera) && 'off'
  ]}
>
  <div class="mb-1 flex items-center gap-1">
    {#if liveView.profileId}
      <ChannelDisplayMenu
        profileId={liveView.profileId}
        {channel}
        {camera}
        label="{name}, {camera}"
        side="top"
        triggerClass="name flex min-w-0 flex-1 cursor-pointer items-center px-0.5 text-left text-on-image-muted transition-colors hover:text-on-image aria-expanded:text-on-image"
      >
        <span class="truncate" title={camera}>{name}</span>
      </ChannelDisplayMenu>
    {/if}
    {#if pinned}
      <button
        type="button"
        onclick={() => (pinned = false)}
        title="Unpin histogram"
        aria-label="Unpin histogram"
        class="grid size-4 shrink-0 place-items-center rounded-xs text-on-image-muted hover:text-on-image"
      >
        <Pin class="size-3" />
      </button>
    {/if}
  </div>
  <div style:--plot-h={pinned ? '56px' : undefined}>
    <LevelsPlot {camera} />
  </div>
  {#if pinned}
    <div class="mt-1.5 flex items-center gap-1.5">
      <NumberBox
        size="sm"
        aria-label="Black point"
        value={range[0]}
        min={0}
        max={range[1]}
        step={10}
        decimals={0}
        class="min-w-0 flex-1 bg-raised text-xs"
        onChange={(v) => liveView.setWindow(camera, [v, range[1]])}
      />
      <NumberBox
        size="sm"
        aria-label="White point"
        value={range[1]}
        min={range[0]}
        {max}
        step={10}
        decimals={0}
        class="min-w-0 flex-1 bg-raised text-xs"
        onChange={(v) => liveView.setWindow(camera, [range[0], v])}
      />
      <Button
        variant="quiet"
        size="sm"
        class="h-6 px-1.5 text-xs"
        disabled={autoLeveled}
        onclick={() => liveView.setWindow(camera, undefined)}
      >
        Auto
      </Button>
    </div>
  {/if}
</div>

<style>
  .card {
    box-shadow: inset 0 0 0 1px #ffffff26;
    font-size: 0.8125rem;
  }
  .off :global(.name) {
    color: #f2f2f259;
  }
</style>
