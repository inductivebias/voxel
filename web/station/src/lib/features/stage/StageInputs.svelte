<script lang="ts">
  import type { JogSpeed } from '$lib/core/gamepad';
  import type { SpecimenAxis } from '$lib/core/types';
  import type { UnitSteps } from '$lib/features/run/StageNumericField.svelte';
  import { NumberBox } from '@voxel/kit';
  import { Gamepad, Square } from '@voxel/kit/icons';

  interface JogControls {
    available: boolean;
    armed: boolean;
    driving: boolean;
    padName: string | null;
    speed: JogSpeed;
    speedLabel: string;
    onToggle: () => void;
    onCycleSpeed: () => void;
  }

  interface Props {
    /** The strip's axis: its box starts at the strip's edge and takes the strip's letter. */
    third: SpecimenAxis;
    /** The map's 2 axes, each with its letter beside its box. */
    plane: [SpecimenAxis, SpecimenAxis];
    position: Partial<Record<SpecimenAxis, number>>;
    unit: UnitSteps;
    /** Room to leave at the right, in px, for the scale bar. */
    right: number;
    disabled?: boolean;
    moving?: boolean;
    jog?: JogControls;
    onmove?: (axis: SpecimenAxis, value: number) => void;
    onhalt?: () => void;
  }

  let { third, plane, position, unit, right, disabled = false, moving = false, jog, onmove, onhalt }: Props = $props();

  const SPEED_TONE: Record<JogSpeed, string> = {
    slow: 'border-success-fg/70 bg-success-fg/15 text-success-fg',
    med: 'border-warning-fg/70 bg-warning-fg/15 text-warning-fg',
    fast: 'border-danger-fg/70 bg-danger-fg/15 text-danger-fg'
  };

  const SPEED_DOT: Record<JogSpeed, string> = {
    slow: 'bg-success-fg',
    med: 'bg-warning-fg',
    fast: 'bg-danger-fg'
  };

  const BOX = 'pointer-events-auto w-[6.2rem] flex-none bg-raised text-sm hover:bg-raised';
</script>

{#snippet field(axis: SpecimenAxis, edge: boolean)}
  <NumberBox
    size="sm"
    class={[BOX, edge && 'rounded-l-none'].filter(Boolean).join(' ')}
    value={position[axis]}
    step={unit.step * unit.scale}
    bigStep={unit.bigStep * unit.scale}
    displayScale={unit.scale}
    decimals={unit.decimals}
    align="right"
    aria-label="{axis.toUpperCase()} position, {unit.label}"
    disabled={disabled || position[axis] === undefined}
    onChange={(value) => onmove?.(axis, value)}
  />
{/snippet}

<section
  aria-label="Stage position"
  class="pointer-events-none absolute bottom-4 left-0 z-10 flex items-end gap-2"
  style:right="{right}px"
>
  {@render field(third, true)}
  <span class="flex min-w-0 flex-auto flex-wrap-reverse gap-2">
    {#each plane as axis (axis)}
      <span class="flex flex-none items-center gap-2">
        <span class="ml-1.5 flex-none font-mono text-sm font-medium" style:color="var(--axis-{axis})">
          {axis.toUpperCase()}
        </span>
        {@render field(axis, false)}
      </span>
    {/each}
    {#if onhalt}
      <button
        type="button"
        disabled={!moving}
        onclick={onhalt}
        title="Stop stage motion"
        class={[
          'pointer-events-auto flex h-7 flex-none items-center gap-1 rounded-sm border px-2 text-xs font-medium transition-colors disabled:pointer-events-none disabled:opacity-45',
          moving
            ? 'border-danger-fg/70 bg-danger-fg/15 text-danger-fg hover:bg-danger-fg/25'
            : 'border-control-line bg-raised text-fg-muted'
        ].join(' ')}
      >
        <Square class="size-3 fill-current" />
        <span>Stop</span>
      </button>
    {/if}
    {#if jog?.available}
      <div class="pointer-events-auto flex flex-none items-center">
        <button
          type="button"
          {disabled}
          onclick={jog.onToggle}
          aria-pressed={jog.armed}
          title={jog.padName
            ? `${jog.padName} — Left stick: ${plane[0].toUpperCase()}/${plane[1].toUpperCase()} · Right stick: ${third.toUpperCase()} · LB: arm · RB: speed · B: halt`
            : `Gamepad jog (${jog.speedLabel}) — LB or click: arm · RB: speed · B: halt`}
          class={[
            'flex h-7 items-center gap-1.5 rounded-l-sm border px-2 text-xs font-medium transition-colors disabled:pointer-events-none disabled:opacity-45',
            jog.armed
              ? SPEED_TONE[jog.speed]
              : 'border-control-line bg-raised text-fg-muted hover:border-control-line-hover hover:text-fg'
          ].join(' ')}
        >
          <Gamepad class={['size-3.5', !jog.padName && 'opacity-50'].filter(Boolean).join(' ')} />
          <span>{jog.armed ? 'Jog ON' : 'Jog OFF'}</span>
          <span
            class={[
              'size-2 rounded-full',
              jog.driving
                ? ['animate-pulse', SPEED_DOT[jog.speed]].join(' ')
                : jog.armed
                  ? SPEED_DOT[jog.speed]
                  : 'bg-fg-muted/40'
            ].join(' ')}
            aria-hidden="true"
          ></span>
        </button>
        <button
          type="button"
          {disabled}
          onclick={jog.onCycleSpeed}
          title="Cycle jog speed (Slow / Med / Fast)"
          class={[
            'flex h-7 items-center rounded-r-sm border border-l-0 px-2 text-xs font-medium transition-colors disabled:pointer-events-none disabled:opacity-45',
            jog.armed
              ? SPEED_TONE[jog.speed]
              : 'border-control-line bg-raised text-fg-muted hover:border-control-line-hover hover:text-fg'
          ].join(' ')}
        >
          {jog.speedLabel}
        </button>
      </div>
    {/if}
  </span>
</section>
