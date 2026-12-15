<script lang="ts">
  import type { SpecimenAxis } from '$lib/core/types';
  import type { UnitSteps } from '$lib/features/run/StageNumericField.svelte';
  import { NumberBox } from '@voxel/kit';
  import { Gamepad } from '@voxel/kit/icons';

  interface JogControls {
    available: boolean;
    armed: boolean;
    driving: boolean;
    padName: string | null;
    speedLabel: string;
    onToggle: () => void;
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
    jog?: JogControls;
    onmove?: (axis: SpecimenAxis, value: number) => void;
  }

  let { third, plane, position, unit, right, disabled = false, jog, onmove }: Props = $props();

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
    {#if jog?.available}
      <button
        type="button"
        {disabled}
        onclick={jog.onToggle}
        aria-pressed={jog.armed}
        title={jog.padName
          ? `${jog.padName} — Left stick: ${plane[0].toUpperCase()}/${plane[1].toUpperCase()} · Right stick: ${third.toUpperCase()} · LB: arm · RB: speed · B: halt`
          : `Gamepad jog (LB: arm · RB: speed · B: halt)`}
        class={[
          'pointer-events-auto flex h-7 flex-none items-center gap-1.5 rounded-sm border px-2 text-xs font-medium transition-colors disabled:pointer-events-none disabled:opacity-45',
          jog.driving
            ? 'border-accent bg-accent/20 text-accent-fg'
            : jog.armed
              ? 'border-line-selected bg-raised text-fg'
              : 'border-control-line bg-raised text-fg-muted hover:border-control-line-hover hover:text-fg'
        ].join(' ')}
      >
        <Gamepad class="size-3.5" />
        <span>{jog.armed ? `Jog · ${jog.speedLabel}` : 'Jog OFF'}</span>
      </button>
    {/if}
  </span>
</section>
