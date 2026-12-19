<script lang="ts">
  import { Group, Line, Text } from 'svelte-konva';

  import { getStageContext } from './context';
  import { screenTransform, worldTransform } from './geometry';

  const CM_UM = 10_000;
  const context = getStageContext();

  const xTicks = $derived.by(() => {
    const start = Math.ceil(context.bounds.minX / CM_UM) * CM_UM;
    const ticks: number[] = [];
    for (let x = start; x <= context.bounds.maxX; x += CM_UM) ticks.push(x);
    return ticks;
  });

  const yTicks = $derived.by(() => {
    const start = Math.ceil(context.bounds.minY / CM_UM) * CM_UM;
    const ticks: number[] = [];
    for (let y = start; y <= context.bounds.maxY; y += CM_UM) ticks.push(y);
    return ticks;
  });
</script>

<Group {...worldTransform(context.view.scale, context.orientation)} listening={false}>
  {#each xTicks as x (x)}
    <Line
      points={[x, context.bounds.minY, x, context.bounds.maxY]}
      stroke="rgba(148, 163, 184, 0.28)"
      strokeWidth={1}
      strokeScaleEnabled={false}
      listening={false}
    />
  {/each}
  {#each yTicks as y (y)}
    <Line
      points={[context.bounds.minX, y, context.bounds.maxX, y]}
      stroke="rgba(148, 163, 184, 0.28)"
      strokeWidth={1}
      strokeScaleEnabled={false}
      listening={false}
    />
  {/each}
</Group>

<Group listening={false}>
  {#each xTicks as x (x)}
    {@const p = context.project({ x, y: context.bounds.minY })}
    {@const label = `${(x / CM_UM).toFixed(0)} cm`}
    <Text
      {...screenTransform({ x: p.x + 3, y: Math.max(4, p.y - 14), scale: context.view.scale })}
      text={label}
      fontSize={10}
      fontFamily="ui-monospace, monospace"
      fill="rgba(148, 163, 184, 0.85)"
      listening={false}
    />
  {/each}
  {#each yTicks as y (y)}
    {@const p = context.project({ x: context.bounds.minX, y })}
    {@const label = `${(y / CM_UM).toFixed(0)} cm`}
    <Text
      {...screenTransform({ x: Math.max(4, p.x + 4), y: p.y + 3, scale: context.view.scale })}
      text={label}
      fontSize={10}
      fontFamily="ui-monospace, monospace"
      fill="rgba(148, 163, 184, 0.85)"
      listening={false}
    />
  {/each}
</Group>
