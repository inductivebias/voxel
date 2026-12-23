<script lang="ts">
  import { Circle, Group, Rect } from 'svelte-konva';

  import { getStageContext } from './context';
  import { type Bounds, type Point, unproject, worldTransform } from './geometry';

  export interface RoiStrip {
    x_start: number;
    x_end: number;
    y: number;
    z: number;
  }

  export interface MaskEdit {
    x: number;
    y: number;
    r: number;
    mode: 'add' | 'erase';
  }

  let {
    strips,
    bounds,
    yFovUm = 624,
    visible = true,
    brushMode = null,
    brushRadiusUm = 2000,
    edits = $bindable<MaskEdit[]>([]),
    onStrokeEnd
  }: {
    strips: RoiStrip[];
    bounds: Bounds;
    yFovUm?: number;
    visible?: boolean;
    brushMode?: 'add' | 'erase' | null;
    brushRadiusUm?: number;
    edits?: MaskEdit[];
    onStrokeEnd?: () => void;
  } = $props();

  const context = getStageContext();
  let painting = $state(false);
  let cursorPt = $state<Point | null>(null);
  let lastPaintPt: Point | null = null;
  let prevDraggable: boolean | null = null;

  const uniqueStrips = $derived.by(() => {
    const seen = new Set<string>();
    const out: RoiStrip[] = [];
    for (const s of strips) {
      const key = `${s.y}:${s.x_start}:${s.x_end}`;
      if (seen.has(key)) continue;
      seen.add(key);
      out.push(s);
    }
    return out;
  });

  function stagePoint(evt: { evt: PointerEvent; target: { getStage: () => any } }): Point | null {
    const stage = evt.target.getStage();
    const content = stage?.content as HTMLElement | undefined;
    if (!content) return null;
    const rect = content.getBoundingClientRect();
    return unproject(
      { x: evt.evt.clientX - rect.left, y: evt.evt.clientY - rect.top },
      context.view,
      context.orientation
    );
  }

  function addSample(pt: Point) {
    if (!brushMode) return;
    if (lastPaintPt) {
      const dist = Math.hypot(pt.x - lastPaintPt.x, pt.y - lastPaintPt.y);
      if (dist < brushRadiusUm * 0.35) return;
    }
    lastPaintPt = pt;
    edits = [...edits, { x: pt.x, y: pt.y, r: brushRadiusUm, mode: brushMode }];
  }

  function endPaint(evt: { target: { getStage: () => any } }) {
    if (!painting) return;
    painting = false;
    lastPaintPt = null;
    if (prevDraggable !== null) {
      evt.target.getStage()?.draggable(prevDraggable);
      prevDraggable = null;
    }
    onStrokeEnd?.();
  }
</script>

<Group {...worldTransform(context.view.scale, context.orientation)} listening={brushMode !== null}>
  {#if visible && uniqueStrips.length > 0}
    <Group listening={false}>
      {#each uniqueStrips as strip (`${strip.y}-${strip.x_start}-${strip.x_end}`)}
        {@const minX = Math.min(strip.x_start, strip.x_end)}
        {@const width = Math.abs(strip.x_end - strip.x_start)}
        <Rect
          x={minX}
          y={strip.y - yFovUm / 2}
          {width}
          height={yFovUm}
          fill="rgba(16, 185, 129, 0.14)"
          stroke="rgba(52, 211, 153, 0.75)"
          strokeWidth={1}
          strokeScaleEnabled={false}
        />
      {/each}
    </Group>
  {/if}

  {#if painting && edits.length > 0}
    <Group listening={false}>
      {#each edits as ed, i (i)}
        <Circle
          x={ed.x}
          y={ed.y}
          radius={ed.r}
          fill={ed.mode === 'add' ? 'rgba(52, 211, 153, 0.28)' : 'rgba(244, 63, 94, 0.28)'}
        />
      {/each}
    </Group>
  {/if}

  {#if brushMode && cursorPt}
    <Circle
      x={cursorPt.x}
      y={cursorPt.y}
      radius={brushRadiusUm}
      stroke={brushMode === 'add' ? '#34d399' : '#f43f5e'}
      fill={brushMode === 'add' ? 'rgba(52, 211, 153, 0.12)' : 'rgba(244, 63, 94, 0.12)'}
      strokeWidth={1.5}
      strokeScaleEnabled={false}
      listening={false}
    />
  {/if}

  {#if brushMode}
    <Rect
      x={bounds.minX}
      y={bounds.minY}
      width={bounds.maxX - bounds.minX}
      height={bounds.maxY - bounds.minY}
      fill="rgba(0,0,0,0)"
      onpointerdown={(e) => {
        if (e.evt.button !== 0) return;
        e.cancelBubble = true;
        const stage = e.target.getStage();
        if (stage && prevDraggable === null) {
          prevDraggable = Boolean(stage.draggable());
          stage.draggable(false);
        }
        painting = true;
        lastPaintPt = null;
        const pt = stagePoint(e);
        if (pt) {
          cursorPt = pt;
          addSample(pt);
        }
      }}
      onpointermove={(e) => {
        const pt = stagePoint(e);
        if (!pt) return;
        cursorPt = pt;
        if (painting) addSample(pt);
      }}
      onpointerup={(e) => endPaint(e)}
      onpointerleave={(e) => {
        cursorPt = null;
        endPaint(e);
      }}
    />
  {/if}
</Group>
