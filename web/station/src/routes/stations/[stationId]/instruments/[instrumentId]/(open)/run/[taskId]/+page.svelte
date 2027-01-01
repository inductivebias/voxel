<script lang="ts">
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import { getPageInstrument } from '$lib/context.svelte';
  import {
    convexHull,
    type EditContext,
    type IterationOrder,
    type LineScan,
    type Point2D,
    pointBounds,
    resizePointsToBounds,
    type TaskPatch,
    type TileOrder,
    type XYMode
  } from '$lib/core/model';
  import {
    buildCalibrationStrips,
    calibrationOffsets,
    effectiveScanMode,
    effectiveSensorPixelSizeUm,
    forcedFreeRunCameras,
    type FreeRunTiming,
    freeRunTiming,
    recommendedFreeRunDwellMs,
    roundScanEnd,
    scanTimingWarnings,
    taskKindLabel
  } from '$lib/core/model/planning';
  import { prefs } from '$lib/core/prefs';
  import { getSpatialUnit } from '$lib/core/spatial-units';
  import FieldRow from '$lib/features/run/FieldRow.svelte';
  import StageNumericField from '$lib/features/run/StageNumericField.svelte';
  import PageHeader from '$lib/shell/PageHeader.svelte';
  import {
    Button,
    buttonVariants,
    Checkbox,
    Dialog,
    DropdownMenu,
    NumberBox,
    NumberInput,
    Section,
    Select,
    SpinBox
  } from '@voxel/kit';
  import { reportFailure } from '@voxel/kit/failures';
  import { displayName } from '@voxel/kit/format';
  import { Crosshair, GripVertical, Link, Plus, Trash, TriangleAlert, Unlink, X } from '@voxel/kit/icons';
  import * as Sortable from '@voxel/kit/sortable';

  import OutputProcessingControls from '../../../OutputProcessingControls.svelte';

  const selected = getPageInstrument();
  const routeParams = $derived(selected.params);
  const instrument = $derived(selected.open);
  const taskId = $derived(page.params.taskId ?? '');
  const taskIndex = $derived(instrument?.plan.findIndex((candidate) => candidate.id === taskId) ?? -1);
  const task = $derived(taskIndex < 0 ? undefined : instrument?.plan[taskIndex]);
  const volumeRows = $derived(
    (instrument?.plannedVolumes ?? []).flatMap((volume, index) => (volume.task === taskId ? [{ volume, index }] : []))
  );
  const positionCount = $derived(new Set(volumeRows.map(({ volume }) => `${volume.x}\0${volume.y}`)).size);
  const layoutPoints = $derived(task?.xy.points ?? []);
  const sortablePoints = $derived(layoutPoints.map((point) => ({ key: `${point.x}\0${point.y}`, point })));
  const bounds = $derived(layoutPoints.length ? pointBounds(layoutPoints) : null);
  const currentPosition = $derived.by(() => {
    const x = instrument?.stage.x.position?.value;
    const y = instrument?.stage.y.position?.value;
    return x == null || y == null || !Number.isFinite(x) || !Number.isFinite(y) ? null : { x, y };
  });
  const canAddPoint = $derived(
    !!currentPosition &&
      !!task &&
      !layoutPoints.some((point) => point.x === currentPosition.x && point.y === currentPosition.y)
  );
  const canUseBoundingBox = $derived(
    new Set(layoutPoints.map(({ x }) => x)).size >= 2 && new Set(layoutPoints.map(({ y }) => y)).size >= 2
  );
  const canUseConvexHull = $derived(layoutPoints.length >= 3 && convexHull(layoutPoints).length >= 3);
  const XY_MODE_LABELS: Record<XYMode, string> = {
    explicit_points: 'Explicit points',
    bounding_box: 'Bounding box',
    convex_hull: 'Convex hull'
  };
  const xyModes = $derived<XYMode[]>([
    'explicit_points',
    ...(canUseBoundingBox ? ['bounding_box' as const] : []),
    ...(canUseConvexHull ? ['convex_hull' as const] : [])
  ]);
  const availableProfiles = $derived(
    Object.keys(instrument?.imaging.profiles ?? {}).filter((profileId) => !task?.profiles.includes(profileId))
  );
  const unit = $derived(getSpatialUnit(prefs.spatialUnit.get()));
  const coordinateFormat = new Intl.NumberFormat(undefined, {
    minimumSignificantDigits: 5,
    maximumSignificantDigits: 5,
    useGrouping: false
  });
  const planHref = $derived(resolve('/stations/[stationId]/instruments/[instrumentId]', routeParams));
  const disabled = $derived(!instrument || instrument.busy);

  const TRAVERSAL_LABELS: Record<TileOrder, string> = {
    sweep_row: 'Sweep rows',
    sweep_column: 'Sweep columns',
    snake_row: 'Snake rows',
    snake_column: 'Snake columns',
    nearest_neighbor: 'Nearest neighbor',
    optimized: 'Optimized',
    custom: 'As defined'
  };
  const ITERATION_LABELS: Record<IterationOrder, string> = {
    position_major: 'Position first',
    profile_major: 'Profile first'
  };
  const TRAVERSALS = Object.keys(TRAVERSAL_LABELS) as TileOrder[];
  const ITERATIONS = Object.keys(ITERATION_LABELS) as IterationOrder[];

  let deleteDialogOpen = $state(false);
  let overlapLink = $state<{ task: string; linked: boolean } | null>(null);
  const overlapLinked = $derived.by(() => {
    if (!task) return false;
    return overlapLink?.task === task.id ? overlapLink.linked : task.xy.overlap.x === task.xy.overlap.y;
  });

  function patchTask(patch: TaskPatch, context: EditContext = {}): void {
    if (!instrument || !task || disabled) return;
    reportFailure(instrument.updateTask(task.id, patch, context));
  }

  const isCalibration = $derived(task?.kind === 'stage_camera_calibration');
  const calOffsets = $derived(isCalibration ? calibrationOffsets(task?.scan?.strips) : null);
  const canCenterCalibration = $derived(
    isCalibration &&
      !!task?.scan &&
      !!currentPosition &&
      instrument?.stage.z.position?.value != null &&
      Number.isFinite(instrument.stage.z.position.value)
  );

  function centerCalibrationOnStage(): void {
    const z = instrument?.stage.z.position?.value;
    if (!task?.scan || !isCalibration || !currentPosition || z == null || !Number.isFinite(z)) return;
    const length = Math.max(task.scan.spacing, task.scan.end - task.scan.start);
    const start = currentPosition.x - length / 2;
    const end = roundScanEnd(start, start + length, task.scan.spacing);
    const strips = buildCalibrationStrips(
      { xStart: start, xEnd: end, y: currentPosition.y, z },
      calibrationOffsets(task.scan.strips)
    );
    patchTask({
      xy: { ...task.xy, points: [{ x: currentPosition.x, y: currentPosition.y }] },
      z: { type: 'fixed', start: z, end: z },
      scan: { ...task.scan, start, end, strips }
    });
  }

  function updateScan(patch: Partial<LineScan>, context: EditContext = {}): void {
    if (!task?.scan) return;
    const scan = { ...task.scan, ...patch };
    if (scan.overview && 'overview_pixel_x_um' in patch && patch.overview_pixel_x_um != null) {
      scan.spacing = patch.overview_pixel_x_um;
    }
    if ('start' in patch || 'end' in patch || 'spacing' in patch || (scan.overview && 'overview_pixel_x_um' in patch)) {
      scan.end = roundScanEnd(scan.start, scan.end, scan.spacing);
      if (isCalibration) {
        scan.strips = buildCalibrationStrips(
          { xStart: scan.start, xEnd: scan.end, y: task.xy.points[0].y, z: task.z.start },
          calibrationOffsets(task.scan.strips)
        );
      } else if ('spacing' in patch && scan.strips?.length) {
        scan.strips = scan.strips.map((s) => ({
          ...s,
          x_end: roundScanEnd(s.x_start, s.x_end, scan.spacing)
        }));
      }
    }
    patchTask({ scan }, context);
  }

  function updateCalibrationOffset(axis: 'x' | 'y' | 'z', value: number, context: EditContext = {}): void {
    if (!task?.scan || !isCalibration) return;
    const next = { ...calibrationOffsets(task.scan.strips), [axis]: value };
    const strips = buildCalibrationStrips(
      { xStart: task.scan.start, xEnd: task.scan.end, y: task.xy.points[0].y, z: task.z.start },
      next
    );
    patchTask({ scan: { ...task.scan, strips } }, context);
  }

  function updateRows(patch: Partial<NonNullable<LineScan['y_stack']>>, context: EditContext = {}): void {
    if (task?.scan?.y_stack) updateScan({ y_stack: { ...task.scan.y_stack, ...patch } }, context);
  }

  function updatePlanes(patch: Partial<NonNullable<LineScan['z_stack']>>, context: EditContext = {}): void {
    if (!task?.scan?.z_stack) return;
    const planes = { ...task.scan.z_stack, ...patch };
    patchTask(
      { scan: { ...task.scan, z_stack: planes }, z: { type: 'fixed', start: planes.start, end: planes.start } },
      context
    );
  }

  const cameraIds = $derived(instrument ? Object.keys(instrument.hal.detection) : []);
  /** Effective per-task clocking mode (per-task override, else instrument default). */
  const scanMode = $derived(effectiveScanMode(task?.scan, instrument?.hal.continuous_scan));
  const freeRun = $derived(scanMode === 'free_run');
  const taskForcedFreeRunCams = $derived.by(() => {
    if (!instrument || !task) return [];
    const ids = [
      ...new Set(
        task.profiles.flatMap((pid) =>
          (instrument.imaging.profiles[pid]?.channels ?? [])
            .map((cid) => instrument.imaging.channels[cid]?.detection)
            .filter((id): id is string => Boolean(id))
        )
      )
    ];
    return forcedFreeRunCameras(instrument.hal, ids);
  });

  function updateScanMode(mode: 'free_run' | 'triggered'): void {
    if (!task?.scan || !instrument) return;
    const patch: Partial<LineScan> = { mode };
    if (mode === 'free_run' && task.scan.dwell_time_ms == null) {
      const wiring = instrument.hal.continuous_scan;
      const cameras = task.profiles.flatMap((profileId) => {
        const profile = instrument.imaging.profiles[profileId];
        return profileCameraIds(profileId).map((id) => {
          const propExp = profile?.props[id]?.exposure_time_ms;
          const liveExp = instrument.devices.get(id)?.getProp('exposure_time_ms')?.value;
          return {
            rateLimitHz: cameraRateLimit(profileId, id),
            exposureMs: typeof propExp === 'number' ? propExp : typeof liveExp === 'number' ? liveExp : null
          };
        });
      });
      const scanInfo = instrument.stage[task.scan.axis]?.getProp('continuous_scan_info')?.value as
        | { max_speed?: number }
        | undefined;
      patch.dwell_time_ms = recommendedFreeRunDwellMs(cameras, wiring?.speed_tolerance ?? 0.05, {
        spacingUm: task.scan.spacing,
        maxSpeedUmS: scanInfo?.max_speed
      });
    }
    updateScan(patch);
  }

  /** Live sample-space output pixel sampling (Y, Z in µm/px) derived from camera optics and binning. */
  function derivedCameraSampling(cameraId: string): { y: number; z: number; tooltip: string } | null {
    if (!instrument) return null;
    const camera = instrument.cameras.get(cameraId);
    const det = instrument.hal.detection[cameraId];
    const px = camera?.pixelSizeUm;
    const basePx = effectiveSensorPixelSizeUm(det, px);
    if (!det || !basePx) return null;

    const firstProfile = task?.profiles[0] ? instrument.imaging.profiles[task.profiles[0]] : undefined;
    const saved = firstProfile?.props[cameraId];
    const positiveNum = (v: unknown): number | null =>
      typeof v === 'number' && Number.isFinite(v) && v >= 1 ? v : null;

    const binning = positiveNum(camera?.binning?.value) ?? positiveNum(saved?.binning) ?? 1;
    const gpuBinX = positiveNum(camera?.getProp('gpu_bin_x')?.value) ?? positiveNum(saved?.gpu_bin_x) ?? 1;
    const gpuBinY = positiveNum(camera?.getProp('gpu_bin_y')?.value) ?? positiveNum(saved?.gpu_bin_y) ?? 1;

    const rawY = basePx.x * binning * gpuBinX;
    const rawZ = basePx.y * binning * gpuBinY;
    const quarterTurns = ((Math.round((det.rotation_deg ?? 0) / 90) % 2) + 2) % 2;
    const y = quarterTurns === 1 ? rawZ : rawY;
    const z = quarterTurns === 1 ? rawY : rawZ;

    const sourceDetail =
      basePx.source === 'calibrated'
        ? `calibrated ${basePx.y.toFixed(4)}×${basePx.x.toFixed(4)} µm/px (${det.calibrated_pixel_size_um?.calibration_id ?? 'measured'})`
        : `${px && px.x === px.y ? `${px.x} µm` : `${px?.x}×${px?.y} µm`} ÷ ${det.magnification.toFixed(2)}×`;
    const binParts = [
      binning > 1 ? `bin ${binning}×` : null,
      gpuBinX > 1 || gpuBinY > 1 ? `GPU bin ${gpuBinY}×${gpuBinX}` : null
    ].filter(Boolean);
    const detail = [sourceDetail, ...binParts].join(', ');
    return { y, z, tooltip: `Set in the Cameras panel (${detail})` };
  }

  const sweepCount = $derived(
    task?.scan?.y_stack
      ? Math.floor((task.scan.y_stack.end - task.scan.y_stack.start) / task.scan.y_stack.step + 1e-9) + 1
      : 1
  );
  const planeCount = $derived(
    task?.scan?.z_stack
      ? Math.floor((task.scan.z_stack.end - task.scan.z_stack.start) / task.scan.z_stack.step + 1e-9) + 1
      : 1
  );
  const zChunkEdge = $derived(instrument ? Math.max(64, 1 << instrument.state.output.max_level) : 128);
  const suggestedDarkFrames = $derived(Math.max(256, zChunkEdge));
  const acquireDarkFrames = $derived(Boolean(task?.acquire_dark_frames));
  const darkFrameCount = $derived(task?.dark_frame_count ?? suggestedDarkFrames);
  const save2DImage = $derived(task?.save_2d_image ?? true);

  function setDarkFrameCount(count: number, context: EditContext = {}): void {
    patchTask({ dark_frame_count: Math.max(1, Math.min(4096, Math.round(count))) }, context);
  }

  function updateHold(axis: 'x' | 'y' | 'z', value: number, context: EditContext): void {
    if (!task) return;
    const patch: TaskPatch =
      axis === 'z'
        ? { z: { type: 'fixed', start: value, end: value } }
        : { xy: { ...task.xy, points: [{ ...task.xy.points[0], [axis]: value }] } };
    if (isCalibration && task.scan) {
      const origin = {
        xStart: task.scan.start,
        xEnd: task.scan.end,
        y: axis === 'y' ? value : task.xy.points[0].y,
        z: axis === 'z' ? value : task.z.start
      };
      patch.scan = { ...task.scan, strips: buildCalibrationStrips(origin, calibrationOffsets(task.scan.strips)) };
    }
    patchTask(patch, context);
  }

  function updateLayoutPoints(points: Point2D[], context: EditContext = {}): void {
    if (!task) return;
    patchTask({ xy: { ...task.xy, points } }, context);
  }

  function addPoint(): void {
    if (currentPosition && canAddPoint) updateLayoutPoints([...layoutPoints, currentPosition]);
  }

  function reorderLayoutPoints(items: { key: string; point: Point2D }[]): void {
    updateLayoutPoints(items.map(({ point }) => point));
  }

  function replaceLayoutPoint(index: number, point: Point2D, context?: EditContext): void {
    updateLayoutPoints(
      layoutPoints.map((currentPoint, pointIndex) => (pointIndex === index ? point : currentPoint)),
      context
    );
  }

  function updateLayoutPoint(index: number, axis: keyof Point2D, value: number, context: EditContext): void {
    const point = layoutPoints[index];
    if (!point || Object.is(point[axis], value)) return;
    replaceLayoutPoint(index, { ...point, [axis]: value }, context);
  }

  function canUseCurrentPoint(index: number): boolean {
    if (!currentPosition) return false;
    const point = layoutPoints[index];
    if (point?.x === currentPosition.x && point.y === currentPosition.y) return false;
    return !layoutPoints.some(
      (candidate, pointIndex) =>
        pointIndex !== index && candidate.x === currentPosition.x && candidate.y === currentPosition.y
    );
  }

  function useCurrentPoint(index: number): void {
    if (currentPosition && canUseCurrentPoint(index)) replaceLayoutPoint(index, { ...currentPosition });
  }

  function removeLayoutPoint(index: number): void {
    const minimum = task?.xy.mode === 'explicit_points' ? 1 : 3;
    if (layoutPoints.length <= minimum) return;
    updateLayoutPoints(layoutPoints.filter((_, pointIndex) => pointIndex !== index));
  }

  function setPointLayout(mode: XYMode): void {
    if (!task || disabled) return;
    if (mode === 'bounding_box' && !canUseBoundingBox) return;
    if (mode === 'convex_hull' && !canUseConvexHull) return;
    patchTask({ xy: { ...task.xy, mode } });
  }

  function updateBound(axis: keyof Point2D, edge: 'min' | 'max', value: number, context: EditContext): void {
    if (!task || !bounds || task.xy.mode !== 'bounding_box') return;
    const opposite =
      edge === 'min' ? (axis === 'x' ? bounds.maxX : bounds.maxY) : axis === 'x' ? bounds.minX : bounds.minY;
    if ((edge === 'min' && value >= opposite) || (edge === 'max' && value <= opposite)) return;
    const next = { ...bounds, [`${edge}${axis.toUpperCase()}`]: value };
    patchTask({ xy: { ...task.xy, points: resizePointsToBounds(task.xy.points, next) } }, context);
  }

  function updateOverlap(axis: keyof Point2D, value: number, context: EditContext): void {
    if (!task) return;
    const overlap = overlapLinked ? { x: value, y: value } : { ...task.xy.overlap, [axis]: value };
    patchTask({ xy: { ...task.xy, overlap } }, context);
  }

  function toggleOverlapLink(): void {
    if (!task) return;
    const linked = !overlapLinked;
    overlapLink = { task: task.id, linked };
    if (linked && task.xy.overlap.x !== task.xy.overlap.y) {
      patchTask({ xy: { ...task.xy, overlap: { x: task.xy.overlap.x, y: task.xy.overlap.x } } });
    }
  }

  function updateZ(field: 'start' | 'end', value: number, context: EditContext): void {
    if (!task) return;
    patchTask({ z: { ...task.z, [field]: value } }, context);
  }

  function toggleProfile(profileId: string, checked: boolean): void {
    if (!task) return;
    const profiles = checked
      ? [...new Set([...task.profiles, profileId])]
      : task.profiles.filter((candidate) => candidate !== profileId);
    if (profiles.length) patchTask({ profiles });
  }

  function reorderProfiles(profiles: string[]): void {
    patchTask({ profiles });
  }

  function profileCameraIds(profileId: string): string[] {
    const profile = instrument?.imaging.profiles[profileId];
    if (!instrument || !profile) return [];
    return [...new Set(profile.channels.map((id) => instrument.imaging.channels[id]?.detection).filter(Boolean))];
  }

  /** A camera's acquisition rate limit, known only while its profile is applied without divergent settings. */
  function cameraRateLimit(profileId: string, cameraId: string): number | null {
    if (!instrument || profileId !== instrument.activeProfileId) return null;
    const divergence = instrument.divergence.get(cameraId);
    if (divergence?.roiChanged || divergence?.changed.size) return null;
    const value = instrument.devices.get(cameraId)?.getProp('acquisition_rate_limit_hz')?.value;
    return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : null;
  }

  const recommendedDwellMs = $derived.by(() => {
    if (!instrument || !task?.scan || !freeRun || task.scan.overview) return null;
    return instrument.recommendedFreeRunDwellMs(task.profiles, task.scan.spacing, task.scan.axis);
  });

  function profileFreeRunTiming(profileId: string): FreeRunTiming | null {
    const wiring = instrument?.hal.continuous_scan;
    if (!task?.scan || task.scan.dwell_time_ms == null || !wiring) return null;
    return freeRunTiming(
      task.scan.spacing,
      task.scan.dwell_time_ms,
      wiring.speed_tolerance,
      profileCameraIds(profileId).map((cameraId) => ({ cameraId, rateLimitHz: cameraRateLimit(profileId, cameraId) }))
    );
  }

  function scanPeriod(profileId: string): number | null {
    if (!instrument || !task?.scan) return null;
    const profile = instrument.imaging.profiles[profileId];
    const wiring = instrument.hal.continuous_scan;
    if (!profile || !wiring) return null;
    const sync = profile.sync[wiring.generator];
    if (!sync) return null;
    if (task.scan.target_frame_rate_hz != null) {
      return Math.max(
        1 / task.scan.target_frame_rate_hz,
        (sync.duration + wiring.rearm_margin_s + 1 / sync.sample_rate) * (1 + wiring.speed_tolerance)
      );
    }
    if (task.scan.camera_rate_fraction === null) return sync.duration + sync.rest_time;
    const limits = profileCameraIds(profileId).map((id) => cameraRateLimit(profileId, id));
    if (!limits.length || limits.some((v) => v === null)) return null;
    const tolerance = 1 + wiring.speed_tolerance;
    const rate = (Math.min(...(limits as number[])) * (task.scan.camera_rate_fraction ?? 0.95)) / tolerance;
    return Math.max(1 / rate, (sync.duration + wiring.rearm_margin_s + 1 / sync.sample_rate) * tolerance);
  }

  function profileTimingWarnings(profileId: string): string[] {
    if (!instrument || !task?.scan) return [];
    const profile = instrument.imaging.profiles[profileId];
    const wiring = instrument.hal.continuous_scan;
    const period = scanPeriod(profileId);
    if (!profile || !wiring || period === null) return [];
    return scanTimingWarnings(
      period,
      wiring.speed_tolerance,
      profileCameraIds(profileId).map((id) => {
        const device = instrument.devices.get(id);
        const propExposure = profile.props[id]?.exposure_time_ms;
        const propMode = profile.props[id]?.sensor_mode;
        return {
          cameraId: id,
          exposureMs:
            typeof propExposure === 'number'
              ? propExposure
              : ((device?.getProp('exposure_time_ms')?.value as number | undefined) ?? null),
          sensorMode:
            typeof propMode === 'string'
              ? propMode
              : ((device?.getProp('sensor_mode')?.value as string | undefined) ?? null),
          rateLimitHz: cameraRateLimit(profileId, id)
        };
      })
    );
  }

  function profileLabel(profileId: string): string {
    return instrument?.imaging.profiles[profileId]?.label || displayName(profileId);
  }

  function formatCoordinate(value: number): string {
    return Number.isFinite(value) ? coordinateFormat.format(value / unit.scale) : '—';
  }

  async function deleteTask(): Promise<void> {
    if (!instrument || !task || disabled) return;
    const request = instrument.removeTasks([task.id]);
    reportFailure(request);
    try {
      await request;
    } catch {
      return;
    }
    deleteDialogOpen = false;
    await goto(planHref);
  }
</script>

{#snippet coordinate(value: number, label: string, onchange: (value: number, context: EditContext) => void)}
  <div class="flex min-w-0 items-center">
    <NumberInput
      {value}
      onChange={onchange}
      step={unit.step * unit.scale}
      bigStep={unit.bigStep * unit.scale}
      displayScale={unit.scale}
      decimals={unit.decimals}
      align="right"
      {disabled}
      aria-label={label}
      class="min-w-0 flex-1 basis-0 px-1 leading-none"
    />
    <span class="pointer-events-none shrink-0 pr-1.5 pl-0.5 font-mono text-fg-muted">{unit.label}</span>
  </div>
{/snippet}

{#snippet scanSummary(profileId: string, speed: number, timingWarnings: string[], free: FreeRunTiming | null)}
  {#if task?.scan}
    {@const scan = task.scan}
    {@const planes = Math.round((scan.end - scan.start) / scan.spacing)}
    {@const dist = Math.abs(scan.end - scan.start)}
    {@const ovAccel = 6000}
    {@const dRamp = (speed * speed) / ovAccel}
    {@const duration = scan.overview
      ? dist >= dRamp
        ? (dist - dRamp) / speed + (2 * speed) / ovAccel
        : 2 * Math.sqrt(dist / ovAccel)
      : dist / speed}
    {@const yStepTime = scan.overview && scan.y_stack ? Math.abs(scan.y_stack.step) / 3000 + 0.3 : 0}
    {@const totalEst = duration * sweepCount * planeCount + Math.max(0, sweepCount - 1) * yStepTime}
    <div class="text-sm text-fg-muted">
      <p class="font-medium text-fg">{profileLabel(profileId)}</p>
      <ul class="mt-1 list-disc space-y-0.5 pl-5 tabular-nums">
        {#if free}
          <li>Dwell time: {scan.dwell_time_ms} ms per plane (free-run)</li>
          {#each free.cameras as { cameraId, framesPerPlane } (cameraId)}
            <li>
              {displayName(cameraId)} raw frames per plane: {framesPerPlane === null
                ? 'available once the profile is applied'
                : `${framesPerPlane.toFixed(1)} (about ${Math.ceil(framesPerPlane * planes).toLocaleString()} per sweep)`}
            </li>
          {/each}
        {:else}
          <li>
            Frame rate: {(speed / scan.spacing).toFixed(2)} Hz ({scan.target_frame_rate_hz != null
              ? 'targeted framerate'
              : scan.camera_rate_fraction === null
                ? 'manual DAQ timing'
                : 'automatic camera timing'})
          </li>
        {/if}
        <li>{scan.axis.toUpperCase()} stage speed: {speed.toFixed(3)} µm/s</li>
        <li>{free ? 'Planes' : 'Frames per camera'}: {planes.toLocaleString()}</li>
        <li>
          Scan duration{scan.y_stack || scan.z_stack || isCalibration ? ' per strip' : ''}: {duration.toFixed(1)} s
        </li>
        {#if isCalibration && scan.strips?.length}
          <li>Calibration pattern: {scan.strips.length} strips (origin, +ΔY, +ΔZ, +ΔX, origin repeat)</li>
          <li>Total {free ? 'planes' : 'frames per camera'}: {(planes * scan.strips.length).toLocaleString()}</li>
          <li>
            Total sweep time: {(duration * scan.strips.length).toFixed(1)} s, plus return travel and Y/Z positioning
          </li>
        {:else if scan.y_stack || scan.z_stack}
          <li>Z planes: {planeCount.toLocaleString()}</li>
          {#if scan.y_stack}<li>
              Y sweeps: {sweepCount.toLocaleString()} at {scan.y_stack.step} µm steps per Z plane
            </li>{/if}
          <li>
            Total {free ? 'planes' : 'frames per camera'}: {(planes * sweepCount * planeCount).toLocaleString()}
          </li>
          <li>
            {#if scan.overview}
              Estimated total time: {totalEst.toFixed(1)} s ({duration.toFixed(1)} s/sweep incl. ramps + Y steps)
            {:else}
              Total sweep time: {(duration * sweepCount * planeCount).toFixed(1)} s, plus return travel and Y/Z positioning
            {/if}
          </li>
        {/if}
        <li>
          Runway per side: {scan.runway_s} s ({formatCoordinate(speed * scan.runway_s)}
          {unit.label})
        </li>
        <li>
          Total travel: {formatCoordinate(scan.start - speed * scan.runway_s)}–{formatCoordinate(
            scan.end + speed * scan.runway_s
          )}
          {unit.label}
        </li>
      </ul>
      {#if timingWarnings.length}
        <div
          class="mt-2 flex items-start gap-2 rounded-md bg-warning-tint px-3 py-2 text-xs text-warning-fg"
          role="alert"
        >
          <TriangleAlert class="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
          <ul class="space-y-0.5">
            {#each timingWarnings as warning (warning)}
              <li>{warning}</li>
            {/each}
          </ul>
        </div>
      {/if}
      <p class="mt-2">
        {#if free}
          Cameras free-run at their own rate; exposure stays a camera setting. The axis's top speed and the DI clock's
          shortest stage pulse are checked at scan start.
        {:else if scan.target_frame_rate_hz != null}
          Stage speed is sampling × frame rate. DAQ re-arm limits may reduce the effective rate. Camera exposure timing
          is checked at scan start; the target is not automatically reduced to the SDK rate.
        {:else}
          Automatic timing uses the slower camera with a safety margin and respects DAQ re-arm time. Timing is checked
          again after applying the profile at scan start.
        {/if}
      </p>
    </div>
  {/if}
{/snippet}

{#snippet positionChip(axis: string, value: string)}
  <span class="rounded-sm bg-element-bg px-1.5 py-0.5 whitespace-nowrap text-fg-muted">
    <span class="mr-1 text-fg-faint">{axis}</span>{value}
  </span>
{/snippet}

<PageHeader
  items={[
    { label: 'Run', href: planHref },
    { label: taskIndex >= 0 ? `Task ${taskIndex + 1}` : 'Task', title: taskId }
  ]}
>
  {#snippet trailing()}
    <Button
      variant="outline"
      size="icon-sm"
      class="text-fg-muted"
      disabled={!task || disabled}
      aria-label="Delete task"
      title="Delete task"
      onclick={() => (deleteDialogOpen = true)}
    >
      <Trash class="size-3.5" />
    </Button>
  {/snippet}
</PageHeader>
{#if instrument && task}
  {@const stage = instrument.stage}
  <div class="flex page-body flex-col gap-4 pb-0!">
    {#if task.scan}
      <Section heading={taskKindLabel(task)} variant="bordered">
        {#snippet trailing()}
          {#if isCalibration}
            <Button
              variant="outline"
              size="xs"
              onclick={centerCalibrationOnStage}
              disabled={disabled || !canCenterCalibration}
              title="Center X window and set Origin Y, Z to the current stage position"
            >
              Center XYZ on stage
            </Button>
          {/if}
        {/snippet}
        <div class="flex flex-col gap-3">
          <FieldRow label="Axis">
            <Select
              value={task.scan.axis}
              options={task.scan.y_stack || task.scan.z_stack ? (['x'] as const) : (['x', 'y', 'z'] as const)}
              formatLabel={(axis) => axis.toUpperCase()}
              onChange={(axis) => updateScan({ axis })}
              {disabled}
            />
          </FieldRow>
          {#if instrument.hal.continuous_scan && !task.scan.overview}
            <FieldRow label="Clocking">
              <Select
                value={scanMode}
                options={['free_run', 'triggered'] as const}
                formatLabel={(mode) => (mode === 'free_run' ? 'Free-run' : 'TTL-triggered')}
                onChange={(mode) => updateScanMode(mode)}
                {disabled}
              />
            </FieldRow>
            {#if !freeRun && taskForcedFreeRunCams.length > 0}
              <p class="text-xs text-warning">
                TTL-triggered mode is unavailable for {taskForcedFreeRunCams.join(', ')} (configured with
                <code>free_run: true</code> in <code>config.yaml</code>). Switch to Free-run or use a TTL-wired camera
                profile.
              </p>
            {/if}
          {/if}
          <FieldRow label="Window">
            <StageNumericField
              stage={instrument.stage}
              axis={task.scan.axis}
              value={task.scan.start}
              prefix="Start"
              {unit}
              onChange={(value, edit) => updateScan({ start: value }, edit)}
              {disabled}
            />
            <StageNumericField
              stage={instrument.stage}
              axis={task.scan.axis}
              value={task.scan.end}
              prefix="End"
              {unit}
              onChange={(value, edit) => updateScan({ end: value }, edit)}
              {disabled}
            />
          </FieldRow>
          <p class="text-xs text-fg-muted">
            {task.scan.overview
              ? 'End rounds up to the next full output X pixel from Start.'
              : 'End rounds up to the next full sampling step from Start.'}
          </p>
          {#if !task.scan.overview}
            <FieldRow label="Sampling">
              <NumberBox
                value={task.scan.spacing}
                min={0.001}
                step={0.001}
                bigStep={0.1}
                suffix="µm"
                aria-label="Sampling distance in micrometres"
                onEditStart={() => instrument.edits.hold()}
                onChange={(spacing, edit) => updateScan({ spacing }, edit)}
                {disabled}
              />
            </FieldRow>
          {/if}
          {#if task.scan.overview}
            {@const ovCamId = cameraIds[0]}
            {@const ovCam = ovCamId ? instrument.cameras.get(ovCamId) : undefined}
            {@const ovDet = ovCamId ? instrument.hal.detection[ovCamId] : undefined}
            {@const ovBasePx = effectiveSensorPixelSizeUm(ovDet, ovCam?.pixelSizeUm)}
            {@const ovAxis = instrument.state.output.sheet_axis ?? 'y'}
            {@const ovAngle = instrument.state.output.sheet_angle_deg ?? 62}
            {@const nativeXUm = ovBasePx
              ? Math.max(
                  0.001,
                  Math.round(
                    (ovAxis === 'y' ? ovBasePx.y : ovBasePx.x) * Math.abs(Math.cos((ovAngle * Math.PI) / 180)) * 1000
                  ) / 1000
                )
              : null}
            <FieldRow label="Output pixel">
              <div class="flex min-w-0 items-center gap-1">
                <NumberBox
                  value={task.scan.overview_pixel_x_um ?? task.scan.overview_pixel_um ?? 10}
                  min={0.001}
                  step={0.001}
                  bigStep={1}
                  prefix="X"
                  suffix="µm"
                  aria-label="Overview 2D output X pixel size in micrometres"
                  onEditStart={() => instrument.edits.hold()}
                  onChange={(overview_pixel_x_um, edit) => updateScan({ overview_pixel_x_um }, edit)}
                  {disabled}
                />
                {#if nativeXUm != null}
                  <Button
                    variant="quiet"
                    size="xs"
                    {disabled}
                    title={`Set output X pixel to native projected pitch (${nativeXUm.toFixed(3)} µm)`}
                    onclick={() => updateScan({ overview_pixel_x_um: nativeXUm })}
                  >
                    Native
                  </Button>
                {/if}
              </div>
              <NumberBox
                value={task.scan.overview_pixel_y_um ?? task.scan.overview_pixel_um ?? 10}
                min={0.001}
                step={0.001}
                bigStep={1}
                prefix="Y"
                suffix="µm"
                aria-label="Overview 2D output Y pixel size in micrometres"
                onEditStart={() => instrument.edits.hold()}
                onChange={(overview_pixel_y_um, edit) => updateScan({ overview_pixel_y_um }, edit)}
                {disabled}
              />
            </FieldRow>
          {/if}
          {#if !task.scan.overview}
            {#each cameraIds as cameraId (cameraId)}
              {@const derived = derivedCameraSampling(cameraId)}
              {@const override = task.scan.camera_sampling_yz?.[cameraId]}
              {@const shown = override ?? derived}
              {@const tooltip = override
                ? 'Saved task override (click Use live to follow the Cameras panel optics & binning)'
                : (derived?.tooltip ?? 'Set in the Cameras panel (optics & binning)')}
              <FieldRow label={`${displayName(cameraId)} YZ`} title={tooltip}>
                {#each ['y', 'z'] as const as axis (axis)}
                  <div
                    class="flex h-ui-sm items-center justify-between gap-2 rounded-sm border border-control-line bg-element-bg px-2 font-mono text-sm text-fg-muted tabular-nums"
                    title={tooltip}
                    aria-label={`${displayName(cameraId)} ${axis.toUpperCase()} sampling in micrometres`}
                  >
                    <span class="text-fg-faint">{axis.toUpperCase()}</span>
                    <span class="flex items-center gap-1">
                      <span class="text-fg">{shown ? shown[axis].toFixed(3) : '—'}</span>
                      <span class="text-fg-faint">µm</span>
                    </span>
                  </div>
                {/each}
                {#if override}
                  <Button
                    variant="quiet"
                    size="xs"
                    {disabled}
                    title="Clear saved sampling override and use live Cameras panel optics & binning"
                    onclick={() => {
                      const next = { ...task.scan?.camera_sampling_yz };
                      delete next[cameraId];
                      return updateScan({ camera_sampling_yz: next });
                    }}
                  >
                    Use live
                  </Button>
                {/if}
              </FieldRow>
            {/each}
          {/if}
          {#if freeRun}
            {@const stepUm = task.scan.overview
              ? (task.scan.overview_pixel_x_um ?? task.scan.overview_pixel_um ?? 10)
              : task.scan.spacing}
            {@const speedMmS = task.scan.dwell_time_ms ? stepUm / task.scan.dwell_time_ms : null}
            <FieldRow label="Dwell time">
              <div class="grid grid-cols-2 items-center gap-2">
                <NumberBox
                  value={task.scan.dwell_time_ms ?? undefined}
                  min={0.001}
                  step={0.001}
                  bigStep={1}
                  suffix="ms"
                  aria-label="Dwell time per plane in milliseconds"
                  onEditStart={() => instrument.edits.hold()}
                  onChange={(dwell_time_ms, edit) => updateScan({ dwell_time_ms }, edit)}
                  {disabled}
                />
                <NumberBox
                  value={speedMmS ?? undefined}
                  min={0.001}
                  step={0.1}
                  bigStep={1}
                  suffix="mm/s"
                  aria-label="Target stage speed in millimeters per second"
                  onEditStart={() => instrument.edits.hold()}
                  onChange={(nextSpeedMmS, edit) => {
                    if (nextSpeedMmS == null || !Number.isFinite(nextSpeedMmS) || nextSpeedMmS <= 0) return;
                    const dwell_time_ms = Math.max(0.001, Math.round((stepUm / nextSpeedMmS) * 1000) / 1000);
                    return updateScan({ dwell_time_ms }, edit);
                  }}
                  {disabled}
                />
              </div>
            </FieldRow>
            {#if speedMmS != null && speedMmS < 1}
              <p class="text-xs text-warning">
                Target stage speed is {speedMmS.toFixed(2)} mm/s ({(speedMmS * 1000).toFixed(0)} µm/s) — below 1 mm/s.
              </p>
            {/if}
            <p class="text-xs text-fg-muted">
              {#if task.scan.dwell_time_ms == null}
                Required: free-run scans set the stage speed from the time to cross one {task.scan.overview
                  ? 'output X pixel'
                  : 'sampling step'}.
              {:else if task.scan.overview}
                Time to cross one output X pixel; longer dwell gives each pixel more light. Stage speed = output pixel X
                ÷ dwell.
              {:else}
                Time to cross one sampling step; longer dwell gives each plane more light. Stage speed = sampling ÷
                dwell.
              {/if}
              {#if recommendedDwellMs != null && task.scan.dwell_time_ms !== recommendedDwellMs}
                <button
                  type="button"
                  class="ml-1.5 font-mono text-accent-fg hover:underline disabled:opacity-50"
                  onclick={() => updateScan({ dwell_time_ms: recommendedDwellMs })}
                  {disabled}
                >
                  Use recommended ({recommendedDwellMs} ms)
                </button>
              {/if}
            </p>
          {:else}
            <FieldRow label="Targeted framerate">
              <NumberBox
                value={task.scan.target_frame_rate_hz ??
                  (scanPeriod(task.profiles[0]) ? 1 / scanPeriod(task.profiles[0])! : 100)}
                min={0.001}
                step={0.001}
                bigStep={1}
                suffix="Hz"
                aria-label="Targeted framerate"
                onEditStart={() => instrument.edits.hold()}
                onChange={(target_frame_rate_hz, edit) =>
                  updateScan({ target_frame_rate_hz, camera_rate_fraction: null }, edit)}
                {disabled}
              />
            </FieldRow>
          {/if}
          {#if isCalibration && calOffsets}
            <FieldRow label="X offset">
              <NumberBox
                value={calOffsets.x}
                min={0.1}
                step={1}
                bigStep={10}
                suffix="µm"
                aria-label="Calibration X shift in micrometres"
                onEditStart={() => instrument.edits.hold()}
                onChange={(value, edit) => updateCalibrationOffset('x', value, edit)}
                {disabled}
              />
            </FieldRow>
            <FieldRow label="Y offset">
              <NumberBox
                value={calOffsets.y}
                min={0.1}
                step={1}
                bigStep={10}
                suffix="µm"
                aria-label="Calibration Y shift in micrometres"
                onEditStart={() => instrument.edits.hold()}
                onChange={(value, edit) => updateCalibrationOffset('y', value, edit)}
                {disabled}
              />
            </FieldRow>
            <FieldRow label="Z offset">
              <NumberBox
                value={calOffsets.z}
                min={0.1}
                step={1}
                bigStep={10}
                suffix="µm"
                aria-label="Calibration Z shift in micrometres"
                onEditStart={() => instrument.edits.hold()}
                onChange={(value, edit) => updateCalibrationOffset('z', value, edit)}
                {disabled}
              />
            </FieldRow>
          {:else if task.scan.y_stack}
            <FieldRow label="Y range">
              <StageNumericField
                stage={instrument.stage}
                axis="y"
                value={task.scan.y_stack.start}
                prefix="Start"
                {unit}
                onChange={(start, edit) => updateRows({ start }, edit)}
                {disabled}
              />
              <StageNumericField
                stage={instrument.stage}
                axis="y"
                value={task.scan.y_stack.end}
                prefix="End"
                {unit}
                onChange={(end, edit) => updateRows({ end }, edit)}
                {disabled}
              />
            </FieldRow>
            <FieldRow label="Y step">
              <NumberBox
                value={task.scan.y_stack.step}
                min={0.001}
                step={0.001}
                bigStep={10}
                suffix="µm"
                aria-label="Y step between X sweeps"
                onEditStart={() => instrument.edits.hold()}
                onChange={(step, edit) => updateRows({ step }, edit)}
                {disabled}
              />
            </FieldRow>
          {/if}
          {#if task.scan.z_stack}
            <FieldRow label="Z planes">
              <StageNumericField
                stage={instrument.stage}
                axis="z"
                value={task.scan.z_stack.start}
                prefix="Start"
                {unit}
                onChange={(start, edit) => updatePlanes({ start }, edit)}
                {disabled}
              />
              <StageNumericField
                stage={instrument.stage}
                axis="z"
                value={task.scan.z_stack.end}
                prefix="End"
                {unit}
                onChange={(end, edit) => updatePlanes({ end }, edit)}
                {disabled}
              />
            </FieldRow>
            <FieldRow label="Z step">
              <NumberBox
                value={task.scan.z_stack.step}
                min={0.001}
                step={0.001}
                bigStep={10}
                suffix="µm"
                aria-label="Z step between Y groups"
                onEditStart={() => instrument.edits.hold()}
                onChange={(step, edit) => updatePlanes({ step }, edit)}
                {disabled}
              />
              <Button variant="quiet" size="sm" onclick={() => updateScan({ z_stack: null })} {disabled}
                >Remove Z stack</Button
              >
            </FieldRow>
          {:else if task.scan.axis === 'x' && !isCalibration}
            <Button
              variant="quiet"
              size="sm"
              onclick={() => updateScan({ z_stack: { start: task.z.start, end: task.z.start, step: 200 } })}
              {disabled}>Add Z planes</Button
            >
          {/if}
          {#each ['x', 'y', 'z'] as const as axis}
            {#if axis !== task.scan.axis && !(axis === 'y' && task.scan.y_stack) && !(axis === 'z' && task.scan.z_stack)}
              <FieldRow label={`${isCalibration ? 'Origin' : 'Hold'} ${axis.toUpperCase()}`}>
                <StageNumericField
                  stage={instrument.stage}
                  {axis}
                  value={axis === 'z' ? task.z.start : task.xy.points[0][axis]}
                  {unit}
                  onChange={(value, edit) => updateHold(axis, value, edit)}
                  {disabled}
                />
              </FieldRow>
            {/if}
          {/each}
          {@render darkFramesField()}
          {@render save2DImageField()}
          <p class="text-sm text-fg-muted">
            {#if isCalibration}
              Acquires 5 strips around the origin (origin → +ΔY → +ΔZ → +ΔX → origin repeat) as raw sensor frames
              (ignoring Live Resample) and solves the stage-to-camera matrix when the run completes.
            {:else if task.scan.z_stack}
              Each X end is exclusive. Complete all Y strips at a Z height, then advance Z by the inclusive plane step.
              Stacked axes move between strips with laser output inhibited.
            {:else if task.scan.y_stack}
              Each X end is exclusive. Z moves to its hold position before scanning, and Y moves between sweeps up to
              the inclusive Y end in whole steps. Every sweep runs in positive X and is saved as a separate volume.
            {:else}
              The end position is exclusive. Z moves to its hold position before scanning; other held axes must already
              be at their positions.
            {/if}
          </p>
          {#each task.profiles as profileId}
            {#if freeRun}
              {@const timing = profileFreeRunTiming(profileId)}
              {#if timing}
                {@render scanSummary(profileId, timing.speed, timing.warnings, timing)}
              {:else}
                <p class="text-sm text-fg-muted">
                  {profileLabel(profileId)}: enter a dwell time to see the stage speed and raw frames per plane.
                </p>
              {/if}
            {:else}
              {@const sync = Object.values(instrument.imaging.profiles[profileId]?.sync ?? {})[0]}
              {@const period = scanPeriod(profileId)}
              {#if sync && period !== null}
                {@render scanSummary(profileId, task.scan.spacing / period, profileTimingWarnings(profileId), null)}
              {:else}
                <p class="text-sm text-fg-muted">
                  {profileLabel(profileId)}: automatic timing will be calculated after the profile is applied and camera
                  timing is available. Exposure, sensor mode, ROI and binning determine the rate.
                </p>
              {/if}
            {/if}
          {/each}
        </div>
      </Section>
    {:else}
      <Section heading="XY coverage" variant="bordered">
        {#snippet trailing()}
          <Select
            class="w-42"
            value={task.xy.mode}
            options={xyModes}
            formatLabel={(mode) => XY_MODE_LABELS[mode]}
            {disabled}
            onChange={setPointLayout}
          />
        {/snippet}

        <div class="flex flex-col gap-3">
          {#if task.xy.mode === 'bounding_box' && bounds}
            <FieldRow label="Minimum">
              <StageNumericField
                stage={instrument.stage}
                axis="x"
                value={bounds.minX}
                max={bounds.maxX}
                prefix={stage.qualifiedLabel('x')}
                {unit}
                onEditStart={() => instrument.edits.hold()}
                onChange={(value, edit) => updateBound('x', 'min', value, edit)}
                {disabled}
              />
              <StageNumericField
                stage={instrument.stage}
                axis="y"
                value={bounds.minY}
                max={bounds.maxY}
                prefix={stage.qualifiedLabel('y')}
                {unit}
                onEditStart={() => instrument.edits.hold()}
                onChange={(value, edit) => updateBound('y', 'min', value, edit)}
                {disabled}
              />
            </FieldRow>
            <FieldRow label="Maximum">
              <StageNumericField
                stage={instrument.stage}
                axis="x"
                value={bounds.maxX}
                min={bounds.minX}
                prefix={stage.qualifiedLabel('x')}
                {unit}
                onEditStart={() => instrument.edits.hold()}
                onChange={(value, edit) => updateBound('x', 'max', value, edit)}
                {disabled}
              />
              <StageNumericField
                stage={instrument.stage}
                axis="y"
                value={bounds.maxY}
                min={bounds.minY}
                prefix={stage.qualifiedLabel('y')}
                {unit}
                onEditStart={() => instrument.edits.hold()}
                onChange={(value, edit) => updateBound('y', 'max', value, edit)}
                {disabled}
              />
            </FieldRow>
          {:else}
            <div class="mt-3 flex flex-col gap-2">
              <Sortable.Root
                items={sortablePoints}
                key={(item) => item.key}
                onReorder={reorderLayoutPoints}
                layout="vertical"
                flipDuration={120}
                containerClass="max-h-68 min-h-0 shrink"
                class="space-y-2"
              >
                {#snippet item(item: { key: string; point: Point2D }, index: number)}
                  <Sortable.Item
                    {item}
                    class="grid h-ui-sm grid-cols-[var(--spacing-ui-sm)_minmax(0,16rem)_minmax(0,1fr)_var(--spacing-ui-sm)_var(--spacing-ui-sm)] overflow-hidden rounded border border-control-line bg-element-bg transition-colors focus-within:border-focus hover:bg-element-hover"
                  >
                    {#if task.xy.mode === 'explicit_points'}
                      <Sortable.Handle
                        {item}
                        {disabled}
                        class="flex size-ui-sm shrink-0 cursor-grab touch-none items-center justify-start text-fg-muted active:cursor-grabbing"
                      >
                        <GripVertical class="mx-0.5 size-3.5" />
                      </Sortable.Handle>
                    {:else}
                      <span aria-hidden="true"></span>
                    {/if}

                    <div class="grid min-w-0 cursor-auto grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] items-center">
                      {@render coordinate(
                        item.point.x,
                        `Point ${index + 1} ${stage.qualifiedLabel('x')}`,
                        (value, context) => updateLayoutPoint(index, 'x', value, context)
                      )}
                      <span class="px-0.5 text-fg-muted select-none">,</span>
                      {@render coordinate(
                        item.point.y,
                        `Point ${index + 1} ${stage.qualifiedLabel('y')}`,
                        (value, context) => updateLayoutPoint(index, 'y', value, context)
                      )}
                    </div>

                    <span aria-hidden="true"></span>

                    <Button
                      variant="ghost"
                      size="icon-sm"
                      class="h-full rounded-none border-y-0 border-r-0 border-l border-control-line text-fg-muted focus-visible:ring-offset-0 focus-visible:ring-inset"
                      disabled={disabled || !canUseCurrentPoint(index)}
                      aria-label={`Use current stage position for point ${index + 1}`}
                      title="Use current stage position"
                      onclick={() => useCurrentPoint(index)}
                    >
                      <Crosshair class="size-3.5" />
                    </Button>
                    <Button
                      variant="ghost"
                      size="icon-sm"
                      class="h-full rounded-none border-y-0 border-r-0 border-l border-control-line text-fg-muted hover:text-danger-fg focus-visible:ring-offset-0 focus-visible:ring-inset"
                      disabled={disabled || layoutPoints.length <= (task.xy.mode === 'explicit_points' ? 1 : 3)}
                      aria-label={`Delete point ${index + 1}`}
                      title={`Delete point ${index + 1}`}
                      onclick={() => removeLayoutPoint(index)}
                    >
                      <Trash class="size-3.5" />
                    </Button>
                  </Sortable.Item>
                {/snippet}
              </Sortable.Root>

              <Button variant="dashed" disabled={disabled || !canAddPoint} onclick={addPoint}>
                <Plus class="size-3.5" />
                Add current point
              </Button>
            </div>
          {/if}

          {#if task.xy.mode !== 'explicit_points'}
            <FieldRow label="Overlap" fieldsClass="*:basis-20">
              {#snippet trailing()}
                <button
                  type="button"
                  class={overlapLinked
                    ? 'cursor-pointer text-fg transition-colors'
                    : 'cursor-pointer text-fg-faint transition-colors hover:text-fg'}
                  {disabled}
                  aria-label={overlapLinked ? 'Unlink X and Y overlap' : 'Link X and Y overlap'}
                  title={overlapLinked ? 'X and Y overlap are linked' : 'Link X and Y overlap'}
                  onclick={toggleOverlapLink}
                >
                  {#if overlapLinked}<Link class="size-3" />{:else}<Unlink class="size-3" />{/if}
                </button>
              {/snippet}
              <SpinBox
                value={task.xy.overlap.x}
                min={0}
                max={0.99}
                step={0.01}
                bigStep={0.1}
                displayScale={0.01}
                decimals={0}
                prefix="X"
                suffix="%"
                onEditStart={() => instrument.edits.hold()}
                onChange={(value, edit) => updateOverlap('x', value, edit)}
                {disabled}
              />
              <SpinBox
                value={task.xy.overlap.y}
                min={0}
                max={0.99}
                step={0.01}
                bigStep={0.1}
                displayScale={0.01}
                decimals={0}
                prefix="Y"
                suffix="%"
                onEditStart={() => instrument.edits.hold()}
                onChange={(value, edit) => updateOverlap('y', value, edit)}
                {disabled}
              />
            </FieldRow>
          {/if}
        </div>
      </Section>

      <Section heading="Z coverage" variant="bordered">
        <FieldRow label="Range">
          <StageNumericField
            stage={instrument.stage}
            axis="z"
            value={task.z.start}
            max={task.z.end}
            prefix="Start"
            {unit}
            onEditStart={() => instrument.edits.hold()}
            onChange={(value, edit) => updateZ('start', value, edit)}
            {disabled}
          />
          <StageNumericField
            stage={instrument.stage}
            axis="z"
            value={task.z.end}
            min={task.z.start}
            prefix="End"
            {unit}
            onEditStart={() => instrument.edits.hold()}
            onChange={(value, edit) => updateZ('end', value, edit)}
            {disabled}
          />
        </FieldRow>
      </Section>
    {/if}

    <Section heading="Profiles" variant="bordered">
      {#snippet trailing()}
        <DropdownMenu.Root>
          <DropdownMenu.Trigger
            class={buttonVariants({
              variant: 'ghost',
              size: 'icon-sm',
              class: 'text-fg-muted'
            })}
            disabled={disabled || availableProfiles.length === 0}
            aria-label="Add profile"
            title="Add profile"
          >
            <Plus class="size-3.5" />
          </DropdownMenu.Trigger>
          <DropdownMenu.Content align="start" class="font-normal">
            {#each availableProfiles as profileId (profileId)}
              <DropdownMenu.Item onclick={() => toggleProfile(profileId, true)}>
                {profileLabel(profileId)}
              </DropdownMenu.Item>
            {/each}
          </DropdownMenu.Content>
        </DropdownMenu.Root>
      {/snippet}
      <Sortable.Root
        items={task.profiles}
        key={(profileId) => profileId}
        onReorder={reorderProfiles}
        layout="flow"
        class="flex min-h-5 flex-wrap items-center gap-1.5"
      >
        {#snippet item(profileId: string)}
          <Sortable.Item
            item={profileId}
            class="flex h-5 max-w-full min-w-0 items-center rounded-sm border border-line-faint bg-element-hover text-base"
          >
            <Sortable.Handle
              item={profileId}
              {disabled}
              class="flex h-full w-4 shrink-0 cursor-grab touch-none items-center justify-center text-fg-faint active:cursor-grabbing"
            >
              <GripVertical class="size-3" />
            </Sortable.Handle>
            <span class="min-w-0 truncate pr-1.5 pl-0.5 text-fg">{profileLabel(profileId)}</span>
            <button
              type="button"
              class="flex h-full shrink-0 items-center rounded-r px-0.5 text-fg-faint transition-colors hover:text-danger-fg disabled:pointer-events-none disabled:opacity-30"
              disabled={disabled || task.profiles.length === 1}
              aria-label={`Remove ${profileLabel(profileId)}`}
              title={`Remove ${profileLabel(profileId)}`}
              onclick={() => toggleProfile(profileId, false)}
            >
              <X class="size-3.5" />
            </button>
          </Sortable.Item>
        {/snippet}
      </Sortable.Root>
    </Section>

    {#if !task.scan}
      <Section heading="Ordering" variant="bordered">
        <div class="flex flex-col gap-3">
          <FieldRow label="Mode">
            <Select
              class="w-full"
              value={task.iteration}
              options={ITERATIONS}
              formatLabel={(order) => ITERATION_LABELS[order]}
              {disabled}
              onChange={(iteration) => patchTask({ iteration })}
            />
          </FieldRow>
          <FieldRow label="Path">
            <Select
              class="w-full"
              value={task.traversal}
              options={TRAVERSALS}
              formatLabel={(order) => TRAVERSAL_LABELS[order]}
              {disabled}
              onChange={(traversal) => patchTask({ traversal })}
            />
          </FieldRow>
          {@render darkFramesField()}
          {@render save2DImageField()}
        </div>
      </Section>
    {/if}

    <Section heading="Processing & Resampling" variant="bordered">
      <OutputProcessingControls {instrument} {disabled} reportError={reportFailure} />
    </Section>

    {#snippet save2DImageField()}
      <FieldRow label="2D Overview">
        <label class="flex h-ui-sm items-center gap-2 text-sm whitespace-nowrap text-fg">
          <Checkbox value={save2DImage} onChange={(checked) => patchTask({ save_2d_image: checked })} {disabled} />
          Save 2D image
        </label>
      </FieldRow>
    {/snippet}

    {#snippet darkFramesField()}
      {@const chunks = suggestedDarkFrames / zChunkEdge}
      <FieldRow label="Dark-frames">
        <label class="flex h-ui-sm items-center gap-2 text-sm whitespace-nowrap text-fg">
          <Checkbox
            value={acquireDarkFrames}
            onChange={(checked) => patchTask({ acquire_dark_frames: checked })}
            {disabled}
          />
          Acquire dark-frames
        </label>
        <NumberBox
          value={darkFrameCount}
          min={1}
          max={4096}
          step={zChunkEdge}
          bigStep={zChunkEdge}
          decimals={0}
          suffix="frames"
          aria-label="Dark-frame count"
          onEditStart={() => instrument?.edits.hold()}
          onChange={setDarkFrameCount}
          disabled={disabled || !acquireDarkFrames}
        />
      </FieldRow>
      <p class="text-xs text-fg-muted">
        Suggested: {suggestedDarkFrames} frames ({chunks} × {zChunkEdge}-frame Z-chunk{chunks > 1 ? 's' : ''} at L{instrument
          ?.state.output.max_level}). Saved with lasers off to <code>dark/before.ome.zarr</code> (and
        <code>dark/after.ome.zarr</code> if &gt;10 min).
        {#if acquireDarkFrames && darkFrameCount !== suggestedDarkFrames}
          <button
            type="button"
            class="ml-1 underline hover:text-fg"
            {disabled}
            onclick={() => setDarkFrameCount(suggestedDarkFrames)}
          >
            Use {suggestedDarkFrames}
          </button>
        {/if}
      </p>
    {/snippet}

    <section
      class="flex min-h-40 flex-1 flex-col overflow-hidden rounded-t-lg border-x border-t border-line-muted bg-tint"
    >
      <header class="flex shrink-0 items-center justify-between gap-3 px-2.5">
        <h2 class="my-2.5 text-base text-fg">Volumes</h2>
        <span
          class="flex h-4 shrink-0 overflow-hidden rounded-sm border border-line-muted text-sm leading-none tabular-nums"
          aria-label={`${positionCount} positions, ${volumeRows.length} volumes`}
          title={`${positionCount} positions · ${volumeRows.length} volumes`}
        >
          <span class="flex min-w-7 items-center justify-center bg-element-bg px-1.5 text-fg-muted">
            {positionCount}
          </span>
          <span
            class="flex min-w-7 items-center justify-center border-l border-line-faint bg-element-hover px-1.5 text-fg"
          >
            {volumeRows.length}
          </span>
        </span>
      </header>
      {#if volumeRows.length}
        <div class="min-h-0 flex-1 divide-y divide-line-muted overflow-y-auto border-t border-line-faint pb-2">
          {#each volumeRows as { volume, index } (`${volume.profile}:${volume.x}:${volume.y}:${index}`)}
            <div
              class="flex min-w-0 items-center gap-1.5 py-1.5 pr-2.5 pl-2 hover:bg-tint-hover"
              aria-label={`Volume ${index + 1}, ${profileLabel(volume.profile)}, ${stage.qualifiedLabel('x')} ${formatCoordinate(volume.x)} ${unit.label}, ${stage.qualifiedLabel('y')} ${formatCoordinate(volume.y)} ${unit.label}, ${stage.qualifiedLabel('z')} ${formatCoordinate(volume.z_start)} to ${formatCoordinate(volume.z_end)} ${unit.label}`}
            >
              <div class="flex shrink-0 items-center gap-1 text-sm tabular-nums">
                {#if volume.scan}
                  {@render positionChip(
                    `${volume.scan.axis.toUpperCase()} scan`,
                    `${formatCoordinate(volume.scan.start)} – ${formatCoordinate(volume.scan.end)}`
                  )}
                {:else}
                  {@render positionChip(stage.qualifiedLabel('x'), formatCoordinate(volume.x))}
                  {@render positionChip(stage.qualifiedLabel('y'), formatCoordinate(volume.y))}
                  {@render positionChip(
                    stage.qualifiedLabel('z'),
                    `${formatCoordinate(volume.z_start)} – ${formatCoordinate(volume.z_end)}`
                  )}
                {/if}
              </div>
              <span
                class="min-w-20 truncate rounded-sm bg-tint px-1.5 py-0.5 whitespace-nowrap text-fg-muted"
                title={profileLabel(volume.profile)}
              >
                {profileLabel(volume.profile)}
              </span>
              <span class="ml-auto w-8 shrink-0 text-right text-sm text-fg-muted tabular-nums">
                {index + 1}
              </span>
            </div>
          {/each}
        </div>
      {:else}
        <p class="min-h-0 flex-1 overflow-y-auto border-t border-line-faint px-2.5 py-4 text-base text-fg-muted">
          No volumes have been resolved for this task.
        </p>
      {/if}
    </section>
  </div>
{:else if !instrument}
  <p class="page-body text-base text-fg-muted">Open this instrument to edit the task.</p>
{:else}
  <p class="page-body text-base text-fg-muted">This task is no longer in the plan.</p>
{/if}

<Dialog.Root bind:open={deleteDialogOpen}>
  <Dialog.Content size="md">
    <Dialog.Header>
      <Dialog.Title>Delete task</Dialog.Title>
      <Dialog.Description>Delete Task {taskIndex + 1}? This can be restored with Undo.</Dialog.Description>
    </Dialog.Header>
    <Dialog.Footer>
      <Button
        size="lg"
        variant="outline"
        disabled={instrument?.edits.pending}
        onclick={() => (deleteDialogOpen = false)}
      >
        Cancel
      </Button>
      <Button
        size="lg"
        variant="danger"
        loading={instrument?.edits.pending}
        disabled={!task || disabled}
        onclick={deleteTask}
      >
        Delete
      </Button>
    </Dialog.Footer>
  </Dialog.Content>
</Dialog.Root>
