<script lang="ts">
  import { getOpenInstrument } from '$lib/context.svelte';
  import {
    calibrationOpticsMismatch,
    deviceLocked,
    deviceReady,
    effectiveSensorPixelSizeUm,
    EnumeratedModel,
    NumericModel,
    type Prop
  } from '$lib/core/model';
  import { deviceIdentity } from '$lib/features/devices/snippets.svelte';
  import LinkToggle from '$lib/features/imaging/LinkToggle.svelte';
  import PropertyDivergenceDot from '$lib/features/imaging/PropertyDivergenceDot.svelte';
  import { issues, LEVEL_TEXT } from '$lib/features/issues';
  import { deviceHref } from '$lib/navigation';
  import PageHeader from '$lib/shell/PageHeader.svelte';
  import { Badge, Button, Checkbox, NumberBox, RadioBar, Section, Select, Slider } from '@voxel/kit';
  import { cn } from '@voxel/kit/cn';
  import { reportFailure } from '@voxel/kit/failures';
  import { displayName } from '@voxel/kit/format';

  type Setting = {
    name: string;
    deviceId: string;
    prop: Prop | undefined;
    locked: boolean;
    format?: (value: unknown) => string;
    select?: boolean;
    scale?: 'linear' | 'log';
  };

  const fmtX = (v: unknown) => `${v}×`;
  const fmtSq = (v: unknown) => `${v}×${v}`;
  const fmtName = (v: unknown) => displayName(String(v));
  const GPU_SETTINGS: readonly [string, string, boolean, (v: unknown) => string][] = [
    ['GPU Bin Y', 'gpu_bin_y', true, fmtX],
    ['GPU Bin X', 'gpu_bin_x', true, fmtX],
    ['GPU Bin mode', 'gpu_bin_mode', true, fmtName],
    ['GPU Pre-filter', 'gpu_pre_filter', true, fmtName],
    ['GPU Filter size', 'gpu_filter_size', false, fmtSq]
  ];
  const fmtDims = (f: { x: number; y: number } | null, o: { x: number; y: number } | null) =>
    !f ? '— × —' : `${f.x} × ${f.y}${o && (o.x !== f.x || o.y !== f.y) ? ` → ${o.x} × ${o.y}` : ''}`;

  const instrument = $derived.by(getOpenInstrument());
  const optics = $derived(instrument.hal.optics ?? null);
  const objectiveIds = $derived(optics ? Object.keys(optics.objectives) : []);
  const tubeLensIds = $derived(optics ? Object.keys(optics.tube_lenses) : []);

  function selectO3(o3: string): void {
    reportFailure(instrument.updateOptics({ o3 }));
  }

  function selectTubeLens(cameraId: string, tubeLens: string): void {
    reportFailure(instrument.updateOptics({ tube_lenses: { [cameraId]: tubeLens } }));
  }

  function reading(value: unknown): string {
    return typeof value === 'number' && Number.isFinite(value) ? Number(value.toPrecision(5)).toString() : '—';
  }

  function fixed(value: number | null | undefined, decimals = 1): string {
    return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(decimals) : '—';
  }

  function valueText(value: unknown): string {
    return typeof value === 'number' ? reading(value) : value == null ? '—' : String(value);
  }

  /** A slider needs both limits. Without them, the native input falls back to 0 to 100. */
  function hasRange({ min, max }: NumericModel): boolean {
    return min != null && max != null && Number.isFinite(min) && Number.isFinite(max) && max > min;
  }
</script>

{#snippet setting({ name, deviceId, prop, locked, format = valueText, select = false, scale = 'linear' }: Setting)}
  {#if prop}
    {@const fullName = prop.info.label ?? name}
    {@const units = prop.info.units ?? ''}
    {@const editable = !locked && prop.access === 'rw'}
    <div class="col-span-full grid h-ui-sm grid-cols-subgrid items-stretch" role="group" aria-label={name}>
      <span class="flex items-center justify-between gap-1 pr-1 text-sm whitespace-nowrap text-fg-muted">
        <span class="flex min-w-0 items-center gap-1">
          {name}
          <PropertyDivergenceDot {instrument} {deviceId} property={prop.info.name} />
        </span>
        <LinkToggle {instrument} {deviceId} property={prop.info.name} />
      </span>
      {#if prop.access !== 'rw'}
        <span
          class="col-span-2 flex items-center justify-end gap-1 font-mono text-sm tabular-nums"
          title={prop.info.desc}
        >
          <span class="text-fg">{format(prop.value)}</span><span class="text-fg-muted">{units}</span>
        </span>
      {:else if prop.model instanceof EnumeratedModel && (select || prop.model.options.length > 4)}
        <Select
          class="col-span-2"
          model={prop.model as EnumeratedModel<string | number>}
          formatLabel={(value) => (units ? `${format(value)} ${units}` : format(value))}
          disabled={!editable}
          aria-label={fullName}
        />
      {:else if prop.model instanceof EnumeratedModel}
        <RadioBar
          class="col-span-2"
          model={prop.model as EnumeratedModel<string | number>}
          formatLabel={format}
          disabled={!editable}
          aria-label={fullName}
        />
      {:else if prop.model instanceof NumericModel}
        <div class="min-w-0">
          {#if hasRange(prop.model)}
            <Slider variant="bar" {scale} model={prop.model} disabled={!editable} aria-label={fullName} />
          {/if}
        </div>
        <NumberBox
          model={prop.model}
          suffix={units || undefined}
          disabled={!editable}
          title={prop.info.desc}
          aria-label={fullName}
        />
      {/if}
    </div>
  {/if}
{/snippet}

<PageHeader items={[{ label: 'Cameras' }]}>
  {#snippet trailing()}
    <span class="text-sm text-fg-faint">{instrument.cameras.size}</span>
  {/snippet}
</PageHeader>
<div class="page-body">
  <div class="grid grid-cols-1 gap-3">
    {#if instrument.links.candidates.length}
      {@const links = instrument.links.candidates}
      <Section variant="raised">
        {#snippet heading()}
          <span title="A linked property changes on all its cameras at once">Linked properties</span>
        {/snippet}
        {#snippet trailing()}
          <span class="text-sm text-fg-muted tabular-nums"
            >{links.filter((link) => instrument.links.isLinked(link.key)).length} of {links.length}</span
          >
        {/snippet}
        <div class="grid grid-cols-[repeat(auto-fill,minmax(12rem,1fr))] gap-x-3">
          {#each links as link (link.key)}
            <label
              class="flex min-w-0 items-center gap-2 py-1 text-sm text-fg"
              title={link.members.map((member) => displayName(member.device.id)).join(', ')}
            >
              <Checkbox
                value={instrument.links.isLinked(link.key)}
                disabled={instrument.busy}
                onChange={(linked) => instrument.links.setLinked(link.key, linked)}
              />
              <span class="min-w-0 truncate">{link.label}</span>
            </label>
          {/each}
        </div>
      </Section>
    {/if}
    {#if optics && objectiveIds.length > 0}
      <Section variant="raised">
        {#snippet heading()}
          <span title="Shared detection optics persisted in config.yaml (mag = relay × f_TL / f_O3)"
            >Detection optics</span
          >
        {/snippet}
        {#snippet trailing()}
          <span class="font-mono text-xs text-fg-muted tabular-nums" title="System magnification before O3">
            Relay {optics.relay_magnification}×
          </span>
        {/snippet}
        <div class="grid grid-cols-[minmax(--spacing(20),max-content)_minmax(0,1fr)] items-center gap-x-2 gap-y-2">
          <span class="text-sm whitespace-nowrap text-fg-muted">O3 objective</span>
          <Select
            value={optics.o3}
            options={objectiveIds}
            formatLabel={(id) => {
              const spec = optics.objectives[id];
              return spec ? `${spec.label} (f=${spec.focal_length_mm} mm)` : id;
            }}
            onChange={selectO3}
            disabled={instrument.busy || instrument.edits.pending}
            aria-label="O3 objective"
          />
        </div>
      </Section>
    {/if}
    {#each instrument.cameras.values() as camera (camera.id)}
      {@const det = instrument.hal.detection[camera.id]}
      {@const mag = det?.magnification}
      {@const calPx = det?.calibrated_pixel_size_um ?? null}
      {@const calMismatch = calibrationOpticsMismatch(det, optics)}
      {@const theoPxX = camera.connected && camera.pixelSizeUm && mag ? camera.pixelSizeUm.x / mag : null}
      {@const effPx = effectiveSensorPixelSizeUm(det, camera.connected ? camera.pixelSizeUm : null)}
      {@const channel = instrument.activeChannels.find((channel) => channel.camera.id === camera.id)}
      {@const streaming = camera.mode === 'PREVIEW' || camera.mode === 'ACQUISITION'}
      {@const idle = deviceReady(camera) && camera.mode === 'IDLE'}
      {@const info = deviceReady(camera) && streaming ? camera.streamInfo : undefined}
      {@const dropIssue = issues.about({ device: camera.id }).find(({ code }) => code === 'camera.dropped_frames')}
      {@const frame = camera.connected ? camera.frameSizePx : null}
      {@const outFrame = camera.connected ? camera.outputFrameSizePx : null}
      {@const sizeMb = camera.connected ? camera.frameSizeMb?.value : undefined}
      {@const buffer = info ? camera.bufferFill : null}
      {@const bufferPercent = buffer == null ? null : Math.max(0, Math.min(100, buffer * 100))}
      {@const locked = deviceLocked(camera, instrument)}
      {@const status = !camera.connected
        ? 'Disconnected'
        : camera.error
          ? 'Error'
          : camera.mode
            ? displayName(camera.mode.toLowerCase())
            : 'Unknown'}
      <Section variant="raised">
        {#snippet heading()}
          <a
            href={deviceHref({ stationId: instrument.stationId, instrumentId: instrument.id }, camera.id)}
            class="flex min-w-0 items-center gap-2 rounded-sm hover:underline focus-visible:outline-2 focus-visible:outline-focus"
            title="Open camera device"
          >
            {@render deviceIdentity(displayName(camera.id), channel)}
          </a>
        {/snippet}
        {#snippet trailing()}
          <div class="flex shrink-0 items-center gap-2">
            {#if camera.isSimulated}
              <Badge tone="warning">Simulated</Badge>
            {/if}
            <div
              class="flex h-5 shrink-0 divide-x divide-control-line overflow-hidden rounded-sm border border-control-line bg-element-bg font-mono text-[10px] tabular-nums"
            >
              <span
                class="flex w-5 shrink-0 items-center justify-center"
                role="img"
                aria-label={status}
                title={camera.error || status}
              >
                <span
                  class={cn(
                    'size-2 rounded-full',
                    !camera.connected
                      ? 'bg-fg-faint'
                      : camera.error
                        ? 'bg-danger-fg'
                        : camera.mode === 'PREVIEW'
                          ? 'bg-accent-fg'
                          : camera.mode === 'ACQUISITION'
                            ? 'bg-success-fg'
                            : 'bg-fg-muted/40'
                  )}
                ></span>
              </span>
            </div>
          </div>
        {/snippet}

        <div class="grid grid-cols-[minmax(--spacing(20),max-content)_minmax(0,1fr)_auto] gap-x-1 gap-y-2">
          {#if optics && tubeLensIds.length > 0 && det}
            <div class="col-span-full grid h-ui-sm grid-cols-subgrid items-stretch" role="group" aria-label="Tube lens">
              <span class="flex items-center pr-1 text-sm whitespace-nowrap text-fg-muted">Tube lens</span>
              <Select
                class="col-span-2"
                value={det.tube_lens ?? undefined}
                options={tubeLensIds}
                formatLabel={(id) => optics.tube_lenses[id]?.label ?? id}
                onChange={(tl) => selectTubeLens(camera.id, tl)}
                disabled={instrument.busy || instrument.edits.pending}
                aria-label="Tube lens"
              />
            </div>
          {/if}
          {@render setting({
            name: 'Exposure',
            deviceId: camera.id,
            prop: camera.getProp('exposure_time_ms'),
            locked,
            scale: 'log'
          })}
          {@render setting({
            name: 'Frame rate',
            deviceId: camera.id,
            prop: camera.getProp('frame_rate_hz'),
            locked
          })}
          {@render setting({
            name: 'Binning',
            deviceId: camera.id,
            prop: camera.getProp('binning'),
            locked,
            format: fmtSq
          })}
          {@render setting({
            name: 'Pixel format',
            deviceId: camera.id,
            prop: camera.getProp('pixel_format'),
            locked,
            select: true
          })}
          {#each GPU_SETTINGS as [name, prop, select, format] (prop)}
            {@render setting({ name, deviceId: camera.id, prop: camera.getProp(prop), locked, select, format })}
          {/each}
        </div>

        <div class="space-y-2">
          <div
            class="grid min-w-0 grid-cols-[minmax(0,1fr)_auto_--spacing(20)] overflow-hidden rounded-sm border border-control-line bg-element-bg font-mono text-[10px] tabular-nums"
          >
            <span class="flex h-6 min-w-0 items-center gap-1 px-1.5" title="Frame dimensions (sensor → output)">
              <span class="truncate">{fmtDims(frame, outFrame)}</span>
              <span class="text-fg-muted">px</span>
            </span>
            <span
              class="flex h-6 items-center justify-end gap-1 border-l border-control-line px-1.5"
              title={calPx
                ? `Active measured pixel size: ${fixed(calPx.row_um, 4)} × ${fixed(calPx.col_um, 4)} µm/px (${calPx.calibration_id ?? 'calibrated'}); theoretical: ${theoPxX != null ? `${fixed(theoPxX, 4)} µm/px` : '—'} (${fixed(mag, 2)}×)`
                : 'Theoretical detection magnification and sensor pixel size in sample space'}
            >
              <span>{fixed(mag, 2)}×</span>
              {#if effPx != null}
                <span class={calPx ? 'text-accent-fg' : 'text-fg-muted'}>
                  · {calPx ? `${fixed(calPx.row_um, 3)}×${fixed(calPx.col_um, 3)}` : fixed(effPx.x, 3)} µm/px
                </span>
              {/if}
            </span>
            <span
              class="flex h-6 items-center justify-end gap-1 border-l border-control-line px-1.5"
              title="Frame size"
            >
              <span class="truncate">{fixed(sizeMb)}</span><span class="text-fg-muted">MB</span>
            </span>
          </div>
          {#if calPx}
            {@const refCamId = calPx.reference_camera ?? null}
            {@const refCalId = refCamId
              ? (instrument.hal.detection[refCamId]?.calibrated_pixel_size_um?.calibration_id ?? null)
              : null}
            {@const offsetRefMismatch =
              refCamId != null && calPx.calibration_id != null && refCalId !== calPx.calibration_id}
            <div
              class={cn(
                'flex flex-wrap items-center justify-between gap-2 rounded-sm border px-2 py-1 text-xs',
                calMismatch || offsetRefMismatch
                  ? 'border-warning-fg/40 bg-warning-tint text-warning-fg'
                  : 'border-control-line bg-element-bg text-fg-muted'
              )}
            >
              <span class="min-w-0">
                {#if calMismatch}
                  <strong>Calibration optics mismatch:</strong> measured
                  <span class="font-mono tabular-nums">{fixed(calPx.row_um, 4)}×{fixed(calPx.col_um, 4)} µm/px</span>
                  from {calPx.calibration_id ?? 'calibration'} (taken with
                  {calPx.o3 ? (optics?.objectives[calPx.o3]?.label ?? calPx.o3) : 'different O3'}{#if calPx.tube_lens},
                    {optics?.tube_lenses[calPx.tube_lens]?.label ?? calPx.tube_lens}{/if}) still overrides theoretical
                  {#if theoPxX != null}
                    <span class="font-mono tabular-nums">{fixed(theoPxX, 4)} µm/px</span>
                  {/if}.
                {:else}
                  Calibrated (<span class="font-mono tabular-nums"
                    >{fixed(calPx.row_um, 4)}×{fixed(calPx.col_um, 4)} µm/px</span
                  >{#if calPx.calibration_id}, <span class="font-mono">{calPx.calibration_id}</span
                    >{/if}{#if theoPxX != null}; theoretical <span class="font-mono tabular-nums"
                      >{fixed(theoPxX, 4)} µm/px</span
                    >{/if}).
                {/if}
                {#if refCamId && calPx.offset_center_um?.length === 3}
                  <span class="block font-mono tabular-nums">
                    Offset vs {displayName(refCamId)}: ({calPx.offset_center_um.map((v) => fixed(v, 2)).join(', ')}) µm
                    {#if offsetRefMismatch}
                      — {displayName(refCamId)} is using {refCalId ?? 'theoretical optics'}
                    {/if}
                  </span>
                {/if}
              </span>
              <Button
                variant="quiet"
                size="xs"
                disabled={instrument.busy || instrument.edits.pending}
                title="Clear accepted calibrated pixel size and revert to optical theoretical pixel size"
                onclick={() => reportFailure(instrument.clearCalibratedPixelSize(camera.id))}
              >
                Use theoretical
              </Button>
            </div>
          {/if}
          <div
            class="grid grid-cols-[minmax(0,2.35fr)_minmax(0,0.8fr)_minmax(0,1.05fr)] divide-x divide-control-line overflow-hidden rounded-sm border border-control-line bg-element-bg font-mono text-[10px] tabular-nums"
            role="group"
            aria-label="Live capture telemetry"
          >
            <div class="flex h-6 min-w-0 items-center justify-between gap-1 px-1">
              <div class="flex min-w-0 flex-1 items-center gap-0.5" title="Capture buffer fill">
                <span class="mr-1 shrink-0 font-sans text-fg-muted">Buffer</span>
                <div
                  class={cn('flex h-1.5 min-w-0 flex-1 gap-px', idle && 'invisible')}
                  role="progressbar"
                  aria-label="Capture buffer fill"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={bufferPercent ?? undefined}
                  aria-valuetext={idle ? 'Idle' : bufferPercent == null ? 'Unavailable' : `${fixed(bufferPercent, 0)}%`}
                >
                  {#each [0, 1, 2, 3, 4] as tick (tick)}
                    <span class="relative min-w-0 flex-1 overflow-hidden rounded-[1px] bg-fg/10">
                      <span
                        class="absolute inset-y-0 left-0 bg-fg/40"
                        style:width={`${Math.max(0, Math.min(100, ((bufferPercent ?? 0) - tick * 20) * 5))}%`}
                      ></span>
                    </span>
                  {/each}
                </div>
                <span class="flex w-[4.5ch] shrink-0 items-center justify-end gap-0.5"
                  ><span>{idle ? '' : fixed(bufferPercent, 0)}</span><span
                    class={cn('text-fg-muted', idle && 'invisible')}>%</span
                  ></span
                >
              </div>
              <span class="flex w-[9ch] shrink-0 items-center justify-end gap-0.5" title="Dropped frames">
                <span class={cn('truncate', dropIssue && LEVEL_TEXT[dropIssue.level])}
                  >{idle ? '' : fixed(info?.dropped_frames, 0)}</span
                >
                <span class={cn('text-fg-muted', idle && 'invisible')}>dropped</span>
              </span>
            </div>
            <span class="flex h-6 min-w-0 items-center justify-end gap-0.5 px-1" title="Measured frame rate">
              <span class="truncate">{idle ? '' : fixed(info?.frame_rate_fps)}</span><span class="text-fg-muted"
                >fps</span
              >
            </span>
            <span
              class="flex h-6 min-w-0 items-center justify-end gap-0.5 bg-element-active px-1"
              title="Measured data rate"
            >
              <span class="truncate">{idle ? '' : fixed(info?.data_rate_mbs)}</span><span class="text-fg-muted"
                >MB/s</span
              >
            </span>
          </div>
        </div>
      </Section>
    {:else}
      <p class="text-sm text-fg-muted">No cameras available.</p>
    {/each}
  </div>
</div>
