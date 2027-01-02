<script lang="ts">
  import { EnumeratedModel, type Instrument } from '$lib/core/model';
  import { Checkbox, Field, Select, SpinBox } from '@voxel/kit';
  import { displayName } from '@voxel/kit/format';

  interface Props {
    instrument: Instrument;
    disabled?: boolean;
    reportError?: (pending: Promise<unknown>) => void;
  }

  let { instrument, disabled = false, reportError = (p) => void p.catch(() => {}) }: Props = $props();

  const output = $derived(instrument.state.output);
  const cameras = $derived([...instrument.cameras.values()]);
  const activeCameraIds = $derived(
    [...new Set(instrument.activeChannels.map((ch) => ch.camera.id))].filter((id) => id in instrument.hal.detection)
  );
  const calibratedCameras = $derived(
    activeCameraIds
      .map((id) => ({ id, cal: instrument.hal.detection[id]?.calibrated_pixel_size_um ?? null }))
      .filter((entry) => entry.cal?.sensor_to_stage != null)
  );
  const allActiveCalibrated = $derived(
    activeCameraIds.length > 0 && calibratedCameras.length === activeCameraIds.length
  );
  const SHEET_AXES = ['y', 'x'] as const;
</script>

<div class="flex flex-col gap-3">
  <label class="flex h-ui-sm items-center gap-2 text-sm font-medium whitespace-nowrap text-fg">
    <Checkbox
      value={output.live_resample}
      {disabled}
      onChange={(live_resample) => reportError(instrument.updateOutput({ live_resample }))}
    />
    Live Resample (ON/OFF)
  </label>

  <fieldset
    disabled={disabled || !output.live_resample}
    class="flex min-w-0 flex-col gap-3 {disabled || !output.live_resample ? 'opacity-50' : ''}"
  >
    <div class="flex flex-wrap items-center gap-x-6 gap-y-2">
      <label class="flex h-ui-sm items-center gap-2 text-sm whitespace-nowrap text-fg">
        <Checkbox
          value={output.deskew}
          disabled={disabled || !output.live_resample}
          onChange={(deskew) => reportError(instrument.updateOutput({ deskew }))}
        />
        Deskew (stage frame)
      </label>
      <label class="flex h-ui-sm items-center gap-2 text-sm whitespace-nowrap text-fg">
        <Checkbox
          value={output.keep_sensor_stream}
          disabled={disabled || !output.live_resample}
          onChange={(keep_sensor_stream) => reportError(instrument.updateOutput({ keep_sensor_stream }))}
        />
        Keep raw S1 (sensor-stream/)
      </label>
      <label class="flex h-ui-sm items-center gap-2 text-sm whitespace-nowrap text-fg">
        <Checkbox
          value={output.use_gpu}
          disabled={disabled || !output.live_resample}
          onChange={(use_gpu) => reportError(instrument.updateOutput({ use_gpu }))}
        />
        Use GPU
      </label>
      <label
        class="flex h-ui-sm items-center gap-2 text-sm whitespace-nowrap text-fg"
        title="Shift each camera row's stage X destination using rolling-shutter readout time and stage velocity"
      >
        <Checkbox
          value={output.compensate_rolling_shutter}
          disabled={disabled || !output.live_resample}
          onChange={(compensate_rolling_shutter) =>
            reportError(instrument.updateOutput({ compensate_rolling_shutter }))}
        />
        Rolling-shutter compensation
      </label>
      <label
        class="flex h-ui-sm items-center gap-2 text-sm whitespace-nowrap text-fg"
        title="Stream raw frames straight through GPU filtering, binning, and resampling during the sweep without writing S1 to disk (requires Use GPU and Keep raw S1 off)"
      >
        <Checkbox
          value={output.direct_gpu_resample}
          disabled={disabled || !output.live_resample || !output.use_gpu || output.keep_sensor_stream}
          onChange={(direct_gpu_resample) => reportError(instrument.updateOutput({ direct_gpu_resample }))}
        />
        Straight to GPU
      </label>
      <label
        class="flex h-ui-sm items-center gap-2 text-sm whitespace-nowrap text-fg"
        title="Apply the accepted calibration's quadratic sensor-plane keystone correction during stage-frame resampling"
      >
        <Checkbox
          value={output.apply_keystone}
          disabled={disabled || !output.live_resample || !output.deskew}
          onChange={(apply_keystone) => reportError(instrument.updateOutput({ apply_keystone }))}
        />
        Keystone correction
      </label>
      <label
        class="flex h-ui-sm items-center gap-2 text-sm whitespace-nowrap text-fg"
        title="Display resampled C1 planes during acquisition instead of the real-time raw sensor stream"
      >
        <Checkbox
          value={output.display_resample_during_acquisition}
          disabled={disabled || !output.live_resample}
          onChange={(display_resample_during_acquisition) =>
            reportError(instrument.updateOutput({ display_resample_during_acquisition }))}
        />
        Display resample during acquisition
      </label>
    </div>

    {#if calibratedCameras.length > 0}
      <p class="rounded-sm border border-control-line bg-element-bg px-2.5 py-1.5 text-xs text-fg-muted">
        <span class="font-medium text-accent-fg">Calibrated geometry active</span> for
        {#each calibratedCameras as entry, idx (entry.id)}
          {@const features = [
            entry.cal?.keystone
              ? output.apply_keystone
                ? 'keystone'
                : 'keystone off'
              : output.apply_keystone
                ? 'no keystone — re-accept calibration'
                : null,
            entry.cal?.offset_origin_um ? 'offset' : null
          ].filter(Boolean)}
          {#if idx > 0},
          {/if}{displayName(entry.id)} (<span class="font-mono">{entry.cal?.calibration_id ?? 'calibrated'}</span
          >{#if features.length}
            · {features.join(' + ')}{/if})
        {/each}.
        {#if allActiveCalibrated}
          Manual sheet axis/angle below are fallback only.
        {:else}
          Uncalibrated cameras use the manual fallback below.
        {/if}
      </p>
    {/if}

    <div class="grid min-w-0 grid-cols-1 gap-3 sm:grid-cols-2">
      <Field label={allActiveCalibrated ? 'Sheet tilt axis (fallback)' : 'Sheet tilt axis'}>
        <Select
          value={output.sheet_axis}
          options={SHEET_AXES}
          disabled={disabled || !output.live_resample || !output.deskew || allActiveCalibrated}
          formatLabel={(axis) => `Camera ${axis.toUpperCase()}`}
          onChange={(sheet_axis) => reportError(instrument.updateOutput({ sheet_axis }))}
        />
      </Field>
      <Field label={allActiveCalibrated ? 'Sheet angle (fallback, 90° = no skew)' : 'Sheet angle (90° = no skew)'}>
        <SpinBox
          value={output.sheet_angle_deg ?? 62}
          disabled={disabled || !output.live_resample || !output.deskew || allActiveCalibrated}
          onChange={(sheet_angle_deg) => reportError(instrument.updateOutput({ sheet_angle_deg }))}
          onEditStart={() => instrument.edits.hold()}
          min={1}
          max={90}
          step={1}
          bigStep={5}
          decimals={1}
          suffix="°"
          size="sm"
        />
      </Field>
    </div>
  </fieldset>

  {#if cameras.length > 0}
    <div class="border-t border-line pt-3">
      <p class="mb-2 text-xs font-medium text-fg-muted">Camera GPU preprocessing (runs before Live Resample)</p>
      <div class="grid min-w-0 grid-cols-1 gap-3 sm:grid-cols-2">
        {#each cameras as camera (camera.id)}
          {@const binY = camera.getProp('gpu_bin_y')}
          {@const binX = camera.getProp('gpu_bin_x')}
          {#if binY?.model instanceof EnumeratedModel}
            <Field label="{camera.id} GPU Bin Y">
              <Select
                model={binY.model as EnumeratedModel<string | number>}
                formatLabel={(v) => `${v}×`}
                disabled={disabled || binY.access !== 'rw'}
              />
            </Field>
          {/if}
          {#if binX?.model instanceof EnumeratedModel}
            <Field label="{camera.id} GPU Bin X">
              <Select
                model={binX.model as EnumeratedModel<string | number>}
                formatLabel={(v) => `${v}×`}
                disabled={disabled || binX.access !== 'rw'}
              />
            </Field>
          {/if}
        {/each}
      </div>
    </div>
  {/if}
</div>
