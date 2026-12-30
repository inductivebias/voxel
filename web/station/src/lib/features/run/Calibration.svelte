<script lang="ts">
  import type { Instrument } from '$lib/core/model';
  import { Button, Checkbox, Field, SpinBox } from '@voxel/kit';
  import { reportFailure } from '@voxel/kit/failures';
  import { Plus } from '@voxel/kit/icons';

  interface Props {
    instrument: Instrument;
    disabled: boolean;
    onAdded?: (taskId: string) => void;
  }

  const { instrument, disabled, onAdded }: Props = $props();

  let volumeUm = $state(500);
  let shiftUm = $state(100);
  let spacingUm = $state(1);
  let dwellMs = $state(20);
  let cameraOffsets = $state(false);

  async function addStageCalibration(): Promise<void> {
    const task = await instrument.addStageCameraTask({
      volume_um: volumeUm,
      shift_um: shiftUm,
      spacing_um: spacingUm,
      dwell_time_ms: dwellMs,
      camera_offsets: cameraOffsets
    });
    onAdded?.(task.id);
  }

  async function addCameraOffsets(): Promise<void> {
    const task = await instrument.addCameraOffsetTask({
      volume_um: volumeUm,
      spacing_um: spacingUm,
      dwell_time_ms: dwellMs
    });
    onAdded?.(task.id);
  }
</script>

<fieldset class="flex min-w-0 flex-col gap-3" {disabled}>
  <p class="text-sm text-fg-muted">
    Point at a bright target that looks different from every side. A stage calibration acquires it as five short X
    strips: where the stage is now, shifted along Y, Z and X, and once more where it started. Running it solves how the
    stage maps to each camera and shows the report.
  </p>
  <p class="text-sm text-fg-muted">
    Camera offsets say where each camera looks relative to the profile's first. They need a target bright in every
    channel, and can be solved from a stage calibration's first strip or from a task of one strip.
  </p>
  <div class="grid grid-cols-2 gap-3 sm:grid-cols-4">
    <Field label="Volume X (µm)">
      <SpinBox value={volumeUm} onChange={(value) => (volumeUm = value)} min={1} step={50} size="sm" />
    </Field>
    <Field label="Shift (µm)">
      <SpinBox value={shiftUm} onChange={(value) => (shiftUm = value)} min={1} step={10} size="sm" />
    </Field>
    <Field label="Spacing (µm)">
      <SpinBox value={spacingUm} onChange={(value) => (spacingUm = value)} min={0.01} step={0.1} size="sm" />
    </Field>
    <Field label="Dwell (ms)">
      <SpinBox value={dwellMs} onChange={(value) => (dwellMs = value)} min={0.1} step={1} size="sm" />
    </Field>
  </div>
  <label class="flex items-center gap-2 text-sm">
    <Checkbox value={cameraOffsets} onChange={(checked) => (cameraOffsets = checked)} />
    Solve camera offsets with the stage calibration
  </label>
  <div class="flex flex-wrap gap-2">
    <Button variant="outline" {disabled} onclick={() => reportFailure(addStageCalibration())}>
      <Plus class="size-3.5" /> Stage calibration task
    </Button>
    <Button
      variant="outline"
      {disabled}
      onclick={() => reportFailure(addCameraOffsets())}
      title="One strip at the stage's position; the shift is not used"
    >
      <Plus class="size-3.5" /> Camera offset task
    </Button>
  </div>
</fieldset>
