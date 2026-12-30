<script lang="ts">
  import type { Instrument } from '$lib/core/model';
  import { Button, Field, SpinBox } from '@voxel/kit';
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

  async function add(): Promise<void> {
    const task = await instrument.addStageCameraTask({
      volume_um: volumeUm,
      shift_um: shiftUm,
      spacing_um: spacingUm,
      dwell_time_ms: dwellMs
    });
    onAdded?.(task.id);
  }
</script>

<fieldset class="flex min-w-0 flex-col gap-3" {disabled}>
  <p class="text-sm text-fg-muted">
    Point at a bright target that looks different from every side. The task acquires it as five short X strips: where
    the stage is now, shifted along Y, Z and X, and once more where it started. Running it solves how the stage maps to
    each camera and shows the report.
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
  <Button variant="outline" class="self-start" {disabled} onclick={() => reportFailure(add())}>
    <Plus class="size-3.5" /> Calibration task
  </Button>
</fieldset>
