<script lang="ts">
  import { watch } from 'runed';

  import type { Instrument, StageCameraCalibration } from '$lib/core/model';
  import { Badge, Button } from '@voxel/kit';
  import { reportFailure } from '@voxel/kit/failures';

  interface Props {
    instrument: Instrument;
  }

  const { instrument }: Props = $props();

  // Read when the list appears and again whenever a run ends, since a run may have solved a new one.
  let calibrations = $state<StageCameraCalibration[] | null>(null);
  watch(
    () => instrument.busy,
    (busy) => {
      if (busy) return;
      reportFailure(
        instrument.stageCameraCalibrations().then((found) => {
          calibrations = found;
        })
      );
    }
  );

  function acquired(calibration: StageCameraCalibration): string {
    return calibration.acquired_at ? new Date(calibration.acquired_at).toLocaleString() : calibration.calibration_id;
  }

  function isActive(calibrationId: string): boolean {
    return Object.values(instrument.hal.detection).some(
      (det) => det.calibrated_pixel_size_um?.calibration_id === calibrationId
    );
  }
</script>

{#if calibrations === null}
  <p class="text-sm text-fg-muted">Reading…</p>
{:else if !calibrations.length}
  <p class="text-sm text-fg-muted">No stage-to-camera calibration has been solved on this instrument yet.</p>
{:else}
  <ul class="flex max-h-48 flex-col gap-1.5 overflow-y-auto text-sm">
    {#each calibrations as calibration (calibration.calibration_id)}
      <li class="flex items-center justify-between gap-2">
        <div class="flex min-w-0 flex-col">
          {#if calibration.report_url}
            <a
              href={calibration.report_url}
              target="_blank"
              rel="noopener"
              class="truncate rounded-sm hover:underline focus-visible:outline-2 focus-visible:outline-focus"
              >{acquired(calibration)}</a
            >
          {:else}
            <span class="truncate">{acquired(calibration)}</span>
          {/if}
          <span class="truncate font-mono text-xs text-fg-muted">{calibration.calibration_id}</span>
        </div>
        {#if isActive(calibration.calibration_id)}
          <Badge tone="success">Active</Badge>
        {:else}
          <Button
            variant="quiet"
            size="xs"
            disabled={instrument.busy || instrument.edits.pending}
            title="Accept this calibration's measured pixel sizes in config.yaml"
            onclick={() => reportFailure(instrument.acceptStageCameraCalibration(calibration.calibration_id))}
          >
            Accept
          </Button>
        {/if}
      </li>
    {/each}
  </ul>
{/if}
