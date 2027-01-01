<script lang="ts">
  import { watch } from 'runed';

  import type { Instrument, StageCameraCalibration } from '$lib/core/model';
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
</script>

{#if calibrations === null}
  <p class="text-sm text-fg-muted">Reading…</p>
{:else if !calibrations.length}
  <p class="text-sm text-fg-muted">No stage-to-camera calibration has been solved on this instrument yet.</p>
{:else}
  <ul class="flex max-h-60 flex-col gap-2 overflow-y-auto text-sm">
    {#each calibrations as calibration (calibration.calibration_id)}
      <li class="flex flex-col gap-1 border-b border-line-faint pb-1.5 last:border-b-0 last:pb-0">
        <div class="flex items-center justify-between gap-2">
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
            <span class="truncate font-mono text-xs text-fg-muted">
              {calibration.calibration_id}{#if calibration.has_offsets}
                · offset{/if}
            </span>
          </div>
        </div>
      </li>
    {/each}
  </ul>
{/if}
