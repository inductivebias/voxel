<script lang="ts">
  import { watch } from 'runed';

  import type { Instrument, StageCameraCalibration } from '$lib/core/model';
  import { Badge, Button } from '@voxel/kit';
  import { reportFailure } from '@voxel/kit/failures';
  import { displayName } from '@voxel/kit/format';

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

  function isCameraActive(calibrationId: string, cameraId: string): boolean {
    return instrument.hal.detection[cameraId]?.calibrated_pixel_size_um?.calibration_id === calibrationId;
  }

  function cameraNeedsKeystoneRefresh(calibration: StageCameraCalibration, cameraId: string): boolean {
    if (!calibration.has_keystone) return false;
    const cal = instrument.hal.detection[cameraId]?.calibrated_pixel_size_um;
    return cal?.calibration_id === calibration.calibration_id && cal.keystone == null;
  }

  function isAllActive(calibration: StageCameraCalibration): boolean {
    const cams = calibration.cameras ?? [];
    if (cams.length > 0) {
      return cams.every((camId) => isCameraActive(calibration.calibration_id, camId));
    }
    return Object.values(instrument.hal.detection).some(
      (det) => det.calibrated_pixel_size_um?.calibration_id === calibration.calibration_id
    );
  }

  function anyNeedsKeystoneRefresh(calibration: StageCameraCalibration): boolean {
    if (!calibration.has_keystone) return false;
    const cams = calibration.cameras ?? [];
    if (cams.length > 0) {
      return cams.some((camId) => cameraNeedsKeystoneRefresh(calibration, camId));
    }
    return Object.values(instrument.hal.detection).some(
      (det) =>
        det.calibrated_pixel_size_um?.calibration_id === calibration.calibration_id &&
        det.calibrated_pixel_size_um.keystone == null
    );
  }
</script>

{#if calibrations === null}
  <p class="text-sm text-fg-muted">Reading…</p>
{:else if !calibrations.length}
  <p class="text-sm text-fg-muted">No stage-to-camera calibration has been solved on this instrument yet.</p>
{:else}
  <ul class="flex max-h-60 flex-col gap-2 overflow-y-auto text-sm">
    {#each calibrations as calibration (calibration.calibration_id)}
      {@const cams = calibration.cameras ?? []}
      {@const allActive = isAllActive(calibration)}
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
          {#if cams.length <= 1}
            {@const singleCam = cams[0]}
            {#if allActive && !anyNeedsKeystoneRefresh(calibration)}
              <Badge tone="success">{singleCam ? `${displayName(singleCam)} active` : 'Active'}</Badge>
            {:else}
              <Button
                variant="quiet"
                size="xs"
                disabled={instrument.busy || instrument.edits.pending}
                title={allActive
                  ? 'Re-accept this calibration to populate its keystone model in config.yaml'
                  : singleCam
                    ? `Accept this calibration's measured pixel size for ${displayName(singleCam)}`
                    : "Accept this calibration's measured pixel sizes in config.yaml"}
                onclick={() =>
                  reportFailure(
                    instrument.acceptStageCameraCalibration(
                      calibration.calibration_id,
                      singleCam ? [singleCam] : undefined
                    )
                  )}
              >
                {allActive ? 'Re-accept' : singleCam ? `Accept ${displayName(singleCam)}` : 'Accept'}
              </Button>
            {/if}
          {:else if allActive && !anyNeedsKeystoneRefresh(calibration)}
            <Badge tone="success">All active</Badge>
          {:else}
            <Button
              variant="quiet"
              size="xs"
              disabled={instrument.busy || instrument.edits.pending}
              title={allActive
                ? 'Re-accept this calibration for all cameras to populate keystone models in config.yaml'
                : 'Accept this calibration for all cameras in this report (including inter-camera offset)'}
              onclick={() => reportFailure(instrument.acceptStageCameraCalibration(calibration.calibration_id))}
            >
              {allActive ? 'Re-accept all' : 'Accept all'}
            </Button>
          {/if}
        </div>
        {#if cams.length > 1}
          <div class="flex flex-wrap items-center gap-1.5">
            {#each cams as camId (camId)}
              {#if isCameraActive(calibration.calibration_id, camId) && !cameraNeedsKeystoneRefresh(calibration, camId)}
                <Badge tone="success">{displayName(camId)} active</Badge>
              {:else}
                {@const needsRefresh = cameraNeedsKeystoneRefresh(calibration, camId)}
                <Button
                  variant="quiet"
                  size="xs"
                  disabled={instrument.busy || instrument.edits.pending}
                  title={needsRefresh
                    ? `Re-accept this calibration for ${displayName(camId)} to populate its keystone model`
                    : `Accept this calibration for ${displayName(camId)} only`}
                  onclick={() =>
                    reportFailure(instrument.acceptStageCameraCalibration(calibration.calibration_id, [camId]))}
                >
                  {needsRefresh ? `Re-accept ${displayName(camId)}` : `Accept ${displayName(camId)}`}
                </Button>
              {/if}
            {/each}
          </div>
        {/if}
      </li>
    {/each}
  </ul>
{/if}
