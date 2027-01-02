<script lang="ts">
  import { watch } from 'runed';
  import { untrack } from 'svelte';

  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { getPageInstrument, getRegionSelection, getVoxelStation } from '$lib/context.svelte';
  import {
    type AcquisitionManifest,
    type AcquisitionStatus,
    type AcquisitionTask,
    type Compression,
    type CompressionShuffle,
    createAreaTask,
    createLineTask,
    createPositionTask,
    deviceReady,
    type DownscaleType,
    effectiveScanMode,
    forcedFreeRunCameras,
    type Instrument,
    isLoaded,
    type PlannedVolume,
    planningFov,
    freeRunTiming,
    type RunEtaState,
    scanTimingWarnings,
    taskKindLabel,
    updateRunEta,
    type ScaleLevel,
    type StageCameraCalibration,
    type VolumeStatus
  } from '$lib/core/model';
  import { planOverlap, prefs } from '$lib/core/prefs';
  import { formatSpatialValue, getSpatialUnit } from '$lib/core/spatial-units';
  import CalibrationReports from '$lib/features/run/CalibrationReports.svelte';
  import MetadataEditor from '$lib/features/run/MetadataEditor.svelte';
  import { acquisitionHref, deviceHref } from '$lib/navigation';
  import PageHeader from '$lib/shell/PageHeader.svelte';
  import { Badge, Button, Checkbox, CollapsibleSection, Field, Section, Select, SpinBox, TextBox } from '@voxel/kit';
  import { cn } from '@voxel/kit/cn';
  import { reportFailure } from '@voxel/kit/failures';
  import { displayName } from '@voxel/kit/format';
  import { ArrowRight, Check, ChevronDown, CircleAlert, Plus, TriangleAlert } from '@voxel/kit/icons';
  import * as Sortable from '@voxel/kit/sortable';

  import OutputProcessingControls from './OutputProcessingControls.svelte';

  type CheckTone = 'ok' | 'warn' | 'block';

  interface ReadyCheck {
    tone: CheckTone;
    text: string;
    link?: { label: string; href: string };
    action?: { label: string; run: () => void };
  }

  const TASK_ROUTE = '/stations/[stationId]/instruments/[instrumentId]/(open)/run/[taskId]';
  const LOCAL_STORE = '__local__';
  const COMPRESSIONS: Compression[] = ['blosc.lz4', 'blosc.zstd', 'zstd', 'lz4', 'gzip', 'none'];
  const COMPRESSION_LEVELS: ('auto' | number)[] = ['auto', 0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
  const COMPRESSION_SHUFFLES: ('auto' | CompressionShuffle)[] = ['auto', 'noshuffle', 'shuffle', 'bitshuffle'];
  const DOWNSCALE_TYPES: DownscaleType[] = ['gaussian', 'mean', 'min', 'max'];
  const PYRAMID_LEVELS: ScaleLevel[] = [0, 1, 2, 3, 4, 5, 6, 7];
  const STATUS: Record<
    AcquisitionStatus,
    { label: string; heading: string; tone: 'neutral' | 'success' | 'warning' | 'danger' }
  > = {
    preparing: { label: 'Preparing', heading: 'Acquisition preparing', tone: 'neutral' },
    running: { label: 'Running', heading: 'Acquisition running', tone: 'neutral' },
    completed: { label: 'Done', heading: 'Acquisition completed', tone: 'success' },
    failed: { label: 'Failed', heading: 'Acquisition failed', tone: 'danger' },
    cancelled: { label: 'Stopped', heading: 'Acquisition stopped', tone: 'neutral' },
    interrupted: { label: 'Interrupted', heading: 'Acquisition interrupted', tone: 'warning' }
  };
  const VOLUME_COLORS: Record<VolumeStatus, string> = {
    pending: 'bg-element-selected',
    running: 'bg-accent-fg',
    completed: 'bg-success-fg',
    failed: 'bg-danger-fg',
    cancelled: 'bg-fg-faint',
    skipped: 'bg-fg-faint'
  };
  const CHECK_ICONS: Record<CheckTone, typeof Check> = { ok: Check, warn: TriangleAlert, block: CircleAlert };
  const CHECK_COLORS: Record<CheckTone, string> = {
    ok: 'text-success-fg',
    warn: 'text-warning-fg',
    block: 'text-danger-fg'
  };
  const LINK =
    'inline-flex items-center gap-1 rounded-sm hover:text-fg hover:underline focus-visible:outline-2 focus-visible:outline-focus';
  const DETAILS =
    'grid grid-cols-[minmax(--spacing(20),max-content)_minmax(0,1fr)] gap-x-3 gap-y-1.5 text-sm text-fg [&>dt]:text-fg-muted';

  const app = getVoxelStation();
  const regionSelection = getRegionSelection();
  const selected = getPageInstrument();
  const instrumentId = $derived(selected.params.instrumentId);
  const routeParams = $derived(selected.params);
  const instrument = $derived(selected.open);
  const unit = $derived(getSpatialUnit(prefs.spatialUnit.get()));

  const saved = $derived(selected.saved);
  const savedState = $derived.by(() => {
    const info = app.discovery.instruments[instrumentId];
    return info && isLoaded(info.state) ? info.state.value : null;
  });
  const brokenFile = $derived(
    saved?.errorSource === 'config' ? 'config.yaml' : saved?.errorSource === 'state' ? 'state.json' : null
  );
  const opening = $derived(app.openingName === instrumentId || app.stationStatus === 'opening');
  const canOpen = $derived(
    app.stationStatus === 'idle' && app.openingName === null && !brokenFile && instrumentId in app.discovery.instruments
  );

  const tasks = $derived(instrument?.plan ?? savedState?.plan ?? []);
  const profiles = $derived(instrument?.imaging.profiles ?? savedState?.imaging.profiles ?? {});
  const locked = $derived(!instrument || instrument.busy || instrument.edits.pending);

  const preferenceKey = $derived(`${routeParams.stationId}/${routeParams.instrumentId}`);
  const excludedTaskIds = $derived(prefs.plan.excludedTasks.get()[preferenceKey] ?? []);
  const selectedTaskIds = $derived(tasks.filter((task) => !excludedTaskIds.includes(task.id)).map((task) => task.id));
  const selectedTaskSet = $derived(new Set(selectedTaskIds));
  const selectedVolumes = $derived(
    instrument?.plannedVolumes.filter((volume) => selectedTaskSet.has(volume.task)) ?? []
  );

  function selectTask(taskId: string, selected: boolean): void {
    const excluded = new Set(excludedTaskIds);
    if (selected) excluded.delete(taskId);
    else excluded.add(taskId);
    prefs.plan.excludedTasks.set({ ...prefs.plan.excludedTasks.get(), [preferenceKey]: [...excluded] });
  }
  const currentPosition = $derived.by(() => {
    const x = instrument?.stage.x.position?.value;
    const y = instrument?.stage.y.position?.value;
    return x != null && y != null && Number.isFinite(x) && Number.isFinite(y) ? { x, y } : null;
  });
  const currentZRange = $derived.by(() => {
    const preferred = prefs.plan.defaults.get()[preferenceKey]?.zRange;
    if (preferred) return preferred;
    const z = instrument?.stage.z.position?.value;
    return z != null && Number.isFinite(z) ? { start: z, end: z } : null;
  });
  const currentProfile = $derived(
    instrument?.activeProfileId ?? Object.keys(instrument?.imaging.profiles ?? {})[0] ?? null
  );
  const currentFov = $derived(
    currentProfile && instrument ? planningFov(instrument.profileFovs, [currentProfile]) : null
  );
  const areaBounds = $derived.by(() => {
    const preferred = regionSelection.bounds ?? prefs.plan.defaults.get()[preferenceKey]?.region;
    if (preferred) return preferred;
    if (!currentPosition || !currentFov) return null;
    return {
      minX: currentPosition.x - currentFov[0] / 2,
      maxX: currentPosition.x + currentFov[0] / 2,
      minY: currentPosition.y - currentFov[1] / 2,
      maxY: currentPosition.y + currentFov[1] / 2
    };
  });
  const canAddPosition = $derived(!locked && !!currentPosition && !!currentZRange && !!currentProfile);
  const canAddArea = $derived(!locked && !!areaBounds && !!currentZRange && !!currentProfile && !!currentFov);

  const capture = $derived(instrument?.activity.kind === 'capture' ? instrument.activity : null);
  const active = $derived(capture?.acquisition ?? null);
  const manifest = $derived(active ? (app.acquisitions.find((record) => record.id === active.id) ?? null) : null);
  const volume = $derived(manifest && active ? (manifest.volumes[active.volume_index] ?? null) : null);
  const framesTotal = $derived(volume ? framesOf(volume) : 0);
  const percent = $derived.by(() => {
    if (!manifest?.volumes.length || !active) return 0;
    const current = framesTotal ? Math.min(1, active.frames_captured / framesTotal) : 0;
    return Math.round(((active.volume_index + current) / manifest.volumes.length) * 100);
  });

  let nowMs = $state(Date.now());
  $effect(() => {
    if (!capture) return;
    nowMs = Date.now();
    const timer = setInterval(() => {
      nowMs = Date.now();
    }, 1000);
    return () => clearInterval(timer);
  });

  const elapsedSeconds = $derived.by(() => {
    if (!manifest) return 0;
    const started = Date.parse(manifest.started_at ?? manifest.created_at);
    if (!Number.isFinite(started)) return 0;
    return Math.max(0, (nowMs - started) / 1000);
  });

  const runProgress = $derived.by(() => {
    if (!manifest || !active) return null;
    const startedMs = Date.parse(manifest.started_at ?? manifest.created_at);
    if (!Number.isFinite(startedMs)) return null;
    const totalWeight = manifest.volumes.reduce((sum, item) => sum + framesOf(item), 0);
    if (totalWeight <= 0) return null;
    let doneWeight = 0;
    for (let i = 0; i < manifest.volumes.length; i++) {
      const vol = manifest.volumes[i];
      const weight = framesOf(vol);
      if (i < active.volume_index) {
        doneWeight += weight;
      } else if (i === active.volume_index) {
        const expected = instrument ? expectedCapturedFrames(instrument, vol) : weight;
        const frac = expected > 0 ? Math.min(1, active.frames_captured / expected) : 0;
        doneWeight += weight * frac;
      }
    }
    const plannedDurationS = instrument ? estimateSeconds(instrument, manifest.volumes) : null;
    return {
      runId: manifest.id,
      startedMs,
      completedVolumes: active.volume_index,
      totalVolumes: manifest.volumes.length,
      progress: doneWeight / totalWeight,
      plannedDurationS
    };
  });

  let etaState = $state<RunEtaState | null>(null);
  $effect(() => {
    const sample = runProgress;
    if (!sample) {
      etaState = null;
      return;
    }
    etaState = updateRunEta(
      untrack(() => etaState),
      { ...sample, nowMs: Date.now() }
    );
  });

  const remainingSeconds = $derived(etaState ? Math.max(0, (etaState.estimatedEndMs - nowMs) / 1000) : null);

  let lastRunId = $state<string | null>(null);
  const result = $derived(
    !capture && lastRunId ? (app.acquisitions.find((record) => record.id === lastRunId) ?? null) : null
  );
  watch(
    () => active?.id,
    (id) => {
      if (id) lastRunId = id;
    }
  );

  // The calibration a finished run solved: undefined when it held no calibration task, null when none was written.
  let calibration = $state<StageCameraCalibration | null | undefined>(undefined);
  let openedCalibrationRunId: string | null = null;
  watch(
    () => result?.id,
    (id) => {
      calibration = undefined;
      const target = instrument;
      const finishedRun = result;
      if (!id || !target || finishedRun?.status !== 'completed') return;
      const calibrationTasks = new Set(
        target.plan.filter((task) => task.kind === 'stage_camera_calibration').map((task) => task.id)
      );
      if (!finishedRun.volumes.some((item) => calibrationTasks.has(item.task))) return;
      reportFailure(
        target.stageCameraCalibrations().then((found) => {
          if (result?.id !== id) return;
          const matched = found.find((item) => item.run_id === id) ?? null;
          calibration = matched;
          if (matched?.report_url && openedCalibrationRunId !== id) {
            openedCalibrationRunId = id;
            window.open(matched.report_url, '_blank', 'noopener');
          }
        })
      );
    }
  );

  let store = $state(LOCAL_STORE);
  let root = $state('');
  let stage = $state(false);
  let path = $state(defaultPath());
  const remotes = $derived(instrument?.remoteStores ?? {});
  const roots = $derived<Record<string, string>>(store === LOCAL_STORE ? {} : (remotes[store]?.roots ?? {}));
  const destination = $derived(store === LOCAL_STORE ? path : `${store}:${root}/${path}`);

  let sampleOpen = $state(false);
  let destinationOpen = $state(false);
  let formatOpen = $state(false);
  let resampleOpen = $state(false);
  let calibrationReportsOpen = $state(false);
  let checksOpen = $state(true);

  const missing = $derived(
    instrument
      ? (instrument.metadataSchema?.required ?? []).filter((key) => isEmpty(instrument.state.metadata[key]))
      : []
  );
  const checks = $derived(instrument ? readyChecks(instrument) : []);
  const blockers = $derived(checks.filter((check) => check.tone === 'block').length);

  let starting = $state(false);
  let ignoreErrors = $state(false);
  let togglingPause = $state(false);
  const stripLabel = $derived(manifest?.volumes.some((item) => item.scan?.axis === 'x') ? 'X-strip' : 'volume');
  const pauseAction = $derived.by(() => {
    if (!manifest || !active || manifest.volumes.length <= 1 || active.phase === 'stopping') return null;
    const isPaused = active.phase === 'paused';
    const pending = Boolean(active.pause_requested);
    const resume = isPaused || pending;
    const onFinal = !resume && active.volume_index >= manifest.volumes.length - 1;
    const variant = isPaused ? ('default' as const) : ('outline' as const);
    let label = `Pause after ${stripLabel}`;
    let title = onFinal
      ? `Already on the final ${stripLabel}`
      : `Finish the current ${stripLabel} and pause before starting the next one`;
    if (isPaused) [label, title] = ['Continue scan', 'Continue to the next volume'];
    else if (pending) {
      [label, title] = [
        `Pausing after ${stripLabel} — Continue scan`,
        'Cancel the pending pause and keep scanning continuously'
      ];
    }
    if (togglingPause) label = resume ? 'Continuing…' : 'Pausing…';
    return { variant, disabled: togglingPause || onFinal, resume, label, title };
  });

  function defaultPath(): string {
    const date = new Date();
    const pad = (value: number) => String(value).padStart(2, '0');
    const stamp = `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`;
    return `${selected.params.instrumentId}/${stamp}`;
  }

  function pickStore(name: string): void {
    store = name;
    root = Object.values(name === LOCAL_STORE ? {} : (remotes[name]?.roots ?? {}))[0] ?? '';
  }

  function chunkEdge(level: ScaleLevel): number {
    return Math.max(64, 1 << level);
  }

  function framesOf(item: PlannedVolume): number {
    return item.scan
      ? Math.round((item.scan.end - item.scan.start) / item.scan.spacing)
      : Math.trunc((item.z_end - item.z_start) / item.z_step) + 1;
  }

  function finished(source: AcquisitionManifest): number {
    return source.volumes.filter((item) => item.status === 'completed').length;
  }

  function plural(count: number, word: string): string {
    return `${count} ${count === 1 ? word : `${word}s`}`;
  }

  function isEmpty(value: unknown): boolean {
    return value === undefined || value === null || value === '' || (Array.isArray(value) && !value.length);
  }

  function taskVolumes(taskId: string): number {
    return instrument?.plannedVolumes.filter((item) => item.task === taskId).length ?? 0;
  }

  function profileLabels(task: AcquisitionTask): string {
    return task.profiles.map((id) => profiles[id]?.label || displayName(id)).join(', ') || 'No profile';
  }

  function readyChecks(source: Instrument): ReadyCheck[] {
    const out: ReadyCheck[] = [];
    out.push(
      selectedVolumes.length
        ? {
            tone: 'ok',
            text: `${plural(selectedTaskIds.length, 'selected task')} → ${plural(selectedVolumes.length, 'volume')}`
          }
        : { tone: 'block', text: tasks.length ? 'No tasks selected' : 'No tasks planned' }
    );
    for (const device of source.devices.values()) {
      if (deviceReady(device)) continue;
      const href = deviceHref(routeParams, device.id);
      const reason = device.error || 'disconnected';
      out.push({ tone: 'block', text: `${displayName(device.id)}: ${reason}`, link: { label: 'Open device', href } });
    }
    out.push(
      missing.length
        ? {
            tone: 'block',
            text: `Sample: ${missing.map(displayName).join(', ')} is empty`,
            action: { label: 'Fill in', run: () => (sampleOpen = true) }
          }
        : { tone: 'ok', text: 'Sample info complete' }
    );
    // The backend records a run under a placeholder subject unless the entry has a letter or a digit.
    const subject = source.state.metadata.subject_id;
    if (!missing.includes('subject_id') && !(typeof subject === 'string' && /[A-Za-z0-9]/.test(subject))) {
      out.push({
        tone: 'warn',
        text: 'Subject ID has no letter or digit: the run will be recorded under a placeholder subject.',
        action: { label: 'Fill in', run: () => (sampleOpen = true) }
      });
    }
    if (source.activity.kind === 'preview') out.push({ tone: 'warn', text: 'Preview stops when the run starts.' });
    const wiring = source.hal.continuous_scan;
    if (wiring) {
      const seenWarnings = new Set<string>();
      const pushWarning = (task: AcquisitionTask, warning: string) => {
        const key = `${task.id}\0${warning}`;
        if (seenWarnings.has(key)) return;
        seenWarnings.add(key);
        out.push({
          tone: 'warn',
          text: warning,
          link: { label: 'Edit task', href: resolve(TASK_ROUTE, { ...routeParams, taskId: task.id }) }
        });
      };
      for (const task of tasks) {
        if (!selectedTaskSet.has(task.id) || !task.scan) continue;
        if (effectiveScanMode(task.scan, wiring) === 'free_run') {
          if (task.scan.dwell_time_ms == null) {
            out.push({
              tone: 'block',
              text: `Task ${tasks.indexOf(task) + 1}: free-run X-Scan needs a dwell time`,
              link: { label: 'Edit task', href: resolve(TASK_ROUTE, { ...routeParams, taskId: task.id }) }
            });
            continue;
          }
          for (const profileId of task.profiles) {
            const timing = freeRunTiming(
              task.scan.spacing,
              task.scan.dwell_time_ms,
              wiring.speed_tolerance,
              profileCameraIds(source, profileId).map((cameraId) => ({
                cameraId,
                rateLimitHz: cameraRateLimit(source, profileId, cameraId)
              }))
            );
            for (const warning of timing?.warnings ?? []) pushWarning(task, warning);
          }
          continue;
        }
        const forcedCams = forcedFreeRunCameras(source.hal, [
          ...new Set(task.profiles.flatMap((profileId) => profileCameraIds(source, profileId)))
        ]);
        if (forcedCams.length > 0) {
          out.push({
            tone: 'block',
            text: `Task ${tasks.indexOf(task) + 1}: TTL-triggered mode is unavailable because ${forcedCams.join(', ')} has free_run: true in config.yaml`,
            link: { label: 'Edit task', href: resolve(TASK_ROUTE, { ...routeParams, taskId: task.id }) }
          });
          continue;
        }
        for (const profileId of task.profiles) {
          const profile = profiles[profileId];
          const sync = profile?.sync[wiring.generator];
          if (!profile || !sync) continue;
          let period = sync.duration + sync.rest_time;
          if (task.scan.target_frame_rate_hz != null) {
            period = Math.max(
              1 / task.scan.target_frame_rate_hz,
              (sync.duration + wiring.rearm_margin_s + 1 / sync.sample_rate) * (1 + wiring.speed_tolerance)
            );
          } else if (task.scan.camera_rate_fraction != null) {
            continue;
          }
          const warnings = scanTimingWarnings(
            period,
            wiring.speed_tolerance,
            profileCameraIds(source, profileId).map((id) => {
              const device = source.devices.get(id);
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
                rateLimitHz: cameraRateLimit(source, profileId, id)
              };
            })
          );
          for (const warning of warnings) pushWarning(task, warning);
        }
      }
    }
    return out;
  }

  function profileCameraIds(source: Instrument, profileId: string): string[] {
    const channels = profiles[profileId]?.channels ?? [];
    return [...new Set(channels.map((id) => source.imaging.channels[id]?.detection).filter(Boolean))];
  }

  /** A camera's acquisition rate limit, known only while its profile is applied without divergent settings. */
  function cameraRateLimit(source: Instrument, profileId: string, cameraId: string): number | null {
    if (profileId !== source.activeProfileId) return null;
    const divergence = source.divergence.get(cameraId);
    if (divergence?.roiChanged || divergence?.changed.size) return null;
    const value = source.devices.get(cameraId)?.getProp('acquisition_rate_limit_hz')?.value;
    return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : null;
  }

  /** Free-run sweeps take one dwell time per plane; null for triggered volumes. */
  function freeRunSeconds(source: Instrument, item: PlannedVolume): number | null {
    if (effectiveScanMode(item.scan, source.hal.continuous_scan) !== 'free_run' || item.scan?.dwell_time_ms == null) {
      return null;
    }
    return (framesOf(item) * item.scan.dwell_time_ms) / 1000;
  }

  /** Expected captured frames for intra-volume progress (raw camera frames in free-run, planned frames otherwise). */
  function expectedCapturedFrames(source: Instrument, item: PlannedVolume): number {
    const planned = framesOf(item);
    const freeRunS = freeRunSeconds(source, item);
    if (freeRunS === null) return planned;
    const rates = profileCameraIds(source, item.profile)
      .map((id) => cameraRateLimit(source, item.profile, id))
      .filter((rate): rate is number => rate !== null);
    if (!rates.length) return planned;
    return Math.max(planned, Math.ceil(freeRunS * Math.max(...rates)));
  }

  function estimateSeconds(source: Instrument, volumes: readonly PlannedVolume[] = selectedVolumes): number {
    return volumes.reduce((total, item) => {
      const freeRunS = freeRunSeconds(source, item);
      if (freeRunS !== null) return total + freeRunS;
      let period = Math.max(
        0,
        ...Object.values(profiles[item.profile]?.sync ?? {}).map((signals) => signals.duration + signals.rest_time)
      );
      const wiring = source.hal.continuous_scan;
      const signals = wiring ? profiles[item.profile]?.sync[wiring.generator] : undefined;
      if (item.scan?.target_frame_rate_hz != null && wiring && signals) {
        period = Math.max(
          1 / item.scan.target_frame_rate_hz,
          (signals.duration + wiring.rearm_margin_s + 1 / signals.sample_rate) * (1 + wiring.speed_tolerance)
        );
      }
      return total + framesOf(item) * period;
    }, 0);
  }

  function estimateGb(source: Instrument): number | null {
    const { channels } = source.state.imaging;
    let megabytes = 0;
    for (const item of selectedVolumes) {
      const freeRunS = freeRunSeconds(source, item);
      for (const channelId of profiles[item.profile]?.channels ?? []) {
        const cameraId = channels[channelId]?.detection ?? '';
        const frameMb = source.cameras.get(cameraId)?.frameSizeMb?.value;
        if (typeof frameMb !== 'number') return null;
        // A free-running camera writes raw frames at its own rate for the whole sweep.
        let frames = framesOf(item);
        if (freeRunS !== null) {
          const rateHz = cameraRateLimit(source, item.profile, cameraId);
          if (rateHz === null) return null;
          frames = Math.ceil(freeRunS * rateHz);
        }
        megabytes += frames * frameMb;
      }
    }
    return megabytes / 1000;
  }

  function compressionRatio(output: Instrument['state']['output']): number {
    const level = output.compression_level ?? 3;
    if (output.compression === 'none' || level === 0) return 1;
    const t = (level - 1) / 8;
    let base: number;
    switch (output.compression) {
      case 'blosc.zstd':
        base = 0.38 - 0.13 * t;
        break;
      case 'zstd':
        base = 0.42 - 0.14 * t;
        break;
      case 'gzip':
        base = 0.44 - 0.12 * t;
        break;
      case 'blosc.lz4':
        base = 0.52 - 0.12 * t;
        break;
      case 'lz4':
        base = 0.58 - 0.08 * t;
        break;
    }
    const usesShuffle = output.compression.startsWith('blosc') || output.compression === 'lz4';
    if (usesShuffle && output.compression_shuffle === 'noshuffle') {
      base = Math.min(1, base * 1.2);
    }
    return base;
  }

  function pyramidOverhead(maxLevel: ScaleLevel): number {
    let factor = 1;
    for (let level = 1; level <= maxLevel; level++) {
      factor += 1 / 8 ** level;
    }
    return factor;
  }

  function estimateCompressedGb(source: Instrument): number | null {
    const raw = estimateGb(source);
    if (raw === null) return null;
    const { output } = source.state;
    return raw * compressionRatio(output) * pyramidOverhead(output.max_level);
  }

  function formatDuration(seconds: number): string {
    const minutes = Math.round(seconds / 60);
    if (minutes < 1) return `${Math.max(1, Math.round(seconds))} s`;
    return minutes < 60 ? `${minutes} min` : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
  }

  function formatClock(seconds: number): string {
    const total = Math.max(0, Math.round(seconds));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    const pad = (n: number) => String(n).padStart(2, '0');
    return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
  }

  function formatGb(gb: number | null): string {
    if (gb === null) return '—';
    return gb >= 1000 ? `${(gb / 1000).toFixed(1)} TB` : gb >= 10 ? `${Math.round(gb)} GB` : `${gb.toFixed(1)} GB`;
  }

  function storageLabel(source: AcquisitionManifest): string {
    const { path: written, remote } = source.storage;
    return remote ? `${remote.store}:${remote.root}/${written}` : written;
  }

  function taskAndProfile(source: AcquisitionManifest, item: PlannedVolume): string {
    const task = source.state_snapshot.plan.findIndex((candidate) => candidate.id === item.task) + 1;
    const profile = source.state_snapshot.imaging.profiles[item.profile]?.label || displayName(item.profile);
    return `Task ${task}, ${profile}`;
  }

  function reorderTasks(ordered: AcquisitionTask[]): void {
    if (!instrument || locked) return;
    reportFailure(instrument.reorderTasks(ordered.map(({ id }) => id)));
  }

  async function addAtCurrentPosition(): Promise<void> {
    const target = instrument;
    if (!target || !currentPosition || !currentZRange || !currentProfile || locked) return;
    const z = currentZRange;
    const task = createPositionTask([currentPosition], currentProfile, z);
    await target.addTask(task);
    const defaults = prefs.plan.defaults.get();
    if (!defaults[preferenceKey]) {
      prefs.plan.defaults.set({ ...defaults, [preferenceKey]: { zRange: z, overlap: { x: 0.1, y: 0.1 } } });
    }
    if (instrument === target) await goto(resolve(TASK_ROUTE, { ...routeParams, taskId: task.id }));
  }

  function scanTaskKind(candidate: {
    scan?: {
      axis?: string;
      overview?: boolean;
      strips?: unknown[] | null;
      y_stack?: unknown;
      z_stack?: unknown;
    } | null;
  }): 'overview' | 'scout_roi' | 'xyz_array' | 'xy_array' | 'line' | null {
    const scan = candidate.scan;
    if (!scan || scan.axis !== 'x') return null;
    if (scan.overview) return 'overview';
    if (scan.strips?.length) return 'scout_roi';
    if (scan.z_stack) return 'xyz_array';
    return scan.y_stack ? 'xy_array' : 'line';
  }

  async function addLine(kind: 'line' | 'xy_array' | 'xyz_array' = 'line'): Promise<void> {
    const target = instrument;
    const z = target?.stage.z.position?.value;
    if (!target || !currentPosition || z == null || !currentProfile || locked) return;
    const task = createLineTask({ ...currentPosition, z }, currentProfile, target.hal.continuous_scan?.axis ?? 'x');
    const isArray = kind !== 'line';
    const previous = [...target.plan].reverse().find((candidate) => scanTaskKind(candidate) === kind);
    if (isArray && previous?.scan) {
      task.scan = {
        ...previous.scan,
        strips: null,
        z_stack: null,
        overview: false,
        overview_pixel_um: undefined,
        overview_pixel_x_um: undefined,
        overview_pixel_y_um: undefined
      };
    }
    if (task.scan) {
      const wiring = target.hal.continuous_scan;
      const profile = target.imaging.profiles[currentProfile];
      const sync = profile?.sync[wiring?.generator ?? ''];
      task.scan.target_frame_rate_hz ??= sync ? 1 / (sync.duration + sync.rest_time) : 100;
      task.scan.camera_rate_fraction = null;
      if (wiring?.mode === 'free_run') {
        task.scan.dwell_time_ms ??= target.recommendedFreeRunDwellMs(
          [currentProfile],
          task.scan.spacing,
          task.scan.axis
        );
      }
      if (isArray) {
        const yStep = previous?.scan?.y_stack?.step ?? 500;
        task.scan.y_stack = { start: currentPosition.y, end: currentPosition.y + yStep, step: yStep };
      }
      if (kind === 'xyz_array') {
        const zStep = previous?.scan?.z_stack?.step ?? 200;
        task.scan.z_stack = { start: z, end: z + zStep, step: zStep };
      }
    }
    await target.addTask(task);
    if (instrument === target) await goto(resolve(TASK_ROUTE, { ...routeParams, taskId: task.id }));
  }

  async function addCalibration(): Promise<void> {
    const target = instrument;
    if (!target || !currentPosition || target.stage.z.position?.value == null || !currentProfile || locked) return;
    const spacingUm = 1;
    const task = await target.addStageCameraTask({
      volume_um: 500,
      shift_x_um: 100,
      shift_y_um: 220,
      shift_z_um: 90,
      spacing_um: spacingUm,
      dwell_time_ms: target.recommendedFreeRunDwellMs([currentProfile], spacingUm, 'x')
    });
    if (instrument === target) await goto(resolve(TASK_ROUTE, { ...routeParams, taskId: task.id }));
  }

  async function addOverview(): Promise<void> {
    const target = instrument;
    const z = target?.stage.z.position?.value;
    if (!target || !currentPosition || z == null || !currentProfile || locked) return;
    const task = createLineTask({ ...currentPosition, z }, currentProfile, target.hal.continuous_scan?.axis ?? 'x');
    const previous = [...target.plan].reverse().find((candidate) => scanTaskKind(candidate) === 'overview');
    task.save_2d_image = true;
    task.scan = previous?.scan
      ? {
          ...previous.scan,
          axis: 'x',
          start: currentPosition.x,
          end: currentPosition.x + 1000,
          strips: null,
          z_stack: null,
          overview: true,
          y_stack: {
            start: currentPosition.y,
            end: currentPosition.y + 500,
            step: previous.scan.y_stack?.step ?? 500,
            serpentine: previous.scan.y_stack?.serpentine ?? true
          }
        }
      : {
          axis: 'x',
          start: currentPosition.x,
          end: currentPosition.x + 1000,
          spacing: 10,
          dwell_time_ms: 1,
          runway_s: 1,
          overview: true,
          y_stack: { start: currentPosition.y, end: currentPosition.y + 500, step: 500, serpentine: true }
        };
    await target.addTask(task);
    if (instrument === target) await goto(resolve(TASK_ROUTE, { ...routeParams, taskId: task.id }));
  }

  async function addArea(): Promise<void> {
    const target = instrument;
    if (!target || !areaBounds || !currentZRange || !currentProfile || !currentFov || locked) return;
    const bounds = areaBounds;
    const z = currentZRange;
    const overlap = planOverlap(prefs.plan.defaults.get()[preferenceKey]?.overlap);
    const task = createAreaTask(bounds, overlap, currentProfile, z);
    await target.addTask(task);
    prefs.plan.defaults.set({
      ...prefs.plan.defaults.get(),
      [preferenceKey]: { region: { ...bounds }, zRange: z, overlap }
    });
    regionSelection.clear();
    if (instrument === target) await goto(resolve(TASK_ROUTE, { ...routeParams, taskId: task.id }));
  }

  async function start(source: Instrument): Promise<void> {
    const taskIds = [...selectedTaskIds];
    if (!taskIds.length) return;
    starting = true;
    try {
      const record = await source.startAcquisition({
        storage: store === LOCAL_STORE ? { path } : { path, remote: { store, root, stage } },
        task_ids: taskIds,
        // Unchecked defers to an option armed via POST /acquisition/options.
        continue_on_error: ignoreErrors || undefined
      });
      lastRunId = record.id;
    } catch (error) {
      reportFailure(error);
    } finally {
      starting = false;
    }
  }

  async function togglePause(source: Instrument, resume: boolean): Promise<void> {
    togglingPause = true;
    try {
      await (resume ? source.resumeAcquisition() : source.pauseAcquisition());
    } catch (error) {
      reportFailure(error);
    } finally {
      togglingPause = false;
    }
  }

  function newRun(): void {
    lastRunId = null;
    path = defaultPath();
  }
</script>

{#snippet volumes(source: AcquisitionManifest)}
  <ol class="flex flex-wrap gap-0.75" aria-label="Volumes">
    {#each source.volumes as item, index (index)}
      <li
        class={cn('size-2.5 rounded-xs', VOLUME_COLORS[item.status])}
        title={`Volume ${index + 1}: ${taskAndProfile(source, item)}, ${displayName(item.status)}`}
      ></li>
    {/each}
  </ol>
{/snippet}

<PageHeader items={[{ label: 'Run' }]} />

<div class="page-body">
  <div class="flex min-w-0 flex-col gap-7">
    {#if !instrument}
      <p class="text-sm text-fg-muted">
        {#if brokenFile}
          This instrument cannot open. <code>{brokenFile}</code> has issues.
          <a href={resolve('/stations/[stationId]/instruments/[instrumentId]/config', routeParams)} class={LINK}
            >Open Config<ArrowRight class="size-3" aria-hidden="true" /></a
          >
        {:else if opening}
          <span role="status">Opening the instrument…</span>
        {:else}
          Tasks read only until it opens.
          {#if canOpen}
            <button
              type="button"
              class="ml-1 rounded-sm px-1 hover:bg-element-hover hover:text-fg focus-visible:outline-2 focus-visible:outline-focus"
              onclick={() => reportFailure(app.launch(instrumentId))}>Open instrument</button
            >
          {/if}
        {/if}
      </p>
    {/if}

    <Section heading="Tasks">
      {#snippet trailing()}
        <span class="text-sm text-fg-muted tabular-nums">{selectedTaskIds.length} of {tasks.length} selected</span>
      {/snippet}
      <div class="flex flex-col gap-1.5" role="group" aria-label="Add task">
        <div class="flex flex-wrap items-center gap-1.5">
          <span class="w-24 shrink-0 text-xs font-medium text-fg-muted">Scans</span>
          <Button
            size="sm"
            variant="outline"
            disabled={!canAddPosition ||
              instrument?.stage.z.position?.value == null ||
              !instrument?.hal.continuous_scan}
            onclick={() => reportFailure(addLine())}
            title="Continuous encoder-paced sweep; the other axes remain stationary"
          >
            <Plus class="size-3.5" /> X-Scan
          </Button>
          <Button
            size="sm"
            variant="outline"
            disabled={!canAddPosition ||
              instrument?.stage.z.position?.value == null ||
              instrument?.hal.continuous_scan?.axis !== 'x'}
            onclick={() => reportFailure(addLine('xy_array'))}
            title="Repeat X sweeps at successive Y positions, holding Z fixed"
          >
            <Plus class="size-3.5" /> XY-Scan
          </Button>
          <Button
            size="sm"
            variant="outline"
            disabled={!canAddPosition ||
              instrument?.stage.z.position?.value == null ||
              instrument?.hal.continuous_scan?.axis !== 'x'}
            onclick={() => reportFailure(addLine('xyz_array'))}
            title="Repeat XY sweeps across stepped Z planes"
          >
            <Plus class="size-3.5" /> XYZ-Scan
          </Button>
        </div>
        <div class="flex flex-wrap items-center gap-1.5">
          <span class="w-24 shrink-0 text-xs font-medium text-fg-muted">Stepped</span>
          <Button
            size="sm"
            variant="outline"
            disabled={!canAddPosition}
            onclick={() => reportFailure(addAtCurrentPosition())}
          >
            <Plus class="size-3.5" /> Position
          </Button>
          <Button size="sm" variant="outline" disabled={!canAddArea} onclick={() => reportFailure(addArea())}>
            <Plus class="size-3.5" /> Area
          </Button>
        </div>
        <div class="flex flex-wrap items-center gap-1.5">
          <span class="w-24 shrink-0 text-xs font-medium text-fg-muted">Survey &amp; Cal</span>
          <Button
            size="sm"
            variant="outline"
            disabled={!canAddPosition ||
              instrument?.stage.z.position?.value == null ||
              instrument?.hal.continuous_scan?.axis !== 'x'}
            onclick={() => reportFailure(addOverview())}
            title="Fast 10 mm/s free-run XY overview sweep"
          >
            <Plus class="size-3.5" /> 2D overview
          </Button>
          <Button
            size="sm"
            variant="outline"
            disabled={!canAddPosition ||
              instrument?.stage.z.position?.value == null ||
              instrument?.hal.continuous_scan?.axis !== 'x'}
            onclick={() => reportFailure(addCalibration())}
            title="5-strip offset pattern (origin, +ΔY, +ΔZ, +ΔX, origin repeat) to solve stage-to-camera mapping"
          >
            <Plus class="size-3.5" /> Calibration
          </Button>
        </div>
      </div>
      {#if tasks.length}
        <Sortable.Root
          items={tasks}
          key={(task) => task.id}
          onReorder={reorderTasks}
          layout="vertical"
          class="flex flex-col gap-3 p-2"
          containerClass="-m-2"
        >
          {#snippet item(task: AcquisitionTask, index: number)}
            <Sortable.Item item={task} class="flex min-w-0 items-center frame-raised-link">
              <Sortable.Handle
                item={task}
                disabled={locked}
                class="mr-2 flex w-3 shrink-0 cursor-grab touch-none self-stretch overflow-hidden rounded-l-lg text-line-faint hover:bg-tint hover:text-fg-faint active:cursor-grabbing"
              >
                <span class="grip flex-1" aria-hidden="true"></span>
              </Sortable.Handle>
              <Checkbox
                value={selectedTaskSet.has(task.id)}
                onChange={(checked) => selectTask(task.id, checked)}
                disabled={locked || starting}
                aria-label={`Include Task ${index + 1} in acquisition`}
                title="Include this task in the next acquisition"
              />
              <a
                href={resolve(TASK_ROUTE, { ...routeParams, taskId: task.id })}
                class={cn(
                  'flex min-w-0 flex-1 flex-col gap-0.5 py-2 pr-2.5 pl-2 focus-visible:outline-2 focus-visible:outline-focus',
                  !selectedTaskSet.has(task.id) && 'opacity-50'
                )}
              >
                <span class="flex min-w-0 items-center gap-2">
                  <span class="min-w-0 flex-1 truncate text-base text-fg">Task {index + 1}</span>
                  {#if task.acquire_dark_frames}
                    <Badge tone="neutral">Dark ({task.dark_frame_count ?? 256})</Badge>
                  {/if}
                  <Badge>{taskKindLabel(task)}</Badge>
                  {#if instrument}
                    <span class="text-sm text-fg-muted tabular-nums">{plural(taskVolumes(task.id), 'volume')}</span>
                  {/if}
                </span>
                <span class="truncate text-sm text-fg-muted">{profileLabels(task)}</span>
              </a>
            </Sortable.Item>
          {/snippet}
        </Sortable.Root>
      {:else}
        <p class="px-2.5 text-sm text-fg-muted">No tasks.</p>
      {/if}
    </Section>

    {#if instrument}
      {@const output = instrument.state.output}
      <Section heading="Setup">
        <CollapsibleSection heading="Sample" bind:open={sampleOpen}>
          {#snippet trailing()}
            {#if missing.length}
              <span class="truncate text-sm text-danger-fg">{displayName(missing[0])} is empty</span>
            {/if}
          {/snippet}
          <fieldset class="min-w-0" disabled={Boolean(capture)}>
            <MetadataEditor {instrument} class="flex flex-col gap-3" />
          </fieldset>
        </CollapsibleSection>

        <CollapsibleSection heading="Destination" bind:open={destinationOpen}>
          {#snippet trailing()}
            <span class="truncate text-sm text-fg-muted">{store === LOCAL_STORE ? 'Local' : store}</span>
          {/snippet}
          <fieldset class="flex min-w-0 flex-col gap-3" disabled={Boolean(capture)}>
            <div class="grid grid-cols-1 gap-3 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto]">
              <Select
                prefix="Store"
                value={store}
                options={[LOCAL_STORE, ...Object.keys(remotes)]}
                formatLabel={(name) => (name === LOCAL_STORE ? 'Local' : name)}
                onChange={pickStore}
                class={store === LOCAL_STORE ? 'sm:col-span-3' : undefined}
              />
              {#if store !== LOCAL_STORE}
                <Select
                  prefix="Root"
                  value={root}
                  options={Object.values(roots)}
                  formatLabel={(name) => Object.keys(roots).find((label) => roots[label] === name) ?? name}
                  onChange={(name) => (root = name)}
                />
                <label
                  class="flex h-ui-sm items-center gap-2 text-base whitespace-nowrap text-fg"
                  title="Write to local scratch during the run, then upload to the destination"
                >
                  <Checkbox value={stage} onChange={(on) => (stage = on)} />
                  Stage upload
                </label>
              {/if}
            </div>
            <Field label="Path" id="run-path">
              <TextBox
                id="run-path"
                live
                value={path}
                placeholder="instrument/timestamp"
                onChange={(text) => (path = text)}
              />
            </Field>
          </fieldset>
        </CollapsibleSection>

        <CollapsibleSection heading="Format" bind:open={formatOpen}>
          {#snippet trailing()}
            <span class="truncate text-sm text-fg-muted">
              {output.compression}{output.compression !== 'none' ? ` L${output.compression_level ?? 3}` : ''}, pyramid L{output.max_level}
            </span>
          {/snippet}
          <fieldset class="grid min-w-0 grid-cols-1 gap-3 sm:grid-cols-3" disabled={Boolean(capture)}>
            <Field label="Compression">
              <Select
                value={output.compression}
                options={COMPRESSIONS}
                onChange={(compression) => reportFailure(instrument.updateOutput({ compression }))}
              />
            </Field>
            <Field label="Compression level">
              <Select
                value={output.compression_level ?? 'auto'}
                options={COMPRESSION_LEVELS}
                disabled={output.compression === 'none'}
                formatLabel={(level) => (level === 'auto' ? 'Auto (3)' : String(level))}
                onChange={(level) =>
                  reportFailure(instrument.updateOutput({ compression_level: level === 'auto' ? null : level }))}
              />
            </Field>
            <Field label="Shuffle">
              <Select
                value={output.compression_shuffle ?? 'auto'}
                options={COMPRESSION_SHUFFLES}
                disabled={!output.compression.startsWith('blosc') && output.compression !== 'lz4'}
                formatLabel={(mode) =>
                  mode === 'auto' ? 'Auto' : mode === 'noshuffle' ? 'No shuffle' : displayName(mode)}
                onChange={(mode) =>
                  reportFailure(instrument.updateOutput({ compression_shuffle: mode === 'auto' ? null : mode }))}
              />
            </Field>
            <Field label="Downscale">
              <Select
                value={output.downscale_type}
                options={DOWNSCALE_TYPES}
                formatLabel={displayName}
                onChange={(value) => reportFailure(instrument.updateOutput({ downscale_type: value }))}
              />
            </Field>
            <Field label="Pyramid level">
              <Select
                value={output.max_level}
                options={PYRAMID_LEVELS}
                formatLabel={(level) => `L${level}`}
                onChange={(level) => reportFailure(instrument.updateOutput({ max_level: level }))}
              >
                {#snippet trailing(level)}
                  <span class="text-fg-muted tabular-nums">{chunkEdge(level)}³</span>
                {/snippet}
              </Select>
            </Field>
            <Field label="Shard Z chunks">
              <SpinBox
                value={output.shard_z_chunks}
                onChange={(value) => instrument.updateOutput({ shard_z_chunks: value })}
                onEditStart={() => instrument.edits.hold()}
                min={1}
                step={1}
                size="sm"
              />
            </Field>
            <Field label="Batch Z shards">
              <SpinBox
                value={output.batch_z_shards}
                onChange={(value) => instrument.updateOutput({ batch_z_shards: value })}
                onEditStart={() => instrument.edits.hold()}
                min={1}
                step={1}
                size="sm"
              />
            </Field>
            <Field label="Target shard">
              <SpinBox
                value={output.target_shard_gb}
                onChange={(value) => instrument.updateOutput({ target_shard_gb: value })}
                onEditStart={() => instrument.edits.hold()}
                min={0.1}
                step={0.05}
                bigStep={0.25}
                decimals={2}
                suffix="GB"
                size="sm"
              />
            </Field>
          </fieldset>
        </CollapsibleSection>
        <CollapsibleSection heading="Live Resample" bind:open={resampleOpen}>
          {#snippet trailing()}
            <span class="truncate text-sm text-fg-muted">
              {output.live_resample ? (output.deskew ? 'Stage frame' : 'Camera frame') : 'Off'}
            </span>
          {/snippet}
          <OutputProcessingControls {instrument} disabled={Boolean(capture)} reportError={reportFailure} />
        </CollapsibleSection>
        <CollapsibleSection heading="Calibration reports" bind:open={calibrationReportsOpen}>
          {#snippet trailing()}
            <span class="truncate text-sm text-fg-muted">Stage to camera</span>
          {/snippet}
          <CalibrationReports {instrument} />
        </CollapsibleSection>
      </Section>
    {/if}
  </div>
</div>

<footer class="shrink-0 px-4 pt-4">
  <div class="max-w-4xl">
    {#if capture}
      <Section
        heading={active?.phase === 'paused' ? 'Paused' : 'Acquiring'}
        variant="raised"
        class="frame-docked-bottom"
      >
        {#snippet trailing()}
          {#if active}
            <Badge tone={active.phase === 'paused' || active.pause_requested ? 'warning' : 'neutral'}>
              {active.pause_requested ? `Pausing after ${stripLabel}` : displayName(active.phase)}
            </Badge>
          {/if}
          <span class="text-sm text-fg-muted tabular-nums">{percent}%</span>
        {/snippet}
        <progress
          class="h-1.5 w-full appearance-none overflow-hidden rounded-full bg-element-bg [&::-moz-progress-bar]:bg-accent-fg [&::-webkit-progress-bar]:bg-element-bg [&::-webkit-progress-value]:bg-accent-fg"
          value={percent}
          max="100"
          aria-label="Acquisition progress"
        ></progress>
        {#if instrument && manifest && active && volume}
          {@const stage = instrument.stage}
          <dl class={DETAILS}>
            <dt>Volume</dt>
            <dd>{active.volume_index + 1} of {manifest.volumes.length}</dd>
            <dt>Task</dt>
            <dd>{taskAndProfile(manifest, volume)}</dd>
            <dt>Frames</dt>
            <dd class="font-mono tabular-nums">{active.frames_captured} / {framesTotal}</dd>
            <dt>Elapsed</dt>
            <dd class="font-mono tabular-nums">{formatClock(elapsedSeconds)}</dd>
            <dt>Remaining</dt>
            <dd class="font-mono tabular-nums">
              {remainingSeconds === null ? '—' : `~${formatClock(remainingSeconds)}`}
            </dd>
            <dt>Position</dt>
            <dd class="font-mono tabular-nums">
              {stage.qualifiedLabel('x')}
              {formatSpatialValue(volume.x, unit.value)}, {stage.qualifiedLabel('y')}
              {formatSpatialValue(volume.y, unit.value)}, {stage.qualifiedLabel('z')}
              {formatSpatialValue(volume.z_start, unit.value)} to {formatSpatialValue(volume.z_end, unit.value)}
              {unit.label}
            </dd>
            {#if volume.scan}
              <dt>{volume.scan.axis.toUpperCase()} scan</dt>
              <dd>
                {formatSpatialValue(volume.scan.start, unit.value)}–{formatSpatialValue(volume.scan.end, unit.value)}
                {unit.label}, {volume.scan.spacing} µm sampling
              </dd>
            {/if}
            <dt>Writes to</dt>
            <dd class="font-mono wrap-anywhere">{storageLabel(manifest)}</dd>
          </dl>
          {@render volumes(manifest)}
          {#if pauseAction}
            <Button
              variant={pauseAction.variant}
              class="w-full"
              disabled={pauseAction.disabled}
              title={pauseAction.title}
              onclick={() => togglePause(instrument, pauseAction.resume)}
            >
              {pauseAction.label}
            </Button>
          {/if}
        {:else}
          <p class="text-sm text-fg-muted" role="status">Preparing the acquisition…</p>
        {/if}
      </Section>
    {:else if result}
      {@const diagnosticErrors =
        result.status === 'completed' &&
        result.continue_on_error &&
        result.volumes.some((item) => item.status === 'failed')}
      <Section
        heading={diagnosticErrors ? 'Diagnostic run finished' : STATUS[result.status].heading}
        variant="raised"
        class="frame-docked-bottom"
      >
        {#snippet trailing()}
          <Badge tone={diagnosticErrors ? 'warning' : STATUS[result.status].tone}
            >{diagnosticErrors ? 'Finished with errors' : STATUS[result.status].label}</Badge
          >
        {/snippet}
        {#if diagnosticErrors}
          <p class="text-sm text-warning-fg">
            Strip errors were logged and the scan continued. Failed strips retain their partial data; inspect
            diagnostics.json and History.
          </p>
        {/if}
        {#if result.failure}
          <p class="text-sm text-danger-fg">{result.failure.kind}: {result.failure.message}</p>
        {/if}
        <dl class={DETAILS}>
          <dt>Volumes</dt>
          <dd>{finished(result)} of {result.volumes.length} finished</dd>
          <dt>Writes to</dt>
          <dd class="font-mono wrap-anywhere">{storageLabel(result)}</dd>
        </dl>
        {@render volumes(result)}
        {#if calibration?.report_url}
          {@const calCams = calibration.cameras ?? []}
          {@const calAccepted =
            instrument != null &&
            (calCams.length > 0
              ? calCams.every(
                  (camId) =>
                    instrument.hal.detection[camId]?.calibrated_pixel_size_um?.calibration_id ===
                    calibration?.calibration_id
                )
              : Object.values(instrument.hal.detection).some(
                  (det) => det.calibrated_pixel_size_um?.calibration_id === calibration?.calibration_id
                ))}
          <div class="flex flex-col gap-2">
            <div class="flex flex-wrap items-center justify-between gap-2">
              <a href={calibration.report_url} target="_blank" rel="noopener" class={cn(LINK, 'text-sm')}
                >Open calibration report ({calibration.calibration_id})<ArrowRight
                  class="size-3"
                  aria-hidden="true"
                /></a
              >
              {#if instrument}
                {#if calAccepted}
                  <Badge tone="success">{calCams.length > 1 ? 'All cameras accepted' : 'Pixel sizes accepted'}</Badge>
                {:else}
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={locked || instrument.edits.pending}
                    title="Persist this calibration's measured sensor pixel sizes in config.yaml (overriding theoretical optics)"
                    onclick={() =>
                      calibration && reportFailure(instrument.acceptStageCameraCalibration(calibration.calibration_id))}
                  >
                    {calCams.length > 1
                      ? 'Accept all cameras'
                      : calCams.length === 1
                        ? `Accept ${displayName(calCams[0])}`
                        : 'Accept pixel sizes'}
                  </Button>
                {/if}
              {/if}
            </div>
            {#if instrument && calCams.length > 1}
              <div class="flex flex-wrap items-center gap-1.5">
                {#each calCams as camId (camId)}
                  {#if instrument.hal.detection[camId]?.calibrated_pixel_size_um?.calibration_id === calibration.calibration_id}
                    <Badge tone="success">{displayName(camId)} active</Badge>
                  {:else}
                    <Button
                      variant="quiet"
                      size="xs"
                      disabled={locked || instrument.edits.pending}
                      title={`Accept this calibration for ${displayName(camId)} only`}
                      onclick={() =>
                        calibration &&
                        reportFailure(instrument.acceptStageCameraCalibration(calibration.calibration_id, [camId]))}
                    >
                      Accept {displayName(camId)}
                    </Button>
                  {/if}
                {/each}
              </div>
            {/if}
          </div>
        {:else if calibration === null}
          <p class="text-sm text-warning-fg">
            The stage-to-camera calibration could not be solved from this run; the log says why. Run
            <code>vxl calibrate-stage</code> on the run folder to try again.
          </p>
        {/if}
        <a href={acquisitionHref(routeParams, result.id)} class={cn(LINK, 'self-start text-sm text-fg-muted')}
          >Open in History<ArrowRight class="size-3" aria-hidden="true" /></a
        >
        <Button class="w-full" onclick={newRun}>New run</Button>
      </Section>
    {:else}
      <Section heading="Ready to acquire?" variant="raised" class="frame-docked-bottom">
        {#snippet trailing()}
          {#if instrument}
            <button
              type="button"
              class={cn(
                'flex items-center gap-1 rounded-sm px-1.5 text-sm/5  focus-visible:outline-2 focus-visible:outline-focus',
                blockers ? 'bg-danger-tint text-danger-fg' : 'bg-success-tint text-success-fg'
              )}
              aria-expanded={checksOpen}
              title={checksOpen ? 'Hide the checks' : 'Show the checks'}
              onclick={() => (checksOpen = !checksOpen)}
            >
              {blockers ? plural(blockers, 'issue') : 'Ready'}
              <ChevronDown class={cn('size-3 transition-transform', checksOpen && 'rotate-180')} />
            </button>
          {:else}
            <Badge>Closed</Badge>
          {/if}
        {/snippet}
        {#if instrument}
          {#if checksOpen}
            <ul class="flex flex-col gap-1 border-b border-line-faint pb-2 text-sm">
              {#each checks as check, index (index)}
                {@const Icon = CHECK_ICONS[check.tone]}
                <li class={cn('flex min-w-0 items-center gap-2', check.tone === 'block' ? 'text-fg' : 'text-fg-muted')}>
                  <Icon class={cn('size-3.5 shrink-0', CHECK_COLORS[check.tone])} aria-hidden="true" />
                  {check.text}
                  {#if check.link}
                    <a href={check.link.href} class={cn(LINK, 'ml-auto shrink-0 text-fg-muted')}
                      >{check.link.label}<ArrowRight class="size-3" aria-hidden="true" /></a
                    >
                  {:else if check.action}
                    <button
                      type="button"
                      class="ml-auto shrink-0 rounded-sm text-fg-muted hover:text-fg hover:underline"
                      onclick={check.action.run}>{check.action.label}</button
                    >
                  {/if}
                </li>
              {/each}
            </ul>
          {/if}
          <dl class={DETAILS}>
            <dt>Volumes</dt>
            <dd>{selectedVolumes.length}</dd>
            <dt>Time</dt>
            <dd>{formatDuration(estimateSeconds(instrument))}</dd>
            <dt>Data</dt>
            <dd>
              {#if estimateGb(instrument) === null}
                —
              {:else if instrument.state.output.compression === 'none' || instrument.state.output.compression_level === 0}
                {formatGb(estimateCompressedGb(instrument))} ({formatGb(estimateGb(instrument))} raw)
              {:else}
                ~{formatGb(estimateCompressedGb(instrument))} est. ({formatGb(estimateGb(instrument))} raw)
              {/if}
            </dd>
            <dt>Writes to</dt>
            <dd class="font-mono wrap-anywhere">{destination}</dd>
          </dl>
        {:else}
          <p class="text-sm text-fg-muted">Starts once the instrument opens.</p>
        {/if}
        <label class="flex items-center gap-2 text-sm">
          <input
            type="checkbox"
            bind:checked={ignoreErrors}
            disabled={starting}
            aria-describedby="ignore-errors-help"
          />
          Ignore errors
        </label>
        <p id="ignore-errors-help" class="text-xs text-fg-muted">
          Continue with the next strip if one fails. Errors are still recorded; cleanup failures stop the run.
        </p>
        <Button
          class="w-full"
          disabled={!instrument || blockers > 0 || starting}
          onclick={() => instrument && start(instrument)}
        >
          {starting ? 'Starting…' : 'Start acquisition'}
        </Button>
      </Section>
    {/if}
  </div>
</footer>

<style>
  /* Tiny dots in the text color, like the knurled grip on a knob. The task handle uses them. */
  .grip {
    background-image: radial-gradient(circle, currentColor 0.5px, transparent 0.6px);
    background-size: 2px 2px;
  }
</style>
