<script lang="ts">
  import { page } from '$app/state';
  import { getInstrumentSelection, getNextRun, getVoxelStation } from '$lib/context.svelte';
  import { AreaCamera } from '$lib/core/device.svelte';
  import { Operator } from '$lib/core/operator.svelte';
  import {
    estimateCompressedBytes,
    formatClock,
    parseMarginFraction,
    profilePeriodSeconds,
    scanTimingWarnings
  } from '$lib/core/spim-timing';
  import {
    type Compression,
    type CompressionShuffle,
    type DownscaleType,
    SpimInstrument,
    SpimSession,
    type WriterSettings
  } from '$lib/core/spim.svelte';
  import type { Alert, KeyPath, MetadataField, MetadataSchema, SpecimenAxis, StorageSpec } from '$lib/core/types';
  import { Quantity } from '$lib/core/utils/quantity';
  import { StopConfirm } from '$lib/features/live/ActivityButton.svelte';
  import { SPATIAL_UNITS } from '$lib/features/run/StageNumericField.svelte';
  import { LEVEL_ICONS } from '$lib/ui/levels';
  import { OperatorName } from '$lib/ui/operator.svelte';
  import { Prefs } from '$lib/ui/prefs';
  import { Button, Checkbox, Dialog, Field, NumberBox, RadioList, Section, Select, Spinner, TextBox } from '@voxel/kit';
  import { reportFailure } from '@voxel/kit/failures';
  import { displayName } from '@voxel/kit/format';
  import { Check, ChevronDown, Folder, RefreshCw } from '@voxel/kit/icons';

  const AXES: SpecimenAxis[] = ['x', 'y', 'z'];
  const LOCAL = 'local';
  const COMPRESSIONS: Compression[] = ['blosc.lz4', 'blosc.zstd', 'zstd', 'lz4', 'gzip', 'none'];
  const COMPRESSION_LEVELS: ('auto' | number)[] = ['auto', 0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
  const COMPRESSION_SHUFFLES: ('auto' | CompressionShuffle)[] = ['auto', 'noshuffle', 'shuffle', 'bitshuffle'];
  const DOWNSCALES: DownscaleType[] = ['gaussian', 'mean', 'min', 'max'];
  const LEVELS = [0, 1, 2, 3, 4, 5, 6, 7];
  // The label column is as wide as its longest label; the last column holds the chevrons of rows that open a dialog.
  const FACT_LIST = '-mx-1.5 grid grid-cols-[fit-content(12rem)_minmax(0,1fr)_auto] gap-x-3 gap-y-0.5 text-sm';
  const FACTS = 'col-span-full grid grid-cols-subgrid px-1.5 py-0.5 [&>:last-child]:col-span-2';
  // From 48rem wide, the button moves to the right of the facts, at the bottom.
  const BODY = 'grid gap-2 @[48rem]/run-card:grid-cols-[minmax(0,1fr)_14rem] @[48rem]/run-card:gap-x-6';
  const LEFT = 'flex min-w-0 flex-col gap-2';

  const station = getVoxelStation();
  const selection = getInstrumentSelection();
  const name = $derived(page.params.instrument ?? '');
  const spim = $derived(selection.instrument instanceof SpimInstrument ? selection.instrument : undefined);
  const session = $derived(selection.session instanceof SpimSession ? selection.session : undefined);
  const tasks = $derived(spim?.state.get('plan') ?? []);
  const writer = $derived(spim?.state.get('writer'));
  const darkfieldFrames = $derived(spim?.state.get('darkfield_frames') ?? 0);
  const darkfieldThresholdS = $derived(spim?.state.get('darkfield_post_scan_threshold_s') ?? 600);
  const canUpdateDarkfield = $derived(session?.interface?.operations?.['update_darkfield'] !== undefined);
  const acquisition = $derived(session?.acquisition);
  const unit = $derived(SPATIAL_UNITS[Prefs.spatialUnit.get()]);
  const stores = $derived(station.stores);

  const next = getNextRun();
  let open = $state<'destination' | 'format' | 'metadata' | null>(null);
  let starting = $state(false);
  let togglingPause = $state(false);
  let continueOnError = $state(false);
  let nowMs = $state(Date.now());
  let startedFallbackMs = $state<number | null>(null);

  $effect(() => {
    if (!acquisition) {
      startedFallbackMs = null;
      return;
    }
    nowMs = Date.now();
    if (startedFallbackMs === null) startedFallbackMs = nowMs;
    const timer = setInterval(() => {
      nowMs = Date.now();
    }, 1000);
    return () => clearInterval(timer);
  });

  const elapsedSeconds = $derived.by(() => {
    if (!acquisition) return 0;
    const started = acquisition.started_at ? Date.parse(acquisition.started_at) : (startedFallbackMs ?? nowMs);
    if (!Number.isFinite(started)) return 0;
    return Math.max(0, (nowMs - started) / 1000);
  });

  const remainingSeconds = $derived.by(() => {
    if (!acquisition || elapsedSeconds < 2) return null;
    const visits = station.lastRun?.visits ?? [];
    if (visits.length > 0) {
      let totalFrames = 0;
      let doneFrames = 0;
      for (let i = 0; i < visits.length; i++) {
        const progress = visits[i]?.progress;
        const planned = progress?.[1] ?? 0;
        if (planned <= 0) continue;
        totalFrames += planned;
        if (i < acquisition.visit) doneFrames += planned;
        else if (i === acquisition.visit) doneFrames += Math.min(planned, progress?.[0] ?? 0);
      }
      if (totalFrames > 0 && doneFrames > 0) {
        return Math.max(0, elapsedSeconds * ((totalFrames - doneFrames) / doneFrames));
      }
    }
    if (acquisition.visit > 0 && acquisition.visits > acquisition.visit) {
      return Math.max(0, elapsedSeconds * ((acquisition.visits - acquisition.visit) / acquisition.visit));
    }
    return null;
  });

  const canPause = $derived(
    Boolean(
      acquisition &&
      acquisition.visits > 1 &&
      !acquisition.stopping &&
      (acquisition.paused !== undefined || session?.interface?.operations?.['pause_acquisition'] !== undefined)
    )
  );
  const pauseAction = $derived.by(() => {
    if (!acquisition || !canPause) return null;
    const isPaused = Boolean(acquisition.paused);
    const pending = Boolean(acquisition.pause_requested);
    const resume = isPaused || pending;
    const onFinal = !resume && acquisition.visit >= acquisition.visits - 1;
    const stripLabel = spim?.config?.scan.axis === 'x' ? 'X-strip' : 'volume';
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
    return {
      variant: isPaused ? ('default' as const) : ('secondary' as const),
      disabled: togglingPause || onFinal,
      resume,
      label,
      title
    };
  });

  async function togglePause(resume: boolean): Promise<void> {
    if (!session) return;
    togglingPause = true;
    try {
      await (resume ? session.resumeAcquisition() : session.pauseAcquisition());
    } catch (error) {
      reportFailure(error);
    } finally {
      togglingPause = false;
    }
  }
  // The station's metadata forms by name, and the form as the Metadata dialog holds it until Save.
  let forms = $state<Record<string, { path: string; schema: MetadataSchema }>>({});
  let formPick = $state('');
  const formPath = $derived(spim?.metadataForm ?? '');
  const nameOf = (path: string): string =>
    Object.entries(forms).find(([, form]) => form.path === path)?.[0] ?? path.split('.').at(-1) ?? '–';
  const formName = $derived(nameOf(formPath));

  // Each field that holds a value, as `group.field` inside a group, with its title and default.
  const leavesOf = (schema: MetadataSchema | undefined): Map<string, { title: string; default: unknown }> => {
    const found = new Map<string, { title: string; default: unknown }>();
    const resolve = (field: MetadataField): MetadataField =>
      field.$ref ? (schema?.$defs?.[field.$ref.split('/').at(-1) ?? ''] ?? field) : field;
    for (const [key, raw] of Object.entries(schema?.properties ?? {})) {
      const field = resolve(raw);
      if (!field.properties) found.set(key, { title: field.title ?? key, default: field.default });
      else
        for (const [inner, innerField] of Object.entries(field.properties))
          found.set(`${key}.${inner}`, {
            title: `${displayName(key)}, ${innerField.title ?? displayName(inner)}`,
            default: innerField.default
          });
    }
    return found;
  };
  // What the picked form changes: the fields it drops, with how many tasks hold a value in each, and those it adds.
  const formChange = $derived.by(() => {
    const now = leavesOf(session?.metadataSchema);
    const next = leavesOf(Object.values(forms).find((form) => form.path === formPick)?.schema);
    const valueAt = (metadata: Record<string, unknown>, path: string): unknown =>
      path.split('.').reduce<unknown>((at, key) => (at as Record<string, unknown> | undefined)?.[key], metadata);
    const filled = (value: unknown): boolean =>
      value !== undefined && value !== null && value !== '' && !(Array.isArray(value) && value.length === 0);
    return {
      dropped: [...now]
        .filter(([path]) => !next.has(path))
        .map(([path, field]): [string, string] => {
          const count = tasks.filter((task) => filled(valueAt(task.metadata, path))).length;
          return [field.title, count === 1 ? '1 task has a value' : `${count} tasks have a value`];
        }),
      added: [...next]
        .filter(([path]) => !now.has(path))
        .map(([, field]): [string, string] => [
          field.title,
          field.default === undefined ? '–' : JSON.stringify(field.default)
        ])
    };
  });
  $effect(() => {
    void station.metadataForms().then((found) => (forms = found), reportFailure);
  });

  function openMetadata(): void {
    formPick = formPath;
    open = 'metadata';
  }

  async function saveMetadata(): Promise<void> {
    open = null;
    if (formPick && formPick !== formPath) await reportFailure(session?.setMetadataForm(formPick));
  }

  const storage = $derived(next.storage);
  const store = $derived(storage.remote?.store ?? LOCAL);
  const roots = $derived(stores[store]?.roots ?? {});
  const pick = (spec: StorageSpec): void => {
    reportFailure(session?.setStorage(spec));
  };
  const storageAlerts = $derived(session?.alertsUnder(['storage']) ?? []);
  const checking = $derived(session?.storageChecking ?? false);
  const spaces = $derived(session?.storageSpace ?? []);
  const sizeText = (bytes: number): string =>
    bytes >= 1e12 ? `${(bytes / 1e12).toFixed(2)} TB` : `${(bytes / 1e9).toFixed(1)} GB`;
  const dataBytes = $derived(spaces.reduce((total, space) => total + space.raw_bytes, 0));
  const compressedBytes = $derived(writer && dataBytes > 0 ? estimateCompressedBytes(dataBytes, writer) : dataBytes);
  const tooBig = $derived(storageAlerts.some((alert) => alert.code === 'storage.space'));

  function checkStorage(): void {
    reportFailure(session?.refreshStorageCheck());
  }

  const run = $derived(station.lastRun);

  const volumes = $derived(session?.plannedVolumes.length ?? 0);
  // What stops Start: the alerts at error or worse, no tasks, and no operator. A task's alert names that task, with
  // its id taken off the front of the message. `loc` is where the problem is fixed.
  const problems = $derived.by((): { task?: string; loc: KeyPath; text: string; level: Alert['level'] }[] => {
    if (!session) return [];
    const tasks = session.instrument.state.get('plan') ?? [];
    return [
      ...(tasks.length === 0 ? [{ loc: ['plan'], text: 'No tasks planned', level: 'error' as const }] : []),
      ...session.alerts
        .filter((alert) => alert.level !== 'warning')
        .map((alert) => {
          const task =
            alert.loc[0] === 'plan' && typeof alert.loc[1] === 'number' ? tasks[alert.loc[1]]?.id : undefined;
          const text = task && alert.msg.startsWith(`${task}: `) ? alert.msg.slice(task.length + 2) : alert.msg;
          return { task, loc: alert.loc, text, level: alert.level };
        }),
      ...(Operator.name ? [] : [{ loc: ['operator'], text: 'No name given', level: 'error' as const }])
    ];
  });
  const storageLabel = (spec: StorageSpec | undefined, folder?: string): string => {
    if (!spec) return '–';
    const place = spec.remote ? `${spec.remote.store}:${spec.remote.root}` : 'Local';
    return folder ? `${place}/${folder}` : place;
  };
  const ready = $derived(session !== undefined && problems.length === 0 && session.planFingerprint != null);
  // A task's problems show on its card, and the operator's at its row; the card lists the rest.
  const otherProblems = $derived(problems.filter((problem) => !problem.task && problem.loc[0] !== 'operator'));
  const timingWarnings = $derived.by((): { taskId: string; text: string }[] => {
    const config = spim?.config;
    const profiles = spim?.state.get('profiles');
    if (!config || !profiles || !session) return [];
    const margin = parseMarginFraction(config.scan.margin, 0.05);
    const seen = new Set<string>();
    const out: { taskId: string; text: string }[] = [];
    for (const task of tasks) {
      for (const profileId of task.profiles) {
        const profile = profiles[profileId];
        if (!profile) continue;
        const period = profilePeriodSeconds(profile, config);
        if (period === null) continue;
        const cameraIds = [...new Set(Object.values(profile.channels).flatMap((byCamera) => Object.keys(byCamera)))];
        const warnings = scanTimingWarnings(
          period,
          margin,
          cameraIds.map((id) => {
            const device = session.device(id, AreaCamera);
            const propExposure = profile.props[id]?.exposure_time_ms;
            const propMode = profile.props[id]?.sensor_mode;
            return {
              cameraId: id,
              exposureMs:
                typeof propExposure === 'number' ? propExposure : (device?.value<number>('exposure_time_ms') ?? null),
              sensorMode: typeof propMode === 'string' ? propMode : (device?.value<string>('sensor_mode') ?? null),
              rateLimitHz: profileId === session.activeProfile ? (device?.acquisitionRateLimitHz ?? null) : null
            };
          })
        );
        for (const text of warnings) {
          const key = `${task.id}\0${text}`;
          if (seen.has(key)) continue;
          seen.add(key);
          out.push({ taskId: task.id, text });
        }
      }
    }
    return out;
  });
  const RESULTS = { completed: 'Completed', cancelled: 'Stopped', interrupted: 'Interrupted', failed: 'Failed' };

  // A check shows on the copy button for a moment after a copy.
  let copied = $state(false);
  let copiedTimer: ReturnType<typeof setTimeout> | undefined;
  function copyPath(path: string): void {
    void navigator.clipboard.writeText(path);
    copied = true;
    clearTimeout(copiedTimer);
    copiedTimer = setTimeout(() => (copied = false), 1500);
  }

  /** The stage position of the visit that runs now: its stop on the tiled axes and its task's span on the scan axis. */
  const position = $derived.by(() => {
    const volume = acquisition ? session?.plannedVolumes[acquisition.visit] : undefined;
    const task = tasks.find((candidate) => candidate.id === volume?.task);
    const scan = spim?.config?.scan.axis;
    if (!volume || !task) return '–';
    const shown = (value: number) => (value / unit.scale).toFixed(unit.decimals);
    const parts = AXES.map((axis) =>
      axis === scan
        ? `${axis.toUpperCase()} ${shown(task.region.bounds[0])} to ${shown(task.region.bounds[1])}`
        : `${axis.toUpperCase()} ${shown(volume.at[axis] ?? 0)}`
    );
    return `${parts.join(', ')} ${unit.label}`;
  });

  function setWriter(fields: Partial<WriterSettings>): void {
    reportFailure(session?.updateWriterSettings(fields));
  }

  const activeProfile = $derived(
    session?.activeProfile ? spim?.state.get('profiles')?.[session.activeProfile] : undefined
  );
  const activePeriod = $derived(
    activeProfile && spim?.config ? profilePeriodSeconds(activeProfile, spim.config) : null
  );
  const activeRateHz = $derived(activePeriod && activePeriod > 0 ? 1 / activePeriod : undefined);
  const activeCameras = $derived(
    activeProfile
      ? [...new Set(Object.values(activeProfile.channels).flatMap((byCamera) => Object.keys(byCamera)))]
      : []
  );

  function setFrameRateHz(hz: number): void {
    if (!session || !activeProfile || !Number.isFinite(hz) || hz <= 0) return;
    for (const [generator, timeline] of Object.entries(activeProfile.timelines)) {
      const sampleRateHz = Quantity.parse(timeline.sample_rate)?.in('Hz');
      const duration =
        sampleRateHz && sampleRateHz > 0
          ? `${Number(((Math.max(1, Math.round(sampleRateHz / hz)) / sampleRateHz) * 1000).toFixed(6))} ms`
          : `${Number((1000 / hz).toFixed(4))} ms`;
      reportFailure(session.setGeneratorTimeline(generator, { ...timeline, duration }));
    }
  }

  function setExposureMs(cameraId: string, ms: number): void {
    if (!session || !Number.isFinite(ms) || ms <= 0) return;
    const device = session.device(cameraId, AreaCamera);
    if (!device) return;
    reportFailure(
      device.set({ exposure_time_ms: ms }).then(() => session.saveToProfile(cameraId, ['exposure_time_ms']))
    );
  }

  function setCameraProp(cameraId: string, prop: string, value: unknown): void {
    if (!session) return;
    const device = session.device(cameraId, AreaCamera);
    if (!device) return;
    reportFailure(device.set({ [prop]: value }).then(() => session.saveToProfile(cameraId, [prop])));
  }

  async function start(): Promise<void> {
    if (!session) return;
    starting = true;
    try {
      await session.startAcquisition(next.name.trim() || null, session.planFingerprint, {
        continue_on_error: continueOnError
      });
      next.name = '';
    } catch (error) {
      reportFailure(error);
    } finally {
      starting = false;
    }
  }
</script>

{#snippet row(
  label: string,
  value: string,
  onclick: () => void,
  disabled = false,
  problem = '',
  path = false,
  busy = '',
  note = ''
)}
  <button
    type="button"
    class="col-span-full grid w-full cursor-pointer grid-cols-subgrid items-start rounded-sm px-1.5 py-0.5 text-left hover:bg-element-hover focus-visible:outline-2 focus-visible:outline-focus disabled:cursor-default disabled:hover:bg-transparent"
    title={problem || undefined}
    {disabled}
    {onclick}
  >
    <span class="flex items-center justify-between gap-1.5 text-fg-muted">
      {label}
      {#if busy}
        <Spinner class="size-3" aria-label={busy} />
      {:else if problem}
        {@const Icon = LEVEL_ICONS.error}
        <Icon class="size-3 text-danger-fg" aria-hidden="true" />
        <span class="sr-only">{problem}</span>
      {/if}
    </span>
    <span class="flex min-w-0 flex-col">
      <!-- A muted line above the value, such as Staged before the place a run uploads to -->
      {#if note}<span class="text-fg-muted">{note}</span>{/if}
      <span class={['wrap-anywhere', path && 'font-mono']}
        >{#each value.split(/(?<=[/_])/) as part, i (i)}{part}<wbr />{/each}</span
      >
    </span>
    <ChevronDown class="size-3.5 -rotate-90 self-center text-fg-muted" aria-hidden="true" />
  </button>
{/snippet}

{#snippet squares(states: string[])}
  <ol class="flex flex-wrap gap-0.75" aria-label="Volumes">
    {#each states as state, index (index)}
      <li class={['size-2.5 rounded-xs', state]}></li>
    {/each}
  </ol>
{/snippet}

{#snippet destination()}
  <Field.Rows>
    <Field.Row label="Store">
      <Select
        aria-label="Store"
        value={store}
        options={[LOCAL, ...Object.keys(stores)]}
        formatLabel={(option) => (option === LOCAL ? 'Local' : option)}
        onChange={(option) =>
          pick({
            remote:
              option === LOCAL
                ? null
                : {
                    store: option,
                    root: Object.values(stores[option]?.roots ?? {})[0] ?? '',
                    stage: storage.remote?.stage ?? false
                  }
          })}
      />
    </Field.Row>
    {#if store !== LOCAL}
      <Field.Row label="Root">
        <Select
          aria-label="Root"
          value={storage.remote?.root ?? ''}
          options={Object.values(roots)}
          formatLabel={(value) => Object.keys(roots).find((label) => roots[label] === value) ?? value}
          onChange={(value) => storage.remote && pick({ remote: { ...storage.remote, root: value } })}
        />
      </Field.Row>
      <Field.Row label="Stage upload" controlsClass="min-h-ui-sm items-center *:grow-0 *:basis-auto">
        <Checkbox
          value={storage.remote?.stage ?? false}
          onChange={(value) => storage.remote && pick({ remote: { ...storage.remote, stage: value } })}
          aria-label="Stage upload"
        />
      </Field.Row>
    {/if}
    <Field.Row label="Name">
      <TextBox
        live
        aria-label="Run name"
        value={next.name}
        placeholder="None"
        onChange={(value) => (next.name = value)}
      />
    </Field.Row>
    <Field.Row label="Folder">
      <!-- A break may come after each _, and anywhere in a part that is still too long. -->
      <span class="min-w-0 py-0.5 font-mono wrap-anywhere text-fg-muted">
        {#each (next.folders?.run ?? '').split(/(?<=_)/) as part, i (i)}{part}<wbr />{/each}
      </span>
    </Field.Row>
    <!-- Always shown, so a check that starts or ends does not change the dialog's height. -->
    <Field.Row label="Access" controlsClass="flex-nowrap">
      <div class="flex items-start gap-1">
        <ul class="flex min-w-0 flex-1 flex-col">
          {#if checking}
            <li class="flex min-h-ui-sm items-center gap-2 text-fg-muted">
              <Spinner class="size-3.5 shrink-0" aria-hidden="true" />
              Checking…
            </li>
          {:else if storageAlerts.length === 0}
            <li class="flex min-h-ui-sm items-center gap-2">
              <Check class="size-3.5 shrink-0 text-success-fg" aria-hidden="true" />
              No problems found
            </li>
          {:else}
            {#each storageAlerts as alert, index (index)}
              {@const Icon = LEVEL_ICONS[alert.level]}
              <li class="flex min-h-ui-sm items-center gap-2 text-danger-fg">
                <Icon class="size-3.5 shrink-0" aria-hidden="true" />
                <span class="min-w-0 flex-1">{alert.msg}</span>
              </li>
            {/each}
          {/if}
        </ul>
        <Button
          variant="quiet"
          size="icon-sm"
          class="shrink-0"
          title="Check again"
          aria-label="Check again"
          disabled={checking}
          onclick={checkStorage}
        >
          <RefreshCw class="size-3.5" aria-hidden="true" />
        </Button>
      </div>
    </Field.Row>
  </Field.Rows>
{/snippet}

{#snippet format()}
  {#if writer}
    <Field.Rows>
      <Field.Row label="Compression">
        <Select
          aria-label="Compression"
          value={writer.compression}
          options={COMPRESSIONS}
          onChange={(compression) => setWriter({ compression })}
        />
      </Field.Row>
      <Field.Row label="Compression level">
        <Select
          aria-label="Compression level"
          value={writer.compression_level ?? 'auto'}
          options={COMPRESSION_LEVELS}
          disabled={writer.compression === 'none'}
          formatLabel={(level) => (level === 'auto' ? 'Auto (3)' : String(level))}
          onChange={(level) => setWriter({ compression_level: level === 'auto' ? null : level })}
        />
      </Field.Row>
      <Field.Row label="Shuffle">
        <Select
          aria-label="Shuffle"
          value={writer.compression_shuffle ?? 'auto'}
          options={COMPRESSION_SHUFFLES}
          disabled={!writer.compression.startsWith('blosc') && writer.compression !== 'lz4'}
          formatLabel={(mode) => (mode === 'auto' ? 'Auto' : mode === 'noshuffle' ? 'No shuffle' : displayName(mode))}
          onChange={(mode) => setWriter({ compression_shuffle: mode === 'auto' ? null : mode })}
        />
      </Field.Row>
      <Field.Row label="Downscale">
        <Select
          aria-label="Downscale"
          value={writer.downscale_type}
          options={DOWNSCALES}
          onChange={(downscale_type) => setWriter({ downscale_type })}
        />
      </Field.Row>
      <Field.Row label="Pyramid level">
        <Select
          aria-label="Pyramid level"
          value={writer.max_level}
          options={LEVELS}
          formatLabel={(level) => `L${level}`}
          onChange={(max_level) => setWriter({ max_level })}
        />
      </Field.Row>
      <Field.Row label="Shard Z chunks">
        <NumberBox
          aria-label="Shard Z chunks"
          value={writer.shard_frame_chunks}
          min={1}
          step={1}
          decimals={0}
          onChange={(shard_frame_chunks) => setWriter({ shard_frame_chunks })}
        />
      </Field.Row>
      <Field.Row label="Batch frames">
        <NumberBox
          aria-label="Batch frames"
          value={writer.batch_frames}
          min={1}
          step={1}
          decimals={0}
          onChange={(batch_frames) => setWriter({ batch_frames })}
        />
      </Field.Row>
      <Field.Row label="Target shard">
        <NumberBox
          aria-label="Target shard"
          value={writer.target_shard_gb}
          min={0}
          step={0.1}
          suffix="GB"
          onChange={(target_shard_gb) => setWriter({ target_shard_gb })}
        />
      </Field.Row>
      <Field.Row label="GPU writer" controlsClass="min-h-ui-sm items-center *:grow-0 *:basis-auto">
        <Checkbox
          value={writer.use_gpu ?? true}
          onChange={(use_gpu) => setWriter({ use_gpu })}
          aria-label="Use GPU compression and pyramid"
        />
      </Field.Row>
      <Field.Row label="Skip empty chunks" controlsClass="min-h-ui-sm items-center *:grow-0 *:basis-auto">
        <Checkbox
          value={writer.skip_empty_chunks ?? false}
          onChange={(skip_empty_chunks) => setWriter({ skip_empty_chunks })}
          aria-label="Skip empty chunks"
        />
      </Field.Row>
      <Field.Row label="Dark frames">
        <NumberBox
          aria-label="Dark frames"
          value={darkfieldFrames}
          min={0}
          step={1}
          decimals={0}
          disabled={!canUpdateDarkfield}
          onChange={(value) => {
            const frames = value === 1 ? 2 : Math.max(0, Math.round(value));
            reportFailure(session?.updateDarkfield({ darkfield_frames: frames }));
          }}
        />
      </Field.Row>
      {#if darkfieldFrames > 0}
        <Field.Row label="After-scan threshold">
          <NumberBox
            aria-label="After-scan darkfield threshold"
            value={darkfieldThresholdS}
            min={1}
            step={30}
            decimals={0}
            suffix="s"
            disabled={!canUpdateDarkfield}
            onChange={(value) =>
              reportFailure(session?.updateDarkfield({ darkfield_post_scan_threshold_s: Math.max(1, value) }))}
          />
        </Field.Row>
      {/if}
    </Field.Rows>
    {#each activeCameras as camId (camId)}
      {@const cam = session?.device(camId, AreaCamera)}
      {@const binY = cam?.prop<number>('gpu_bin_y')}
      {@const binX = cam?.prop<number>('gpu_bin_x')}
      {@const binMode = cam?.prop<string>('gpu_bin_mode')}
      {@const preFilter = cam?.prop<string>('gpu_pre_filter')}
      {@const filterSize = cam?.prop<number>('gpu_filter_size')}
      {#if binY || binX || binMode || preFilter || filterSize}
        <div class="mt-4 border-t border-line-faint pt-3">
          <p class="mb-2 text-xs font-medium text-fg-muted">
            {activeCameras.length > 1 ? `GPU binning (${camId})` : 'GPU binning'}
          </p>
          <Field.Rows>
            {#if binY}
              <Field.Row label="GPU bin Y">
                <Select
                  aria-label="GPU bin Y for {camId}"
                  value={binY.value ?? 1}
                  options={(binY.options as number[] | null) ?? [1, 2, 3, 4, 6, 8]}
                  formatLabel={(n) => `${n}×`}
                  onChange={(v) => setCameraProp(camId, 'gpu_bin_y', v)}
                />
              </Field.Row>
            {/if}
            {#if binX}
              <Field.Row label="GPU bin X">
                <Select
                  aria-label="GPU bin X for {camId}"
                  value={binX.value ?? 1}
                  options={(binX.options as number[] | null) ?? [1, 2, 3, 4, 6, 8]}
                  formatLabel={(n) => `${n}×`}
                  onChange={(v) => setCameraProp(camId, 'gpu_bin_x', v)}
                />
              </Field.Row>
            {/if}
            {#if binMode}
              <Field.Row label="GPU bin mode">
                <Select
                  aria-label="GPU bin mode for {camId}"
                  value={binMode.value ?? 'mean'}
                  options={(binMode.options as string[] | null) ?? ['mean', 'median', 'max', 'nearest']}
                  formatLabel={displayName}
                  onChange={(v) => setCameraProp(camId, 'gpu_bin_mode', v)}
                />
              </Field.Row>
            {/if}
            {#if preFilter}
              <Field.Row label="GPU pre-filter">
                <Select
                  aria-label="GPU pre-filter for {camId}"
                  value={preFilter.value ?? 'none'}
                  options={(preFilter.options as string[] | null) ?? ['none', 'mean', 'gaussian', 'median', 'highpass']}
                  formatLabel={displayName}
                  onChange={(v) => setCameraProp(camId, 'gpu_pre_filter', v)}
                />
              </Field.Row>
            {/if}
            {#if filterSize}
              <Field.Row label="GPU filter size">
                <Select
                  aria-label="GPU filter size for {camId}"
                  value={filterSize.value ?? 3}
                  options={(filterSize.options as number[] | null) ?? [3, 5]}
                  formatLabel={(n) => `${n}×${n}`}
                  disabled={preFilter?.value === 'none'}
                  onChange={(v) => setCameraProp(camId, 'gpu_filter_size', v)}
                />
              </Field.Row>
            {/if}
          </Field.Rows>
        </div>
      {/if}
    {/each}
  {/if}
{/snippet}

<div class="@container/run-card">
  <Section heading="Run">
    {#snippet trailing()}
      {#if acquisition}
        <span class="text-sm text-accent-fg">Running</span>
      {:else if run?.result}
        {@const finished = run.visits.filter((visit) => visit.result === 'completed').length}
        <a
          href={selection.href(name, `history/${run.id}`)}
          class="-mr-1 flex min-w-0 items-center gap-1 rounded-sm px-1 text-sm text-fg-muted hover:bg-element-hover hover:text-fg"
        >
          <span class="truncate tabular-nums"
            >Last acquisition: {RESULTS[run.result]}, {finished}/{run.visits.length} volumes</span
          >
          <ChevronDown class="size-3.5 shrink-0 -rotate-90" aria-hidden="true" />
        </a>
      {/if}
    {/snippet}

    <div class="frame-raised p-2.5">
      {#if acquisition}
        {@const volume = session?.plannedVolumes[acquisition.visit]}
        {@const step = station.runStep(acquisition.visit)}
        {@const frames = station.lastRun?.visits[acquisition.visit]?.progress}
        <div class={BODY}>
          <div class={LEFT}>
            {@render squares(
              Array.from({ length: acquisition.visits }, (_, i) =>
                i < acquisition.visit
                  ? 'bg-success-fg'
                  : i === acquisition.visit
                    ? 'bg-accent-fg'
                    : 'bg-element-selected'
              )
            )}
            <div class={FACT_LIST}>
              <div class={FACTS}>
                <span class="text-fg-muted">Volume</span>
                <span class="tabular-nums"
                  >{Math.min(acquisition.visit + 1, acquisition.visits)} of {acquisition.visits}</span
                >
              </div>
              <div class={FACTS}>
                <span class="text-fg-muted">Task</span>
                <span class="truncate">{volume ? `${volume.task}, ${volume.profile}` : '–'}</span>
              </div>
              <div class={FACTS}>
                <span class="text-fg-muted">Step</span>
                <span class="flex min-w-0 justify-between gap-2">
                  <span class="shrink-0">{acquisition.stopping ? 'Stopping' : (step ?? '–')}</span>
                  {#if step === 'Scanning' && !acquisition.stopping && frames}
                    <span class="truncate whitespace-nowrap text-fg-muted tabular-nums"
                      >{frames[0].toLocaleString()} of {frames[1].toLocaleString()} frames</span
                    >
                  {/if}
                </span>
              </div>
              <div class={FACTS}>
                <span class="text-fg-muted">Position</span>
                <span class="truncate tabular-nums">{position}</span>
              </div>
              <div class={FACTS}>
                <span class="text-fg-muted">Elapsed</span>
                <span class="font-mono tabular-nums">{formatClock(elapsedSeconds)}</span>
              </div>
              <div class={FACTS}>
                <span class="text-fg-muted">Time left</span>
                <span class="font-mono tabular-nums">
                  {remainingSeconds === null ? '–' : `~${formatClock(remainingSeconds)}`}
                </span>
              </div>
              <div class={FACTS}>
                <span class="text-fg-muted">Writes to</span>
                {#if run?.id === acquisition.acquisition_id}
                  {@const where = storageLabel(run.storage, run.folder)}
                  <span class="flex min-w-0 items-center gap-1">
                    <span class="truncate font-mono" title={where}>{where}</span>
                    <button
                      type="button"
                      class="grid size-ui-xs shrink-0 place-items-center rounded-sm text-fg-muted hover:bg-element-hover hover:text-fg"
                      title="Copy path"
                      aria-label="Copy path"
                      onclick={() => copyPath(where)}
                    >
                      {#if copied}
                        <Check class="size-3.5 text-success-fg" aria-hidden="true" />
                      {:else}
                        <Folder class="size-3.5" aria-hidden="true" />
                      {/if}
                    </button>
                  </span>
                {:else}
                  <span>–</span>
                {/if}
              </div>
            </div>
          </div>
          <div class="flex flex-col gap-2 self-end">
            {#if pauseAction}
              <Button
                variant={pauseAction.variant}
                class="w-full"
                disabled={pauseAction.disabled}
                title={pauseAction.title}
                onclick={() => togglePause(pauseAction.resume)}
              >
                {pauseAction.label}
              </Button>
            {/if}
            <Button
              variant="danger"
              class="w-full"
              disabled={acquisition.stopping}
              onclick={() => (StopConfirm.open = true)}
            >
              {acquisition.stopping ? 'Stopping…' : 'Stop acquisition'}
            </Button>
          </div>
        </div>
      {:else}
        <div class={BODY}>
          <div class={LEFT}>
            <div class={FACT_LIST}>
              <div class={FACTS}>
                <span class="text-fg-muted">Volumes</span>
                <span class="tabular-nums">{volumes}</span>
              </div>
              <div class={FACTS}>
                <span class="text-fg-muted">Data</span>
                <span class={['tabular-nums', tooBig && 'text-danger-fg']}>
                  {#if spaces.length === 0}
                    –
                  {:else if !writer || writer.compression === 'none' || writer.compression_level === 0}
                    {sizeText(compressedBytes)} (≤ {sizeText(dataBytes)} raw)
                  {:else}
                    ~{sizeText(compressedBytes)} est. (≤ {sizeText(dataBytes)} raw)
                  {/if}
                </span>
              </div>
              {#if activeProfile}
                <div class={[FACTS, 'items-center']}>
                  <span class="text-fg-muted">Rate</span>
                  <NumberBox
                    size="sm"
                    class="w-28 bg-raised"
                    aria-label="Target acquisition rate (Hz)"
                    value={activeRateHz}
                    min={0.1}
                    step={1}
                    decimals={2}
                    suffix="Hz"
                    disabled={!session || Object.keys(activeProfile.timelines).length === 0}
                    onChange={setFrameRateHz}
                  />
                </div>
                {#each activeCameras as camId (camId)}
                  {@const cam = session?.device(camId, AreaCamera)}
                  {@const propExp = activeProfile.props[camId]?.exposure_time_ms}
                  {@const expVal = typeof propExp === 'number' ? propExp : cam?.value<number>('exposure_time_ms')}
                  <div class={[FACTS, 'items-center']}>
                    <span class="text-fg-muted">
                      {activeCameras.length > 1 ? `Exposure (${camId})` : 'Exposure'}
                    </span>
                    <NumberBox
                      size="sm"
                      class="w-28 bg-raised"
                      aria-label="Exposure time for {camId} (ms)"
                      value={expVal}
                      min={0.01}
                      step={0.5}
                      decimals={2}
                      suffix="ms"
                      disabled={!session || !cam}
                      onChange={(value) => setExposureMs(camId, value)}
                    />
                  </div>
                {/each}
              {/if}
              {@render row(
                'Writes to',
                next.folders === undefined ? '' : storageLabel(storage, next.folders.run),
                () => (open = 'destination'),
                false,
                storageAlerts[0]?.msg ?? '',
                true,
                checking ? 'Checking storage' : '',
                storage.remote?.stage ? 'Staged' : ''
              )}
              {@render row(
                'Format',
                writer
                  ? `OME-Zarr, ${writer.compression}${writer.compression !== 'none' ? ` L${writer.compression_level ?? 3}` : ''}`
                  : '–',
                () => (open = 'format'),
                !session || !writer
              )}
              {@render row(
                'Operator',
                Operator.name || 'No name',
                () => OperatorName.show(),
                false,
                Operator.name ? '' : 'No name given'
              )}
              {@render row('Metadata', formName, openMetadata, !session)}
            </div>
            {#if otherProblems.length > 0 || timingWarnings.length > 0}
              <ul class="flex flex-col gap-0.5 border-t border-line-faint pt-2 text-sm">
                {#each otherProblems as problem, index (index)}
                  {@const Icon = LEVEL_ICONS[problem.level]}
                  <li class="flex items-center gap-2 text-danger-fg">
                    <Icon class="size-3.5 shrink-0" aria-hidden="true" />
                    <span class="min-w-0 flex-1">{problem.text}</span>
                  </li>
                {/each}
                {#each timingWarnings as warning, index (index)}
                  {@const Icon = LEVEL_ICONS.warning}
                  <li class="flex items-center gap-2 text-warning-fg">
                    <Icon class="size-3.5 shrink-0" aria-hidden="true" />
                    <a
                      href={selection.href(name, `run/${encodeURIComponent(warning.taskId)}`)}
                      class="min-w-0 flex-1 hover:underline">{warning.text}</a
                    >
                  </li>
                {/each}
              </ul>
            {/if}
          </div>
          <div class="flex flex-col gap-2 self-end">
            <label class="flex cursor-pointer items-center gap-2 text-xs text-fg-muted">
              <Checkbox
                value={continueOnError}
                onChange={(checked) => (continueOnError = checked)}
                aria-label="Ignore errors and continue acquisition"
              />
              <span>Ignore errors (continue on error)</span>
            </label>
            <Button class="w-full" disabled={!ready || !session || starting} onclick={start}>
              {#if !session || problems.length === 0}
                Start acquisition
              {:else}
                Fix {problems.length} {problems.length === 1 ? 'problem' : 'problems'} to start
              {/if}
            </Button>
          </div>
        </div>
      {/if}
    </div>
  </Section>
</div>

{#each [['destination', 'Writes to', destination] as const, ['format', 'Format', format] as const] as [key, title, body] (key)}
  <Dialog.Root bind:open={() => open === key, (shown) => (open = shown ? key : null)}>
    <Dialog.Content size="sm" showCloseButton={false}>
      <Dialog.Header>
        <Dialog.Title>{title}</Dialog.Title>
      </Dialog.Header>
      {@render body()}
      <Dialog.Footer>
        <Button onclick={() => (open = null)}>Done</Button>
      </Dialog.Footer>
    </Dialog.Content>
  </Dialog.Root>
{/each}

<Dialog.Root bind:open={() => open === 'metadata', (shown) => (open = shown ? 'metadata' : null)}>
  <Dialog.Content size="sm" showCloseButton={false}>
    {@const options = Object.values(forms).map((form) => form.path)}
    {@const changed = formPick !== '' && formPick !== formPath}
    <Dialog.Header>
      <Dialog.Title>Metadata</Dialog.Title>
    </Dialog.Header>
    <Field.Rows>
      <Field.Row label="Form">
        {#if options.length >= 2 && options.length <= 4}
          <RadioList
            aria-label="Form"
            value={formPick}
            {options}
            display={nameOf}
            onChange={(path) => (formPick = path)}
          />
        {:else}
          <Select
            aria-label="Form"
            value={formPick}
            {options}
            formatLabel={nameOf}
            onChange={(path) => (formPick = path)}
          />
        {/if}
      </Field.Row>
    </Field.Rows>
    {#if formPick && formPick !== formPath}
      {#each [['Dropped', formChange.dropped] as const, ['Added', formChange.added] as const] as [heading, rows] (heading)}
        <div class="flex flex-col gap-1">
          <span class="text-sm text-fg-muted">{heading}</span>
          {#if rows.length > 0}
            <div class="frame-tinted">
              <table class="table-lined table-fixed [&_td:first-child]:w-[45%]">
                <tbody>
                  {#each rows as [title, detail] (title)}
                    <tr><td>{title}</td><td class="text-fg-muted">{detail}</td></tr>
                  {/each}
                </tbody>
              </table>
            </div>
          {:else}
            <p class="frame-tinted px-3 py-2 text-sm text-fg-muted">None</p>
          {/if}
        </div>
      {/each}
    {/if}
    <Dialog.Footer>
      <Button variant="secondary" onclick={() => (open = null)}>Cancel</Button>
      <Button disabled={!changed} onclick={saveMetadata}>Save</Button>
    </Dialog.Footer>
  </Dialog.Content>
</Dialog.Root>
