# Mobi: hardware integration and continuous scanning for Voxel

`mobi` is the maintained integration branch of
[inductivebias/voxel](https://github.com/inductivebias/voxel), based on
[AllenNeuralDynamics/voxel](https://github.com/AllenNeuralDynamics/voxel).
It brings additional microscope hardware into Voxel, adds encoder-paced continuous acquisition,
and strengthens cleanup and remote control. See the [Voxel README](README.md) for the application,
installation, and simulated microscope.

## Why these changes

Microscope timing and resource ownership have consequences beyond software state:

- A stage controller moves whole native steps. Rounding a requested distance can change the actual
  plane spacing while metadata still describes the requested spacing. The Zaber TTL driver rejects
  rounding errors greater than 0.1% and steps below native resolution.
- Encoder edges describe distance traveled. Dividing those edges can pace exposures during one
  continuous pass, avoiding a separate move-and-settle operation for every plane. The planner
  checks whole-edge spacing, trigger re-arm time, speed, acceleration, and stopping distance before
  starting. This is a timing strategy, not a measured throughput claim.
- Cancelling an asynchronous task does not stop a hardware call already running in a thread.
  Construction and capture work must finish before their devices or buffers can be released.
- Two cameras can have different image dimensions and preview settings. Each preview keeps its
  own rendering state and appears alongside the other camera.
- A web control request can change physical device state. The server defaults to loopback;
  direct remote access requires authentication and validates browser origins and host headers.

## What `mobi` adds

| Area | Changes |
| --- | --- |
| Device support | Thorlabs FW212C filter wheel; Zaber shared controller, axes, TTL stepping and continuous scans; Teledyne Photometrics Kinetix cameras; Coherent OBIS and Omicron LuxX laser sources |
| Diagnostics | Passive Zaber identity/status probe and staged PVCAM diagnostics; opt-in device tests |
| Preview | Independent side-by-side camera previews and physical stage-axis labels |
| Continuous acquisition | External-edge division for signal generation, leased NI counter/DI resources, continuous-pass planning and execution, encoder/exposure recording, and `scan.json` output |
| Ownership and cleanup | Shared device construction, retained ownership after failed cleanup, cancellation-safe thread completion, reverse dependency shutdown, and propagated local/remote close failures |
| Bounded operations | Serial read/drain/write limits, capture and storage deadlines, bounded uploads, and AO shutdown even when counter shutdown fails |
| Configuration | Validated instrument names, staged installation, unique replacement backups, and rollback after failed promotion |
| Web access | Loopback binding, host/origin validation, and authenticated HTTP/WebSocket sessions for direct remote serving |
| Verification | Physical tests excluded from ordinary checks; optional Qt, benchmark, and vendor SDK type checks separated from the core environment |

Drivers live in [`drivers/src/vxl_drivers`](drivers/src/vxl_drivers/), with their dependencies and
test entry points in the [driver catalog](drivers/README.md). Continuous acquisition is optional;
existing stepwise acquisition remains available. Its planner is in
[`src/vxl/instrument/scanning.py`](src/vxl/instrument/scanning.py).

## X-Scan tasks

For a diagnostic acquisition, `POST /instrument/acquisition/options` with
`{"continue_on_error": true}` arms **only the next accepted run** (under the session API prefix).
`GET` on the same path reports the armed option. A request's explicit `continue_on_error`
overrides it, and the accepted manifest retains the chosen policy. After a strip error and
successful cleanup, execution logs the exception, preserves the failed/partial strip, and
attempts the next strip. Run-level `diagnostics.json` lists these errors, while per-strip scan
records and the acquisition journal retain detailed evidence. A diagnostic run can finish
with failed strips; the UI labels this outcome and does not count those strips as successful.
Operator cancellation, failed cleanup, invalid preflight, and errors persisting the diagnostic
record still stop execution. The one-shot option resets after a run is accepted.


The Run page's task checkboxes select which tasks enter the next acquisition. Unchecked
tasks remain saved and editable; volume, time, and data estimates use only checked tasks.
The selection is remembered in this browser for each station/instrument. New tasks are
checked by default. At least one task must be selected before acquisition can start.

With `hal.continuous_scan` configured, **+ X-Scan** sits beside Position and Area in the
Run page. Select the physical axis, a positive scan window (end exclusive), and sampling in
micrometres. A compact list under each profile shows the nominal frame rate, stage speed, frame
count, scan duration, runway, and total travel. New tasks use one second of runway per side.
The hardware configuration's `axis` identifies the axis
whose encoder is wired to the DAQ; it defaults to `z` for existing continuous-volume setups.
There is no need to remap the physical stage axes.

The task editor's **Targeted framerate** sets `scan.target_frame_rate_hz`. Stage speed is
sampling × target frame rate; the summary shows the effective rate and speed, including any
DAQ re-arm limit. This target takes precedence over SDK timing and profile rest time. Exposure
must fit the fastest expected trigger interval, but camera readout capacity still needs to be
verified experimentally. Editing the target does not change other tasks or preview timing.

**+ XY-Scan** repeats positive-X sweeps at successive Y positions. It inherits the latest
X-Scan settings and adds an inclusive Y range and a **Y step**, defaulting to **500 µm** of
physical movement between sweep centers. This is a step distance, not an overlap percentage.
The last sweep is the last whole step within the Y range. Each sweep is a separate volume;
its Y position and the full array definition are retained in the acquisition manifest. X returns
with its trigger window closed, Y moves only between sweeps, and Z remains at its saved hold
position. Cancellation also halts an in-progress Y positioning move. The summary includes
sweep count, total frames, and sweep time; return travel and Y moves add overhead.

Older X-Scan tasks without a target retain automatic camera timing (`scan.camera_rate_fraction: 0.95`). After
applying each profile, the controller queries each camera's acquisition rate limit, selects the
slowest, and applies the fraction and configured stage-speed tolerance. Speed is sampling times
that safe rate, further limited by the DAQ waveform duration, re-arm margin, and one sample tick.
Changing the DAQ rest time alone does not set automatic scan speed. Set `camera_rate_fraction`
to `null` to retain manual DAQ-period timing. Legacy continuous Z volumes keep manual timing.

The Kinetix driver prepares a two-frame PVCAM continuous buffer without starting exposure, then
reads the resulting readout and available clearing/trigger delays. First Row uses overlapping
exposure/readout timing; other expose-out modes use the conservative sum. Timing is cached until
camera settings change and unavailable during live acquisition. A missing or invalid limit prevents
automatic scanning. These SDK limits do not guarantee storage throughput. Task timing estimates
require the selected profile to be applied without divergent camera settings; actual timing is
queried again before motion. The saved `scan.json` records the executed speed.

Runway distance is speed times runway time, rounded outward to encoder edges in automatic mode.
For example, a manual 12.5 ms period with 0.5 µm sampling yields 40 µm/s. A 34–40 mm window has 12,000 samples and, with one second
of runway per side, travels from 33.960 to 40.040 mm. Runway time specifies distance at cruising
speed, not the exact time spent accelerating.

The other axes must already be stationary within 1 µm of the saved hold positions. Use their
crosshair buttons to adopt the current positions. X-Scan tasks never issue motion commands to
those held axes. XY-Scan tasks additionally position Y automatically before each sweep.
Profiles must have camera triggers and no stage-step waveforms. Preflight
checks the configured encoder axis, spacing, runway, travel limits, exposure time, and DAQ
re-arm budget. Camera readout throughput still needs to be verified on the actual cameras.

Acquisition arms the recorder and all profile cameras before encoder-paced motion. Selected
lasers use the profile's independent illumination modes. Cancellation halts the scan axis,
inhibits laser output, and restores scan settings. The manifest's `scan` and each volume's
`scan.json` retain the physical axis and scan window. OME-Zarr's first spatial dimension remains
the image-stack depth, with the sample spacing; it does not denote physical stage Z for an X/Y
sweep. Interpret it with the manifest and recorded exposure positions.

The encoder has an unknown initial phase: nominal sample locations are not exact absolute
position comparisons. `scan.json` records measured exposure locations and validates their
spacing and counts. A complete capture with spacing, reversal, or first-exposure-position deviations completes with spatial
warnings, retained in the scan recording and volume manifest and shown in acquisition history.
For camera-trigger-only profiles, an NI AO status count exactly one waveform short can also
complete with a warning: all cameras must have finished capture, all FIRE counts must match,
and each recorded trigger loopback must contain every complete pulse, beginning and ending
LOW without truncation. The reported/expected sample counts remain in `scan.json` under
`generation_count`. Missing evidence, other output waveforms, larger or partial-cycle
shortfalls, excess output, and capture/write/cleanup errors remain failures. This reconciles
a status-count discrepancy; it does not establish why NI reported the short count.
Missing/extra exposures, invalid recordings, and capture/write/cleanup
errors still fail the run in normal mode. A completed volume means the capture finished, not that spatial sampling
has been independently validated. Existing Z-volume continuous configurations retain their prior behavior;
Position/Area tasks on an X/Y continuous-scan configuration retain stepwise Z behavior.

### Free-run X-Scan planning

Setting `hal.continuous_scan.mode: free_run` lets the cameras run on their own timers during an
X-Scan; the divided encoder edges become stage TTLs that only mark plane boundaries, so a TTL
that arrives while a camera is busy no longer loses a frame. Signal comes from slowing the stage,
not from exposure: each task's `scan.dwell_time_ms` is the time to cross one sampling step, and
stage speed = sampling / dwell time. Exposure stays a per-camera profile setting, usually the
longest that still runs the camera at its maximum frame rate. `ttl_line` names the recorder DI
line carrying the TTL (unset: encoder-derived TTLs only) and `camera_sync` chooses independent
cameras or camera 1 leading the others. Legacy continuous Z volumes stay triggered.

In free-run mode `target_frame_rate_hz` and `camera_rate_fraction` are ignored, and a task
without a dwell time is refused at preflight. Each camera's acquisition rate limit, queried after
its profile is applied, sets its frame period. The planner refuses a sampling distance that is not
a whole number of at least four encoder edges, a dwell time that needs more than the axis's top
speed (with the speed tolerance), and a speed at which the TTL pulse (two encoder edges high)
lasts under two samples of the recorder's DI clock. It warns, without refusing, when a plane
would draw on fewer than two raw frames, and more strongly when a camera's frame interval is not
below the shortest plane period. There is no camera-ready check: uneven stage timing makes uneven
planes, not lost frames. The pass emits one TTL per plane boundary (planes + 1) and bounds each
camera's raw frames by its rate limit times the pass timeout. Runway is rounded outward to whole
encoder edges, as for automatic timing.

On a free-run instrument the X-Scan task editor replaces **Targeted framerate** with **Dwell
time** (ms) and shows the derived stage speed, each camera's raw frames per plane (once the
profile is applied, from its acquisition rate limit), planes, scan duration, runway and travel.
The frames-per-plane warnings appear there and on the Run page, which blocks a free-run X-Scan
without a dwell time. Time estimates use planes x dwell time, and data estimates use each camera's
raw frame count over that time. Speed and DI-clock refusals are reported when the run starts.

## Status and verification

The former `x-scan` and `steve-harden-voxel` work is consolidated into `mobi`, preserving the
individual commits for review and upstream proposals. Hardware-free tests cover planning,
acquisition, shutdown, driver protocol boundaries, storage, and web access. The integrated
continuous-scan path still needs supervised commissioning on physical hardware; merging it does
not establish optical timing, motion clearance, or device compatibility on another instrument.

From the workspace root, sync the Mobi hardware bindings and web application with:

```bash
uv sync --all-packages --group mobi --extra web
```

The `mobi` group includes the PVCAM and Zaber Python bindings; the FW212C, OBIS, and LuxX
drivers use serial support included in `vxl-drivers`. PVCAM also requires the vendor runtime and
device driver on the host. Add any other needed extras to the same command. `uv sync` removes
packages outside its selected set, so repeat `--group mobi --extra web` on later syncs as well.
Ordinary `uv run` retains already installed extras unless `--exact` is specified.

With that environment installed:

```bash
uv run ruff check .
uv run ruff format --check .
uv run basedpyright
uv run pytest -m "not slow and not hardware"
```

Run slow integration tests separately. Physical tests under `drivers/tests/hardware/` are opt-in
and require device selection through environment variables; motion, emission, and acquisition
checks require the corresponding operator opt-in. Optional SDK and GUI modules use
`pyrightconfig.optional.json` in environments containing their dependencies.

## Maintaining the fork

Keep generic drivers and application changes here. The commissioned window interface is documented
in [MOBI_WIRING.md](MOBI_WIRING.md). Instrument identities, local network configuration, calibration,
raw commissioning records, and acquired data belong in a private rig repository. The public fork
must remain usable without those files.

`main` tracks upstream; `mobi` carries focused integration commits. Prefer upstreaming each driver
or independent fix, then remove the equivalent fork change when upstream provides it. Keep trial
branches temporary and fold validated code into `mobi`; record physical commissioning status
separately from branch membership. Avoid a parallel patch-overlay build or a second implementation
of acquisition when the normal Voxel path can serve the same workflow.


## Optional position window for encoder-paced scans

A Zaber scanner can reserve a controller digital output with `scan_window_output` and three
`scan_window_triggers` (entry, upper exit, and a third reserved slot). Only the first two
one-shot triggers are armed; the third is disabled and cleared. The NI counter trigger must also name
its corresponding TTL-level PFI input as `window_source`. Both sides must be configured together;
the existing encoder A/B signals remain continuous for position recording. Dedicated trigger IDs
and the output must not be shared with another axis's stepping/status configuration.

The gate opens once when measured position reaches the scan start and closes at the exclusive
scan end. It cannot reopen during that pass. A reversal below the start does not close it; an
unbounded lower-exit trigger is intentionally not armed because entry dither could close the
window after the one-shot entry has fired. Initialization,
normal finish, cancellation, failure cleanup, and device close disable the gate. This is controller
trigger logic, not a process-independent safety interlock or a direction-aware position comparator.
Reversals within the window can still affect encoder-A edge division and are checked by the recorder.

The NI divider waits for a rising window edge, then generates a finite number of encoder-paced
pulses. The falling edge does not pause or terminate this finite train; the pulse limit and recorded
positions/counts are checked separately. AO retriggers can still be rejected while a waveform is
playing, so the requested counter count alone does not guarantee actual camera TTLs or exposures.
The divider starts two encoder edges after window entry (the supported minimum), introducing an
encoder-phase offset relative to the boundary; recorded exposure positions remain authoritative.
The window and committed gate input are retained in scan metadata. A physical gate/polarity and
position-timing test is required before enabling this optional mode on an instrument.

### Encoder-trigger routing and startup checks

The scan trigger path is encoder input → finite counter divider started by the window edge →
counter InternalOutput → retriggerable AO waveform → camera Trigger In. Counter pulses
are not exported to a physical PFI unless `trigger.output` explicitly requests it.
The counter's allocator still reserves its selected output route; disabling physical
export does not change which counter is selected.

`trigger.edge_source` and `trigger.window_source` are resolved once into named
encoder and window routes. A window requires an encoder input, and the resolved
inputs must be different terminals. Before starting any trigger output, the driver
reads the configured gate through its static digital-input alias. A HIGH readback
or an invalid non-scalar read aborts startup. This is the DAQ's logical readback,
not an independent measurement of the voltage at the breakout.

The acquisition diagnostics record the counter, physical output (empty for
internal-only triggering), encoder source, AO trigger source, window source,
and finite/windowed-continuous mode. These are effective driver readbacks.
Windowed mode uses a finite pulse cap and still validates actual AO cycles and exposures.
Division counts A rising edges without direction, and nominal pacing does not enforce a
camera-ready condition on each edge.

The window is reset before return-to-start motion and again before preparation. Disarming disables
all reserved window triggers, commands the output OFF and verifies its controller readback. Finish,
capture failure and cancellation close it before recorder/writer cleanup; cleanup continues after
errors and retries reset. The controller readback is distinct from the DAQ input voltage. Abrupt
host/process loss still requires an independent watchdog/interlock if guaranteed closure is needed.

Two diagnostic options default to `false` and must remain disabled for normal acquisition:

- `allow_high_window_at_start` permits arming with a HIGH input, but still waits for a new rising
  edge unless the separate bypass is enabled.
- `bypass_window_start_for_diagnostics` starts the finite encoder divider immediately, without a
  window edge. It can acquire runway frames and does not validate window alignment.

Diagnostics report `gate_high_before_start`, `gate_low_verified_before_start` and
`window_start_bypassed` alongside effective routing. Commission the electrical interface using the
stationary OFF/ON/OFF procedure in [MOBI_WIRING.md](MOBI_WIRING.md) before testing motion.

## Zaber voltage (`WV`) and motion diagnostics

`vxl-zaber-diagnose` (or `python -m vxl_drivers.axes.zaber_probe --diagnose`) inspects a Zaber ASCII
controller without moving any axis or losing homed state:

```bash
uv run vxl-zaber-diagnose --host <controller-host>
```

1. **No power cycle is required for the software check.** If TCP port `55551` (device-only) is
   already held by a running Voxel or Zaber Launcher session, `vxl-zaber-diagnose` automatically
   falls back to TCP port `55550` so it can read telemetry in place.
2. It reads controller `system.voltage` (rated `24.0–48.0 V DC` on X-MCC), `system.current`,
   `system.temperature`, device-level warnings, and per-axis position, encoder position, homed
   state, speed, acceleration, S-curve `motion.accel.ramptime`, and axis warnings.
3. While all axes are idle, it clears both axis-level and device-level warnings
   (`warnings clear`), waits `0.5 s`, and re-reads `system.voltage` and warning flags to classify
   any `WV` (Voltage Out of Range) flag:
   - **`cleared_stale`**: `WV` was latched from an earlier high-deceleration stop or transient dip
     and stays clear after `warnings clear`.
   - **`persistent_adc_anomaly`**: `WV` immediately re-asserts while idle and `system.voltage` reads
     below `5 V` (for example `~1.3 V`) while the controller and stages operate normally. This
     indicates a voltage-sense ADC or 2-pin power terminal contact anomaly on the controller. To test
     the physical connector, note the current axis positions, power down the controller (`WR` will
     require re-homing after power-up), unplug and firmly re-seat the removable 2-pin `24–48 V DC`
     terminal block, tighten its screw terminals, power back up, and re-run `vxl-zaber-diagnose`.
   - **`persistent_out_of_range`**: `WV` re-asserts while idle and `system.voltage` is outside the
     rated `24–48 V DC` supply window.

## Zaber servo / velocity-ripple tuning

`ZaberLinearAxis` exposes `get_setting(name)`, `set_setting(name, value)`, and `command(cmd)` as
Voxel device commands (in native controller units under the hub lock), allowing live programmatic
inspection and tuning of closed-loop servo (`ictrl.pidff.*`) and feedforward (`ictrl.ff.*`) gains.

[`scripts/tune_zaber_scan.py`](scripts/tune_zaber_scan.py) uses those commands over the `vxl serve`
REST API to run a bounded coordinate search that minimizes continuous-scan `dt_ms` velocity ripple:

```bash
# Analyze an existing scan.json or scan_failure.json
python3 scripts/tune_zaber_scan.py --analyze /path/to/scan.json

# Snapshot / restore Zaber gains
python3 scripts/tune_zaber_scan.py --station-id <STATION_UUID> --snapshot zaber_backup.json
python3 scripts/tune_zaber_scan.py --station-id <STATION_UUID> --restore zaber_backup.json

# Run bounded tuning against a short test scan task (add --apply-best to keep tuned gains)
python3 scripts/tune_zaber_scan.py \
  --station-id <STATION_UUID> \
  --task-id <TASK_ID> \
  --data-root /data/users/cfxuser \
  --apply-best
```

### Controller discovery and opening with devices off

Omit `host` and `port` from `vxl_drivers.axes.zaber.ZaberHub.init` to discover a single
controller over mDNS or a Zaber USB serial port. Omit `device_serial` from each
`ZaberLinearAxis.init` to use the single detected device. Explicit connection and serial
settings still work. Discovery refuses ambiguous controllers; axis numbers remain explicit
because discovery cannot determine which stage is the microscope's X, Y or Z axis.

Known hardware drivers can fall back when a component is unavailable. These substitutes
are marked `is_fallback` in their device interface, including dependent wrappers. Opening
keeps hardware-only profile settings intact, skips unsupported fallback settings and setup
commands, and does not warm or enable laser sources. Preview, snapshots and acquisition
reject an instrument with fallback devices and identify the unavailable devices. Power on
missing devices, then close and reopen the instrument to retry connections; the web server
can keep running. A responding laser can remain disabled by its key until preview requests
source enable. Turning a key does not automatically begin preview or acquisition.

For camera communication faults, `vxl-pvcam-diagnose --open` tests identity without acquiring
frames. When interfaces exist but both heads time out, stop camera use before running
`vxl-pvcam-diagnose --recover --open`. Host driver recovery may require administrator access.

Automatic PVCAM recovery is attempted at most once per camera discovery after an empty
interface list or failed head communication. It is skipped if a head is already claimed or
if another serial responds successfully. Recovery runs only the fixed root-owned
`/usr/local/sbin/voxel-recover-pvcam` helper via `sudo -n`, with a 30-second timeout; failures
are logged with the helper's error. A missing or unpowered camera still falls back normally.

The service account needs a one-time, administrator-installed sudoers rule allowing that
helper with **no arguments** (`""` in sudoers syntax), not general permission to run
`modprobe`, `tee`, or `setpci`. The helper and its parent directory must remain root-owned
and unwritable by the service account. Validate the rule with `visudo -cf` before installing
it in `/etc/sudoers.d/`. Do not test recovery on an open instrument: it resets the shared
camera interfaces. Changes to driver code take effect after restarting Voxel.

### Acquisition companions and laser-power telemetry

`manifest.json` holds acquisition status, planned volumes, settings, hardware snapshots and
dataset locations. Each continuous volume's `scan.json` holds the executed plan, encoder
position and DAQ-clock time/sample index for each camera exposure marker, validation results,
and transitions on configured digital input lines (`recorded.readback.digital_events`). Only
wired/configured inputs are observed; these are not measurements of optical laser output.
Failed continuous passes can retain `scan_failure.json`. Diagnostic continue-on-error runs
also write acquisition-level `diagnostics.json`. Operational journals live in the station's
SQLite records and are associated with acquisition windows; they are not a per-frame power log.

`manifest.json` also names what was imaged and what was stored, for tools that follow an image
through later processing. Its `tracker` object holds:

- `subject_id`: the Run page's **Subject ID** made ID-safe (surrounding whitespace dropped, each
  run of characters outside `A-Z a-z 0-9 . _ -` turned into `-`, cut to 200 characters). An entry
  with no letter or digit counts as missing and becomes `unknown-<UTC time>-<12 random hex>`; it
  does not block the run, and the Run page warns before the start.
- `entered_subject_id`: the entry as typed, present only when it is not what was recorded.
- `section`: the optional **Section** text naming the physical slab.
- `acquisition_id`: `acq-<UTC start time>-<first 12 hex of the acquisition UUID>`, set when the
  run starts.

Each dataset entry of a volume has an `image_id` (`img-<UTC time>-<12 random hex>`), minted when
its stack is opened. A naming convention for subjects, which Voxel does not check: a species code
(`hu` human, `mu` mouse, `unk` unknown, `test` test) followed by a counter, for example `mu0042`.

Every acquired dataset holds `tform/voxel/acquisition.json`, so the facts travel with the pixels
wherever the dataset is copied. The camera's node writes it once, when the stack closes and its
frame count is final, and never changes it; if it cannot be written the volume fails. It names
the dataset (`image_id`, `acquisition_id`, `volume`), the camera (`id`, `serial`, `model`,
`sensor_shape_yx`), `image_axes_to_stage` (the stage axis each of the dataset's `z`, `y`, `x` axes
follows; `null` unless the detection path has a calibrated `acquisition_geometry`), the stored
`dtype`, the running `software`, and `steps`: every step from the sensor to the stored array, in
the order applied.

| Step | Records |
| --- | --- |
| `sensor_region` | The region the camera applied: `offset_yx`, `shape_yx` in unbinned sensor pixels |
| `camera_binning` | `factor_yx`; rows and columns that do not fill a bin are dropped |
| `camera_mode` | `readout`, `readout_order`, `sensor_mode`, `readout_time_ms`, `exposure_time_ms`, and `line_time_s`, the time per **sensor** row (the camera's own figure, else readout time / region rows) |
| `frames_to_planes` | Plane `i` is the `i`-th delivered frame; `frame_number_source` (`camera` or `delivery`), `first_frame_number`, `frame_count`, and `dropped_frames_in` (the pass's `scan_events.npz`, relative to the record; `null` outside free-run) |
| `prefilter` | Only when a software pre-filter is on: `name`, kernel `size`, `sigma` (Gaussian-weighted kernels), `add` (high-pass offset) |
| `software_binning` | `factor_yx`, `mode`, that trailing rows and columns are dropped, and the `rounding` and `clip` that end software processing (`null` when frames are stored as delivered) |

A value the camera does not report is `null`. Dark-frame stacks get no record. In `scan.json`, each
camera's `calibration.line_time_s` is the time per **stored** row, which is what `vxl resample`
applies, and `calibration.sources` says whether `delta_s`, `line_time_s`, `readout_order` and the
frame end times are `nominal`, `reported` or `measured`. All are nominal today: no camera is asked
for its readout order, which is taken to be `top_down`.

`vxl resample` writes `tform/voxel/resample.json` inside each dataset it makes. It holds everything
`<channel>.resample.json` beside the dataset does, with paths given relative to the record (links
are followed first, so they open from the folder the record is really in), and
adds: the new dataset's `image_id` and the `input_image_id` of the dataset it read (from that
dataset's `tform/voxel/acquisition.json`; `null`, with a note on the console, when it has none);
`time_model`, an object here: which TTLs defined the planes, `encoder_trace` or
`ttl_piecewise_linear` for the times between them, and the events file; `scan_direction` (`1` or
`-1` as the pass states it, `null` when it does not); `row_timing`;
`camera_frame_mapping` and `stage_frame_mapping`, the 4 x 4 matrices of both output frames, with
`output_frame` naming the one used; `resampling` (how a voxel was filled, and the fill value);
`output_grid` (shape, voxel size, origin, shear and data type as written); and the Voxel version
and commit. Each matrix takes an acquired pixel `(row, column, Z', 1)`, where Z' is the fractional
plane the stage was at, to its place along the motion in planes and its fractional row and column
in the output; `first_plane` is the plane the output's first plane holds. `output_grid.origin_um`
is the position of the first voxel before the shear is applied, as in the dataset's own
`zarr.json`. A stage-frame matrix is `null` only for a sheet that lies along the motion and so has
no stage frame. An acquisition record that is there but cannot be read, on any selected camera,
stops the command before it writes anything.

A resampled dataset's planes are in the order they were acquired, counted up from the acquired
dataset's `z` origin, and the acquisition puts that origin at the low end of the scan window
whichever way the pass runs. For `scan_direction` `-1` the pass starts at the high end, so
`output_grid`, like the `zarr.json` of the acquired and the resampled dataset, is mirrored along
the scan axis: its first plane is the one acquired furthest from its origin. None of these is
corrected. The pictures' records below give true positions.

These records are written once and not changed. `vxl resample` writes a camera's outputs (the
resampled dataset, its two pictures, `<channel>.coverage.npz` and `<channel>.resample.json`) in a
staging folder inside the output directory, `.resample-staging-<random>`, and moves them into place
only when all of them are complete. The folder is removed when the run ends, whether it succeeded
or failed, so a failed run leaves nothing half-made; a process that is killed can leave the folder
behind, and it is safe to delete. Without `--overwrite` the command refuses to start when any of a selected
camera's three datasets is already there, and it checks every selected camera before writing
anything, so a refused run changes nothing. With `--overwrite`, a camera's earlier outputs stay
exactly as they were until its new ones are complete. They are then removed entirely, with
everything any tool put inside them, as the new ones take their place: a dataset written again is a
new image with a new `image_id`, and no record of the earlier image stays inside it. If a camera
fails, its earlier outputs are untouched and the cameras before it stay replaced.

Whatever the flag, the command refuses an output directory that would put an output on, inside or
around anything the pass reads (`scan.json`, the events file, an acquired dataset), and a pass
whose channel is not a plain name of letters, digits, `_` and `-`.

The 2D pictures `vxl resample` makes (`<channel>.2d.ome.zarr` and `<channel>.overview.ome.zarr`,
the mean of the resampled dataset along one axis, at its pixel size and at 1 µm pixels) get no
`image_id`. Each holds a lighter record, `tform/voxel/tform_track.json`: the acquisition and the
resampled dataset it came from (`derived_from`, with the path to that dataset's record), how it
was made (`how`), and where its pixels sit (`position`). `pixel_to_um` gives a pixel's `z`, `y` and
`x` position as `a * row + b * column + c`, one row of the matrix per axis; `stage_axes` names the
stage axis of each row, or is `null` when the acquisition record does not name them. A pixel is
placed at the average position of the voxels it was averaged from, so in a sheared dataset it
follows the tilt of the run it averages, and the overview's map includes the shift that resampling
to larger pixels from the same edge causes. `averaged_um` is how far those voxels extend along each
axis. The pictures' own `zarr.json` is unchanged and includes none of this; use `pixel_to_um` for
positions.

`position.frame` says what the rows of `pixel_to_um` measure. For `stage`, each row is micrometres
along the stage axis named for it. For `camera`, the rows are the resampled dataset's own sheared
coordinates: `z` is the position along the scan axis, but `y` and `x` follow the sensor's rows and
columns, moved by the shear times `z`. They are not positions along the other two stage axes.

`position.scan_direction` is `1` or `-1` as the pass states it, `null` when it does not. For `-1`
the datasets' own grids are mirrored along the scan axis, as described above, and what
`pixel_to_um` gives depends on `stage_axes`:

- With `stage_axes` named, `pixel_to_um` gives the true positions. The scan-axis row runs down as
  the planes go on (for a picture of an X scan, along its columns), and in a camera-frame dataset
  the shear follows the true position. Do not mix these with positions from any `zarr.json` of the
  same pass, which are mirrored.
- With `stage_axes` `null`, nothing says the dataset's coordinates are the stage's. `pixel_to_um`
  is then the dataset's own grid, in the order the planes were acquired: against the stage axis,
  from an origin that is not a stage position. A reader who needs stage positions must take them
  from the pass: plane boundary `k` is where the encoder trace in `scan_events.npz` was at
  `ttl_s[k]`, in the stage axis's own units.

A stage-frame dataset of a reverse pass with a tilted sheet is not fully straightened. `vxl
resample` applies the acquired dataset's shear along the direction of travel, which is the wrong
way round for such a pass, so each voxel sits off along the scan axis by twice its pixel's offset
along the motion. `pixel_to_um` includes this, which is why its scan-axis row then also depends on
the picture's other index. The dataset's pixels are not corrected.

New acquisitions additionally write `laser_power.jsonl` alongside `manifest.json`. The first
JSON line describes the schema, acquisition ID, clocks and fields. Subsequent sample lines
contain a laser ID, fresh source-reported power (`source_power_mw`, mW), reference setpoint,
output percentage, enable states, modulation mode and wavelength where supported. Each line
includes volume/task/profile/phase context at read start, UTC completion time and monotonic
start/end times relative to the file's start. Partial failures are null with explicit errors;
missing readings are never replaced with cached readings or zero. Unchanged readings are
retained. A footer records acquisition outcome, sample batches and telemetry completion.

Normal laser property streaming waits 0.5 s after reading, giving at most approximately 2 Hz;
serial I/O and contention slow it down, and only changed values are normally published.
The companion makes additional read-only queries at a nominal 1 Hz (no overlapping sample
batches or catch-up bursts); actual read intervals are stored. It never enables a source or
changes a setpoint. Source-reported power is not calibrated specimen-plane power and is not
synchronized to camera exposures or TTL gates; digital gating can alias slow software reads.
Use external photodiode/DAQ measurements when per-exposure optical energy is required.

Telemetry covers the acquisition, including dark frames and pauses, and is finalized on
completion, cancellation or failure. Local files are flushed after every batch, so partial
records survive an interrupted process. S3 output is spooled locally and uploaded at
finalization; failed uploads retain the spool and log its path. Telemetry failures are logged
without failing image acquisition. Existing datasets are not modified or backfilled. The new
writer takes effect after the next Voxel service restart.

## Stage-to-camera calibration

A calibration measures, for each camera, how a step of the stage moves the picture. It grounds everything
that later places camera pixels in stage space.

1. Point the microscope at a bright target that looks different from every side at the scale of tens of
   micrometres.
2. On the Run page, open **Calibration**, set the strip length along X (default 500 µm), the shift
   (default 100 µm), the plane spacing and the dwell time, and add the task. It holds five short X strips
   around where the stage is: `origin`, one shifted along each of `y`, `z` and `x` from the origin, and
   `origin_repeat`. All are scanned in one direction.
3. Run the task. Its strips are stored as the camera delivered them, whatever **Live Resample** is set to.
   When the run completes Voxel registers every pair of strips, solves the calibration, and the Run page shows
   the report.

`vxl calibrate-stage <run_dir>` solves a run again, or solves any run of four or more strips of one target whose
stage shifts span all three axes.

The files are `stage-camera-<UTC date>-<time>.json` and `.html`, named by when the run was acquired, in
`<store>/<instrument>/stage_camera/` (or `<run_dir>/stage_camera/` from the command). For each camera the
file gives `camera_to_stage`, a 3x3 matrix, and its inverse `stage_to_camera`:

```
sample position (stage um) = strip start position + camera_to_stage @ (frame, sensor_row, sensor_column)
```

- Stage positions are the positions the stage reported, along Voxel's logical `x`, `y`, `z`. Only the frames
  taken inside a strip's scan window are used, since the camera also runs while the stage speeds up and slows
  down; frames count from the first of them (`first_frame` in the stored dataset). A strip's start position is
  the stage position at that frame: along the scan axis, the encoder's position at the middle of its
  exposure, from the line through every frame used; on the held axes, the positions read before the pass,
  which `scan.json` now keeps as `stage_position_um`.
- Camera coordinates count stored frames and whole-sensor pixels, so the matrix does not change with binning.
  It does hold the scan's own geometry: the travel per frame, and the rolling shutter's tilt of the rows at
  that scan speed. `scan` records the speed and each camera entry its `line_time_s`.
- `geometry` reads the matrix as travel per frame, sensor pixel size along rows and columns, the stage axis
  and sign each camera axis mostly follows, the angle between rows and columns, and the sheet's angle to the
  scan. `nominal` holds the encoder's travel per frame, the stored pixel size and the configured sheet angle
  for comparison.
- `pairs` lists every pair of strips: the reported stage shift, the image shift found, the scatter between
  the full-resolution blocks that measured it, and what the solved matrices leave unexplained. `repeat_um` is
  what the image saw between `origin` and `origin_repeat` that the reported positions do not hold: drift of
  the sample plus the stage's repeatability.

### Camera offsets

Moving the stage moves every camera's picture alike, so the stage-to-camera calibration cannot say where one
camera looks relative to another. A camera-offset calibration does, from one strip of a target that is bright
in every channel. There are two ways to take it, both in the Run page's **Calibration** section:

- tick **Solve camera offsets with the stage calibration**, which solves them from that task's first strip, or
- add a **Camera offset task**, one strip at the stage's position, at any time.

`vxl calibrate-cameras <run_dir> [--stage-calibration <file>]` solves a run again.

Each camera's strip is fitted to the reference camera's, the first camera of the profile, by an affine map
found from the pictures alone: the binned strips pick how the cameras' rows and columns lie on each other and
the shift between them, then full-resolution blocks refine the whole map. `camera-offset-<UTC date>-<time>.json`
and `.html` go in `<store>/<instrument>/camera_offset/`. For each camera the file gives:

- `to_reference`: the matrix and translation that take its (frame, sensor row, sensor column) to the
  reference camera's. Sensor rows and columns count from the whole sensor's first pixel, so the map does not
  depend on the sensor region or binning of the strip. `fit` says how the rows and columns were found to lie,
  how many blocks fitted the map and how well.
- `offset_um`: its offset in stage space, which completes the model

  ```
  sample position (stage um) = strip start position + camera_to_stage @ (frame, sensor_row, sensor_column) + offset_um
  ```

  The reference camera's offset is zero. Offsets need the reference camera's `camera_to_stage`: from the
  calibration solved in the same run, or for a camera offset task the instrument's newest
  (`stage_camera_calibration` names it). Without one the fit is written alone and `offset_um` is `null`.
- `camera_to_stage_difference`: its own `camera_to_stage`, where the stage calibration has one, less the matrix
  the fit gives it through the reference camera. The offset is exact at the middle of its strip, and this
  difference is how far the two disagree away from there.

Cameras in one profile are compared within one pass. A task with several profiles compares their first strips,
taken one after another at the same position, and then rests on the stage's reported positions.

Nothing reads a calibration back into Voxel yet. `acquisition_geometry`, the resampler's sheet angle and the
stored pixel sizes stay as configured.
