<h1>
    <img src="voxel-logo.png" alt="Voxel Logo" width="40" height="40" align="center">
    Voxel
</h1>

**Control, coordinate, and acquire with light-sheet microscopes.**

This fork's `mobi` branch adds hardware drivers, encoder-paced continuous scanning, and lifecycle
and access hardening. See the [Mobi overview](README.mobi.md) for the changes, motivation, and status.

Voxel is an application-first microscopy platform built from reusable Python components. It brings local and
distributed hardware under one control model, coordinates preview and acquisition workflows, streams datasets into
storage, and records operational history through web and desktop interfaces.

> [!WARNING]
> Voxel is under active development. APIs and configuration schemas may change before the first stable release.

## Highlights

- **One microscope application** — operate a station through the Svelte web interface, with an early PySide desktop
  interface for native workflows; use the unified CLI to configure and launch the application and its device nodes.
- **Local or distributed hardware** — [rigup](rigup/) presents in-process devices and devices hosted on remote nodes
  through the same typed asynchronous API.
- **Acquisition-aware state** — configure imaging profiles, optical routing, specimen metadata, traversal, and
  acquisition tasks as validated instrument state.
- **Streaming data and preview** — deliver live preview frames while writing multiscale OME-Zarr acquisitions.
- **Durable records** — retain acquisition manifests, reusable presets, and structured operational logs in SQLite.
- **Hardware-free exploration** — run a complete simulated microscope before connecting physical devices.

## Try the simulated microscope

Voxel currently requires Python 3.13+, [uv](https://docs.astral.sh/uv/), and
[Vite+](https://viteplus.dev/) for building the web interface.

```bash
git clone https://github.com/AllenNeuralDynamics/voxel.git
cd voxel

uv sync --all-packages --extra web
vp -C web install --frozen-lockfile
vp -C web/station build

uv run vxl station init --name my-microscope
uv run vxl serve
```

Open [http://localhost:8000](http://localhost:8000), create an instrument from the `simulated-local` template, and
open it. The simulated configuration exercises the application without requiring microscope hardware.

For the Mobi hardware configuration, use `uv sync --all-packages --group mobi --extra web`;
see the [Mobi setup](README.mobi.md#status-and-verification). Each `uv sync` selects an environment
and removes packages outside it, so include all groups and extras you need in the same command.

The server binds loopback by default. For remote access, an SSH tunnel preserves that default.
Direct remote serving requires `VOXEL_WEB_PASSWORD` and an explicit `--host`; the browser username is
`voxel`. Put direct remote serving behind HTTPS. HTTP authentication establishes an HttpOnly session
cookie shared with the WebSocket connections. Browser origins and host headers are checked;
`--debug` additionally permits the local frontend development origins on port 5173.

To serve behind a local TLS-terminating reverse proxy (e.g. Caddy, nginx, or Tailscale Serve) while
keeping Voxel bound to loopback, configure:

- `VOXEL_ALLOWED_HOSTS` — comma-separated bare hostnames accepted in the `Host` header (no scheme, path, or port).
- `VOXEL_PROXY_HEADERS=1` — trusts `X-Forwarded-Proto` and `X-Forwarded-For` strictly from loopback (`127.0.0.1`, `::1`) so same-origin checks, `wss://` WebSocket discovery URLs, and `Secure` cookies match the external HTTPS origin.
- `VOXEL_WEB_PASSWORD` — required in proxy mode by default; set `VOXEL_ALLOW_UNAUTHENTICATED_PROXY=1` on loopback only if the reverse proxy or private network enforces access control.
- Preserve the original `Host` header in the proxy (Caddy and Tailscale Serve do this by default; nginx requires `proxy_set_header Host $http_host;`).

Station initialization is a one-time operation that writes `~/.voxel/station.yaml`. Remote device nodes do not need
a station configuration; they use an optional `~/.voxel/system.yaml`, `VOXEL_*` environment variables, or defaults.

The Qt interface is an early implementation and does not yet cover the complete web workflow. To try it, install the
Qt dependencies and launch the same station:

```bash
uv sync --all-packages --extra web --extra qt
uv run vxl qt
```

## Use the instrument API

The application is built around a reusable `Instrument` API. An instrument can be opened directly without creating
a `Station`; callers provide persistent records and retain explicit control of hardware lifetime.

```python
from pathlib import Path

from vxl.instrument import Instrument
from vxl_records import SQLiteRecords

records = SQLiteRecords(
    Path("records.sqlite3"),
    resolve_root=lambda spec: Path("data") / spec.path,
)
instrument = Instrument.from_path("my-microscope.voxel", records=records)

await instrument.open()
try:
    await instrument.set_active_profile("single_gfp")
    await instrument.start_preview()
finally:
    await instrument.close()
```

An instrument directory contains `config.yaml`, the hardware definition and configured defaults, and `state.json`,
the current operator-editable acquisition state.

Detection channels define cameras and filter positions. Each profile selects its detection channels and its lasers
independently: all selected cameras acquire in parallel under the same selected illumination. For example,
`lasers: {laser_488: software, laser_561: software}` enables both sources in CW mode during preview or acquisition;
`lasers: {}` captures without enabling illumination. Modulation is explicit and does not depend on DAQ waveforms.
The Lasers page has a **scan** selection switch and a saved modulation mode for each laser in the active profile.
Change these selections while idle. Disabling a camera's preview does not deselect any laser. Stop and failure cleanup
inhibit every laser output. Older configurations with channel-level illumination are migrated on load to profile selections.

## How Voxel fits together

```mermaid
flowchart TD
    interfaces["Web · Qt · CLI"] --> station["Station<br/>application lifecycle and live state"]
    station -->|opens and supervises| instrument["Instrument<br/>hardware and acquisition behavior"]
    station -->|provides| records["VoxelRecords<br/>SQLite metadata, presets, and logs"]
    instrument -->|records lifecycle| records
    instrument -->|controls through| rigup["rigup device handles"]
    rigup --> local["local devices"]
    rigup --> remote["remote nodes"]
    instrument -->|writes images| data["OME-Zarr datasets<br/>configured storage"]
```

- **Instrument** owns opened hardware, persisted acquisition state, preview, and acquisition behavior.
- **Station** owns application lifecycle for at most one active instrument session and publishes complete state and
  preview streams to application interfaces.
- **VoxelRecords** stores acquisition metadata, presets, and logs. Image data is written separately as OME-Zarr
  datasets to configured storage.

## Workspace packages

Voxel is a uv workspace. The root `vxl` distribution provides microscope orchestration and the application
interfaces; the other distributions have narrower library boundaries.

| Package | Responsibility |
| --- | --- |
| [`vxl`](src/vxl/) | Instrument and station runtimes, device abstractions, CLI, and web and Qt interfaces |
| [`rigup`](rigup/) | Typed local and network-transparent device control |
| [`vxl-drivers`](drivers/) | Implementations for supported cameras, stages, lasers, and related hardware |
| [`vxl-records`](records/) | SQLite-backed acquisition, preset, and log records |
| [`ome-zarr-writer`](omezarr/) | Streaming multiscale OME-Zarr writing |
| [`vxlib`](vxlib/) | Shared reactive primitives, schemas, and utilities |
| [`web/station`](web/station/) | SvelteKit frontend compiled into `vxl.web` package data |
| [`web/kit`](web/kit/) | Shared Svelte UI kit used by the web apps |

The non-published [`bench`](bench/) workspace contains OME-Zarr performance and behavior benchmarks.

## Development

Choose the application and hardware extras needed for your work, or install the complete environment
(which includes optional vendor packages and may require their native SDKs):

```bash
uv sync --all-packages --all-extras --all-groups
vp -C web install --frozen-lockfile
uvx pre-commit install
```

Run the repository checks directly with:

```bash
uv run ruff check
uv run ruff format --check
uv run basedpyright
uv run pytest
vp -C web run -r check
```

The default type check covers the core and drivers supported by the standard environment.
Optional Qt, benchmark, and SDK entry points are listed in `pyrightconfig.optional.json`; with their
corresponding dependencies installed, run `uv run basedpyright --project pyrightconfig.optional.json`
as well. Missing imports
remain errors in both checks. Default pre-push tests exclude `hardware` and `slow`; physical tests
require their explicit opt-in setup.

Writer settings accept a positive `io_timeout_s` (default 300 seconds) for capacity waits, uploads,
and acquisition finalization. Increase it explicitly for a storage target that needs longer drains.
Capture deadlines are calculated separately from the imaging recipe. A cleanup failure keeps capture
busy until the instrument is closed and reopened, rather than permitting reuse of uncertain hardware.

For frontend development, run `vp -C web/station dev` beside `uv run vxl serve`. Build the frontend and Python
release artifacts together with `uv run scripts/build.py`.

Package-specific boundaries and workflows are documented in their respective READMEs. Types and docstrings remain
the source of truth for individual APIs.

## Feedback and license

Voxel is developed at the [Allen Institute for Neural Dynamics](https://alleninstitute.org/division/neural-dynamics/).
Questions, bug reports, and feature proposals are welcome through
[GitHub Issues](https://github.com/AllenNeuralDynamics/voxel/issues).

Voxel is distributed under the [MIT License](LICENSE).

## Acquisition geometry in OME-Zarr

The writer stores axes in `(channel, stack z, camera y, camera x)` order. Stage coordinates are
not automatically treated as image coordinates: for example, a physical X sweep occupies the
stored `z` axis. Detection paths without `acquisition_geometry` retain an image-local zero origin
and zero shear. Preview `rotation_deg` does not rotate acquired pixels or supply a calibration.

A calibrated detection path can opt into stage placement and oblique shear in its hardware topology:

```yaml
hal:
  detection:
    camera_1:
      filter_wheels: []
      magnification: 8
      acquisition_geometry:
        # Logical stage axes corresponding to stored (stack z, camera y, camera x).
        # Example only: use this permutation only if established by calibration.
        stage_axes: [x, y, z]
        offset: {z: 0, y: 0, x: 0}  # image-physical origin offset in micrometres
        shear_xz: 0.5              # calibrated image-physical dx / dz; example only
        shear_yz: 0
```

The first mapped axis must match the task's scan axis. The mapping assumes positive, calibrated
axis directions; it does not encode arbitrary rotations or reflected image axes. Per-volume stage
positions plus `offset` locate the first voxel in the final image-physical coordinate system. Voxel
compensates the writer's pre-affine translation so shear does not accidentally shear this stage
placement. Channel labels and emission-derived display colors are passed through automatically.
Do not infer a shear or an axis permutation from this example for a particular microscope.
