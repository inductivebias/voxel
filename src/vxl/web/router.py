"""Station-scoped REST and WebSocket routes."""

import asyncio
import datetime
import math
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Request, WebSocket
from fastapi.responses import HTMLResponse, Response
from pydantic import AnyWebsocketUrl, BaseModel, Field, ValidationError, field_validator
from vxl_records import (
    AcquisitionManifest,
    LineScan,
    LogEntry,
    ManifestNotFoundError,
    PresetExistsError,
    PresetNotFoundError,
    PresetRecord,
)
from vxlib.history import Change

from rigup import PropResults, Result
from vxl._utils.color import ColormapGroup, get_colormap_catalog
from vxl.devices.daq.clocked import Signals
from vxl.instrument import (
    AcquisitionRequest,
    Instrument,
    InstrumentConfig,
    InstrumentInspection,
    InstrumentPreset,
    SnapshotResult,
    SnrReportResult,
)
from vxl.instrument.config import (
    AcquisitionTask,
    ChannelPatch,
    ProfilePatch,
    RoutingRule,
    TaskPatch,
    WriterPatch,
)
from vxl.instrument.core import ScoutJobStatus, StageCameraCalibrationInfo
from vxl.instrument.metadata import discover_metadata_schema, resolve_metadata_class
from vxl.instrument.roi_planner import plan_roi_task
from vxl.instrument.scout import ScoutConfig
from vxl.preview.protocol import VOXEL_PREVIEW_FRAMING_VERSION
from vxl.station import InstrumentTemplates, SessionInfo, Station, StationFeedView
from vxl.system import StationInfo

from .scouts import (
    ScoutRunInfo,
    ScoutStats,
    ZProjectionMode,
    compute_array_stats,
    discover_scouts,
    envelope_from_overview,
    find_scout_path,
    is_within_scout_roots,
    load_scout_preview_2d,
    register_scout_path,
    render_array_heatmap_png,
    render_array_png,
)

station_router = APIRouter(prefix="/stations", tags=["station"])
instrument_router = APIRouter(
    prefix="/stations/{station_id}/sessions/{session_id}/instrument",
    tags=["instrument"],
)


def _get_station(request: Request) -> Station:
    return request.app.state.station


def _get_templates(request: Request) -> InstrumentTemplates:
    return request.app.state.instrument_templates


StationDep = Annotated[Station, Depends(_get_station)]
TemplatesDep = Annotated[InstrumentTemplates, Depends(_get_templates)]


def _get_scoped_station(station_id: UUID, station: StationDep) -> Station:
    if station.config.id != station_id:
        raise HTTPException(status_code=404, detail=f"No station '{station_id}'")
    return station


ScopedStationDep = Annotated[Station, Depends(_get_scoped_station)]


async def _get_instrument(session_id: UUID, station: ScopedStationDep) -> AsyncIterator[Instrument]:
    try:
        async with station.instrument(session_id) as instrument:
            yield instrument
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


InstrumentDep = Annotated[Instrument, Depends(_get_instrument)]


class RealtimeDiscovery(BaseModel):
    state_websocket_url: AnyWebsocketUrl
    preview_websocket_url: AnyWebsocketUrl
    log_websocket_url: AnyWebsocketUrl
    preview_protocol_version: int = Field(ge=1)


class StationDiscovery(BaseModel):
    station: StationInfo
    instruments: dict[str, InstrumentInspection]
    templates: dict[str, InstrumentConfig]
    colormaps: list[ColormapGroup]
    metadata_schemas: dict[str, str]
    realtime: RealtimeDiscovery


class OpenSessionRequest(BaseModel):
    instrument_name: str = Field(min_length=1)


class CreateInstrumentRequest(BaseModel):
    template: str = Field(min_length=1)
    name: str = Field(min_length=1)


class CreatePresetRequest(BaseModel):
    name: str = Field(min_length=1)


class _ActivateProfile(BaseModel):
    profile_id: str


class _TaskOrder(BaseModel):
    ids: list[str]


class _MetadataSchema(BaseModel):
    target: str


class _DefaultScope(BaseModel):
    include: set[str] | None = None


class _OpticsUpdate(BaseModel):
    o3: str | None = None
    tube_lenses: dict[str, str] | None = None


class _SetProps(BaseModel):
    properties: dict[str, Any]


class _AcquisitionOptions(BaseModel):
    continue_on_error: bool


class _ExecuteCommand(BaseModel):
    args: list[Any] = Field(default_factory=list)
    kwargs: dict[str, Any] = Field(default_factory=dict)


class _SelectRoute(BaseModel):
    route: str


class _PreviewChannels(BaseModel):
    channel_ids: list[str]


class _SnapshotRequest(BaseModel):
    save_tiff: bool = True


class _StageCameraTaskRequest(BaseModel):
    volume_um: float = Field(default=500.0, gt=0, allow_inf_nan=False)
    shift_um: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    shift_x_um: float = Field(default=100.0, gt=0, allow_inf_nan=False)
    shift_y_um: float = Field(default=220.0, gt=0, allow_inf_nan=False)
    shift_z_um: float = Field(default=90.0, gt=0, allow_inf_nan=False)
    spacing_um: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    dwell_time_ms: float = Field(default=20.0, gt=0, allow_inf_nan=False)


class _StageCameraAcceptRequest(BaseModel):
    camera_ids: list[str] | None = None


class _SnrDiagnosticsRequest(BaseModel):
    num_frames: int = Field(default=32, ge=2, le=256)
    dark_frames: int = Field(default=8, ge=0, le=128)

    @field_validator("dark_frames")
    @classmethod
    def _no_single_dark_frame(cls, value: int) -> int:
        if value == 1:
            raise ValueError("dark_frames must be 0 or at least 2 (one frame gives no read-noise estimate)")
        return value


async def _get_preset(station: Station, preset_id: UUID) -> PresetRecord:
    try:
        return await station.records.presets.get(preset_id)
    except PresetNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


async def _create_preset(
    station: Station,
    *,
    instrument_name: str,
    name: str,
    value: InstrumentPreset,
) -> PresetRecord:
    preset = PresetRecord(
        id=uuid4(),
        instrument=instrument_name,
        name=name,
        created_at=datetime.datetime.now(tz=datetime.UTC),
        value=value.model_dump(mode="json"),
    )
    try:
        return await station.records.presets.create(preset)
    except PresetExistsError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def _parse_preset(value: dict[str, Any]) -> InstrumentPreset:
    try:
        return InstrumentPreset.model_validate(value)
    except ValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@station_router.get("")
async def list_stations(station: StationDep) -> list[StationInfo]:
    """Return the one Station served by this local web application."""
    return [station.config.info]


def _scout_roots(station: Station) -> list[Path]:
    """Collect directories that may contain scout overview `.ome.zarr` stores."""
    roots: list[Path] = []
    for attr in ("store", "scratch"):
        val = getattr(station.config, attr, None)
        if val:
            roots.append(Path(val))
    roots.append(Path.home() / ".voxel" / "store")
    return roots


@station_router.get("/{station_id}/scouts")
async def list_scouts(station_id: UUID, station: ScopedStationDep) -> list[ScoutRunInfo]:
    """List discovered scout overview OME-Zarr runs with physical stage bounds."""
    del station_id
    return discover_scouts(_scout_roots(station))


class _RegisterScoutRequest(BaseModel):
    path: str


@station_router.post("/{station_id}/scouts/register")
async def register_scout(
    station_id: UUID,
    body: _RegisterScoutRequest,
    station: ScopedStationDep,
) -> ScoutRunInfo:
    """Register an explicit `.ome.zarr` path for display in the Stage map."""
    del station_id
    roots = _scout_roots(station)
    try:
        info = register_scout_path(Path(body.path), roots=roots)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if info is None:
        raise HTTPException(status_code=400, detail=f"Not a valid 4D OME-Zarr v0.6 overview: {body.path}")
    return info


@station_router.get("/{station_id}/scouts/browse")
async def browse_scouts(
    station_id: UUID,
    station: ScopedStationDep,
    target_dir: Annotated[str | None, Query(alias="dir")] = None,
) -> dict[str, Any]:
    """List subdirectories and `.ome.zarr` stores under `dir` (default: station store root)."""
    del station_id
    roots = _scout_roots(station)
    default_dir = roots[0] if roots else Path.home()
    target = Path(target_dir).expanduser().resolve() if target_dir else default_dir.resolve()
    if target_dir and not is_within_scout_roots(target, roots):
        raise HTTPException(status_code=403, detail=f"Directory is outside allowed scout roots: {target}")
    if not target.is_dir():
        raise HTTPException(status_code=404, detail=f"Directory not found: {target}")
    folders: list[str] = []
    zarrs: list[str] = []
    try:
        for entry in sorted(target.iterdir(), key=lambda p: (not p.name.endswith(".ome.zarr"), p.name.lower())):
            if not entry.is_dir():
                continue
            if entry.name.endswith(".ome.zarr") and (entry / "zarr.json").is_file():
                zarrs.append(str(entry))
            elif not entry.name.startswith("."):
                folders.append(str(entry))
    except OSError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    parent = str(target.parent) if target.parent != target and is_within_scout_roots(target.parent, roots) else None
    return {
        "dir": str(target),
        "parent": parent,
        "folders": folders,
        "zarrs": zarrs,
    }


@station_router.get("/{station_id}/scouts/{run_id}/stats")
async def get_scout_stats(
    station_id: UUID,
    run_id: str,
    station: ScopedStationDep,
    z_mode: ZProjectionMode = "mean",
    z_idx: int = 0,
) -> ScoutStats:
    """Return non-zero intensity min/max and percentiles for auto brightness/contrast."""
    del station_id
    proj = await asyncio.to_thread(
        load_scout_preview_2d,
        _scout_roots(station),
        run_id,
        z_mode=z_mode,
        z_idx=z_idx,
        max_dim=2048,
    )
    if proj is None:
        raise HTTPException(status_code=404, detail=f"No scout overview '{run_id}'")
    return await asyncio.to_thread(compute_array_stats, proj)


@station_router.get("/{station_id}/scouts/{run_id}/image")
async def get_scout_image(
    station_id: UUID,
    run_id: str,
    station: ScopedStationDep,
    z_mode: ZProjectionMode = "mean",
    z_idx: int = 0,
    max_dim: Annotated[int, Query(ge=0, le=8192)] = 2048,
    vmin: Annotated[float, Query(ge=0.0, le=65535.0)] = 0.0,
    vmax: Annotated[float, Query(ge=0.0, le=65535.0)] = 65535.0,
) -> Response:
    """Render a 2D Z-projected and downsampled PNG for a scout overview run."""
    del station_id
    proj = await asyncio.to_thread(
        load_scout_preview_2d,
        _scout_roots(station),
        run_id,
        z_mode=z_mode,
        z_idx=z_idx,
        max_dim=max_dim,
    )
    if proj is None:
        raise HTTPException(status_code=404, detail=f"No scout overview '{run_id}'")
    png_bytes = await asyncio.to_thread(render_array_png, proj, max_dim=0, vmin=vmin, vmax=vmax)
    return Response(content=png_bytes, media_type="image/png", headers={"Cache-Control": "no-store"})


@station_router.get("/{station_id}/scouts/{run_id}/heatmap")
async def get_scout_heatmap(
    station_id: UUID,
    run_id: str,
    station: ScopedStationDep,
    z_mode: ZProjectionMode = "mean",
    z_idx: int = 0,
    confidence: Annotated[float, Query(ge=0.0, le=1.0)] = 0.35,
    max_dim: Annotated[int, Query(ge=0, le=8192)] = 2048,
) -> Response:
    """Render an RGBA PNG tissue-confidence heatmap for a scout overview run."""
    del station_id
    proj = await asyncio.to_thread(
        load_scout_preview_2d,
        _scout_roots(station),
        run_id,
        z_mode=z_mode,
        z_idx=z_idx,
        max_dim=max_dim,
    )
    if proj is None:
        raise HTTPException(status_code=404, detail=f"No scout overview '{run_id}'")
    png_bytes = await asyncio.to_thread(render_array_heatmap_png, proj, confidence=confidence, max_dim=0)
    return Response(content=png_bytes, media_type="image/png", headers={"Cache-Control": "no-store"})


class _ScoutPlanStrip(BaseModel):
    x_start: float
    x_end: float
    y: float
    z: float


class _ScoutMaskEdit(BaseModel):
    x: float
    y: float
    r: float = Field(gt=0)
    mode: Literal["add", "erase"] = "add"


class _ScoutPlanRequest(BaseModel):
    confidence: float = Field(default=0.20, ge=0.0, le=1.0)
    margin_x_um: float = Field(default=1000.0, ge=0.0, le=20000.0)
    margin_y_um: float = Field(default=1000.0, ge=0.0, le=20000.0)
    margin_z_um: float = Field(default=500.0, ge=0.0, le=10000.0)
    edits: list[_ScoutMaskEdit] | None = None
    task_id: str = "scout-roi"
    spacing_um: float | None = None
    dwell_time_ms: float | None = None
    y_pitch_um: float | None = None
    commit: bool = True


class _ScoutPlanResponse(BaseModel):
    task_id: str
    strips_planned: int
    x_min_um: float
    x_max_um: float
    y_min_um: float
    y_max_um: float
    z_min_um: float
    z_max_um: float
    strips: list[_ScoutPlanStrip] = Field(default_factory=list)


def _plan_response_from_envelope(
    envelope: Any,
    task: AcquisitionTask,
    task_id: str,
) -> _ScoutPlanResponse:
    strips = (
        [_ScoutPlanStrip(x_start=s.x_start, x_end=s.x_end, y=s.y, z=s.z) for s in (task.scan.strips or ())]
        if task.scan is not None
        else []
    )
    return _ScoutPlanResponse(
        task_id=task_id,
        strips_planned=len(strips),
        x_min_um=min(b[0] for b in envelope.x_bounds_um),
        x_max_um=max(b[1] for b in envelope.x_bounds_um),
        y_min_um=min(envelope.y_positions_um),
        y_max_um=max(envelope.y_positions_um),
        z_min_um=min(b[0] for b in envelope.z_bounds_um),
        z_max_um=max(b[1] for b in envelope.z_bounds_um),
        strips=strips,
    )


@instrument_router.get("/scouts/current-roi")
async def get_current_scout_roi(
    instrument: InstrumentDep,
    task_id: str = "scout-roi",
) -> _ScoutPlanResponse:
    """Return the currently saved ``scout-roi`` task strips and bounds from ``state.json``."""
    plan = instrument.state.value.plan
    task = next((t for t in plan if t.id == task_id), plan[0] if plan else None)
    if task is None or task.scan is None or not task.scan.strips:
        raise HTTPException(status_code=404, detail=f"No saved strips for '{task_id}'")
    strips = [_ScoutPlanStrip(x_start=s.x_start, x_end=s.x_end, y=s.y, z=s.z) for s in task.scan.strips]
    xs = [s.x_start for s in strips] + [s.x_end for s in strips]
    ys = [s.y for s in strips]
    zs = [s.z for s in strips]
    return _ScoutPlanResponse(
        task_id=task.id,
        strips_planned=len(strips),
        x_min_um=min(xs),
        x_max_um=max(xs),
        y_min_um=min(ys),
        y_max_um=max(ys),
        z_min_um=min(zs),
        z_max_um=max(zs),
        strips=strips,
    )


@instrument_router.post("/scouts/{run_id}/plan")
async def plan_from_scout(
    run_id: str,
    body: _ScoutPlanRequest,
    station: ScopedStationDep,
    instrument: InstrumentDep,
) -> _ScoutPlanResponse:
    """Preview (``commit=False``) or persist (``commit=True``) ``scout-roi`` from a scout overview."""
    zarr_dir = find_scout_path(_scout_roots(station), run_id)
    if zarr_dir is None:
        raise HTTPException(status_code=404, detail=f"No scout overview '{run_id}'")
    if zarr_dir.suffix == ".npy":
        raise HTTPException(status_code=409, detail="ROI planning requires a completed .ome.zarr overview")
    try:
        envelope = await asyncio.to_thread(
            envelope_from_overview,
            zarr_dir,
            confidence=body.confidence,
            margin_x_um=body.margin_x_um,
            margin_y_um=body.margin_y_um,
            margin_z_um=body.margin_z_um,
            edits=[e.model_dump() for e in body.edits] if body.edits else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    t_spacing, t_dwell, t_y_pitch, t_profile = instrument.task_scan_defaults(body.task_id)
    spacing = body.spacing_um if body.spacing_um is not None else t_spacing
    dwell = body.dwell_time_ms if body.dwell_time_ms is not None else t_dwell
    y_pitch = body.y_pitch_um if body.y_pitch_um is not None else t_y_pitch

    if body.commit:
        task = await instrument.upsert_roi_task(
            envelope,
            task_id=body.task_id,
            spacing_um=spacing,
            dwell_time_ms=dwell,
            y_pitch_um=y_pitch,
            profile=t_profile,
        )
    else:
        x_min = min(b[0] for b in envelope.x_bounds_um)
        x_max = max(b[1] for b in envelope.x_bounds_um)
        x_max_q = round(x_min + max(1, math.ceil((x_max - x_min) / spacing - 1e-9)) * spacing, 6)
        template = LineScan(start=x_min, end=x_max_q, spacing=spacing, dwell_time_ms=dwell)
        task = plan_roi_task(
            task_id=body.task_id,
            profile=t_profile,
            envelope=envelope,
            template_scan=template,
            y_pitch_um=y_pitch,
        )
    return _plan_response_from_envelope(envelope, task, body.task_id)


@station_router.get("/{station_id}/discovery")
async def get_discovery(
    station_id: UUID,
    request: Request,
    station: StationDep,
    templates: TemplatesDep,
) -> StationDiscovery:
    station = _get_scoped_station(station_id, station)
    return StationDiscovery(
        station=station.config.info,
        instruments=station.discover_instruments(),
        templates=templates.discover(),
        colormaps=get_colormap_catalog(),
        metadata_schemas=discover_metadata_schema(),
        realtime=RealtimeDiscovery(
            state_websocket_url=AnyWebsocketUrl(
                str(request.url_for("station_state_websocket", station_id=str(station_id)))
            ),
            preview_websocket_url=AnyWebsocketUrl(
                str(request.url_for("station_preview_websocket", station_id=str(station_id)))
            ),
            log_websocket_url=AnyWebsocketUrl(
                str(request.url_for("station_logs_websocket", station_id=str(station_id)))
            ),
            preview_protocol_version=VOXEL_PREVIEW_FRAMING_VERSION,
        ),
    )


@station_router.get("/{station_id}/snapshot")
async def get_snapshot(station_id: UUID, station: StationDep) -> StationFeedView:
    station = _get_scoped_station(station_id, station)
    return await station.feed.snapshot()


@station_router.post("/{station_id}/instruments", status_code=201)
async def create_instrument(
    station_id: UUID,
    body: CreateInstrumentRequest,
    station: StationDep,
    templates: TemplatesDep,
) -> InstrumentInspection:
    station = _get_scoped_station(station_id, station)
    try:
        config = templates.get(body.template)
        return await station.create_instrument(body.name, config)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (FileExistsError, RuntimeError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@station_router.post("/{station_id}/instruments/{instrument_name}/archive-state")
async def archive_state(station_id: UUID, instrument_name: str, station: StationDep) -> dict[str, str]:
    station = _get_scoped_station(station_id, station)
    try:
        archive = await station.archive_state(instrument_name)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return {"archived": archive.name}


@station_router.get("/{station_id}/instruments/{instrument_name}/presets")
async def list_presets(station_id: UUID, instrument_name: str, station: StationDep) -> list[PresetRecord]:
    station = _get_scoped_station(station_id, station)
    return await station.records.presets.list(instrument_name)


@station_router.get("/{station_id}/instruments/{instrument_name}/presets/{preset_id}")
async def get_preset(
    station_id: UUID,
    instrument_name: str,
    preset_id: UUID,
    station: StationDep,
) -> PresetRecord:
    station = _get_scoped_station(station_id, station)
    preset = await _get_preset(station, preset_id)
    if preset.instrument != instrument_name:
        raise HTTPException(status_code=404, detail=f"preset not found: {preset_id}")
    return preset


@station_router.delete("/{station_id}/instruments/{instrument_name}/presets/{preset_id}", status_code=204)
async def delete_preset(
    station_id: UUID,
    instrument_name: str,
    preset_id: UUID,
    station: StationDep,
) -> None:
    station = _get_scoped_station(station_id, station)
    preset = await _get_preset(station, preset_id)
    if preset.instrument != instrument_name:
        raise HTTPException(status_code=404, detail=f"preset not found: {preset_id}")
    try:
        await station.records.presets.delete(preset_id)
    except PresetNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@station_router.post("/{station_id}/sessions", status_code=201)
async def open_session(station_id: UUID, body: OpenSessionRequest, station: StationDep) -> SessionInfo:
    station = _get_scoped_station(station_id, station)
    try:
        return await station.open_session(body.instrument_name)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@station_router.delete("/{station_id}/sessions/{session_id}", status_code=204)
async def close_session(station_id: UUID, session_id: UUID, station: StationDep) -> None:
    station = _get_scoped_station(station_id, station)
    try:
        await station.close_session(session_id)
    except (RuntimeError, TimeoutError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@station_router.post("/{station_id}/sessions/{session_id}/refresh")
async def refresh_session(station_id: UUID, session_id: UUID, station: StationDep) -> SessionInfo:
    station = _get_scoped_station(station_id, station)
    try:
        return await station.refresh_session(session_id)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (RuntimeError, TimeoutError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@station_router.get("/{station_id}/metadata/schema")
async def get_metadata_schema(station_id: UUID, target: str, station: StationDep) -> dict[str, Any]:
    _get_scoped_station(station_id, station)
    try:
        return resolve_metadata_class(target).model_json_schema()
    except (ImportError, AttributeError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@station_router.get("/{station_id}/acquisitions")
async def list_acquisitions(station_id: UUID, station: StationDep) -> list[AcquisitionManifest]:
    station = _get_scoped_station(station_id, station)
    return await station.records.acquisitions.list_manifests()


@station_router.get("/{station_id}/acquisitions/{acquisition_id}")
async def get_acquisition(station_id: UUID, acquisition_id: UUID, station: StationDep) -> AcquisitionManifest:
    station = _get_scoped_station(station_id, station)
    try:
        return await station.records.acquisitions.get(acquisition_id)
    except ManifestNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@station_router.post("/{station_id}/acquisitions/{acquisition_id}/presets", status_code=201)
async def create_preset_from_acquisition(
    station_id: UUID,
    acquisition_id: UUID,
    body: CreatePresetRequest,
    station: StationDep,
) -> PresetRecord:
    station = _get_scoped_station(station_id, station)
    try:
        acquisition = await station.records.acquisitions.get(acquisition_id)
    except ManifestNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    preset = _parse_preset(acquisition.state_snapshot)
    return await _create_preset(
        station,
        instrument_name=acquisition.instrument,
        name=body.name,
        value=preset,
    )


@station_router.get("/{station_id}/logs")
async def get_logs(
    station_id: UUID,
    station: StationDep,
    after_seq: Annotated[int | None, Query(ge=0)] = None,
    minimum_level: Annotated[int | None, Query(ge=0)] = None,
    node_id: str | None = None,
    limit: Annotated[int, Query(ge=1, le=10_000)] = 500,
) -> list[LogEntry]:
    station = _get_scoped_station(station_id, station)
    if after_seq is None and minimum_level is None and node_id is None:
        return await station.records.logs.tail(limit=limit)
    return await station.records.logs.query(
        after_seq=after_seq or 0,
        minimum_level=minimum_level,
        node_id=node_id,
        limit=limit,
    )


@station_router.get("/{station_id}/acquisitions/{acquisition_id}/logs")
async def get_acquisition_logs(
    station_id: UUID,
    acquisition_id: UUID,
    station: StationDep,
    after_seq: Annotated[int, Query(ge=0)] = 0,
    minimum_level: Annotated[int | None, Query(ge=0)] = None,
    node_id: str | None = None,
    limit: Annotated[int, Query(ge=1, le=10_000)] = 500,
) -> list[LogEntry]:
    station = _get_scoped_station(station_id, station)
    try:
        return await station.records.logs.for_acquisition(
            acquisition_id,
            after_seq=after_seq,
            minimum_level=minimum_level,
            node_id=node_id,
            limit=limit,
        )
    except ManifestNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@station_router.websocket("/{station_id}/ws", name="station_state_websocket")
async def station_state_websocket(websocket: WebSocket, station_id: UUID) -> None:
    if websocket.app.state.station.config.id != station_id:
        await websocket.close(code=1008)
        return
    await websocket.app.state.realtime.serve_state(websocket)


@station_router.websocket("/{station_id}/preview/ws", name="station_preview_websocket")
async def station_preview_websocket(websocket: WebSocket, station_id: UUID) -> None:
    if websocket.app.state.station.config.id != station_id:
        await websocket.close(code=1008)
        return
    await websocket.app.state.realtime.serve_preview(websocket)


@station_router.websocket("/{station_id}/logs/ws", name="station_logs_websocket")
async def station_logs_websocket(websocket: WebSocket, station_id: UUID) -> None:
    if websocket.app.state.station.config.id != station_id:
        await websocket.close(code=1008)
        return
    await websocket.app.state.realtime.serve_logs(websocket)


@instrument_router.post("/undo", status_code=204)
async def undo(instrument: InstrumentDep) -> None:
    """Undo the most recent recorded edit in this instrument session."""
    await instrument.undo()


@instrument_router.post("/redo", status_code=204)
async def redo(instrument: InstrumentDep) -> None:
    """Redo the most recently undone edit in this instrument session."""
    await instrument.redo()


@instrument_router.post("/profile/active")
async def activate_profile(body: _ActivateProfile, instrument: InstrumentDep) -> dict[str, str]:
    return {"active": await instrument.set_active_profile(body.profile_id)}


@instrument_router.post("/presets", status_code=201)
async def create_preset_from_current_state(
    body: CreatePresetRequest,
    station: ScopedStationDep,
    instrument: InstrumentDep,
) -> PresetRecord:
    return await _create_preset(
        station,
        instrument_name=instrument.path.stem,
        name=body.name,
        value=InstrumentPreset.from_state(instrument.state.value),
    )


@instrument_router.post("/presets/{preset_id}/apply", status_code=204)
async def apply_preset(
    preset_id: UUID,
    station: ScopedStationDep,
    instrument: InstrumentDep,
) -> None:
    preset = await _get_preset(station, preset_id)
    instrument_name = instrument.path.stem
    if preset.instrument != instrument_name:
        raise HTTPException(
            status_code=409,
            detail=f"preset '{preset_id}' belongs to '{preset.instrument}', not '{instrument_name}'",
        )
    await instrument.apply_preset(_parse_preset(preset.value))


@instrument_router.patch("/profile", response_model_exclude_unset=True)
async def update_profile(patch: ProfilePatch, instrument: InstrumentDep) -> Change[tuple[str, ProfilePatch]]:
    return await instrument.update_profile(patch)


@instrument_router.patch("/profile/sync/{generator_uid}", status_code=204)
async def update_signals(generator_uid: str, signals: Signals, instrument: InstrumentDep) -> None:
    await instrument.update_signals(generator_uid, signals)


@instrument_router.post("/settings/apply", status_code=204)
async def apply_settings(instrument: InstrumentDep) -> None:
    await instrument.apply_settings()


@instrument_router.post("/routing/apply", status_code=204)
async def apply_routing_rule(instrument: InstrumentDep, dimension: str | None = None) -> None:
    """Apply the rule for one dimension, or all dimensions when omitted."""
    await instrument.apply_routing_rule(dimension)


@instrument_router.put("/routing/{dimension}/rule")
async def set_routing_rule(
    dimension: str,
    rule: RoutingRule,
    instrument: InstrumentDep,
    edit_id: UUID | None = None,
) -> Change[RoutingRule | None]:
    return await instrument.set_routing_rule(dimension, rule, edit_id=edit_id)


@instrument_router.post("/routing/{dimension}/select", status_code=204)
async def select_route(
    dimension: str,
    body: _SelectRoute,
    instrument: InstrumentDep,
) -> None:
    await instrument.select_route(dimension, body.route)


@instrument_router.post("/default/save", status_code=204)
async def save_as_default(body: _DefaultScope, instrument: InstrumentDep) -> None:
    if body.include is None:
        await instrument.save_as_default()
    else:
        await instrument.save_as_default(body.include)


@instrument_router.post("/default/restore", status_code=204)
async def restore_default(body: _DefaultScope, instrument: InstrumentDep) -> None:
    if body.include is None:
        await instrument.restore_default()
    else:
        await instrument.restore_default(body.include)


@instrument_router.patch("/optics", status_code=204)
async def update_optics(body: _OpticsUpdate, instrument: InstrumentDep) -> None:
    await instrument.update_optics(o3=body.o3, tube_lenses=body.tube_lenses)


@instrument_router.patch("/channels/{channel_id}", response_model_exclude_unset=True)
async def update_channel(channel_id: str, patch: ChannelPatch, instrument: InstrumentDep) -> Change[ChannelPatch]:
    return await instrument.update_channel(channel_id, patch)


@instrument_router.patch("/output", response_model_exclude_unset=True)
async def update_output(patch: WriterPatch, instrument: InstrumentDep) -> Change[WriterPatch]:
    return await instrument.update_output(patch)


@instrument_router.patch("/metadata")
async def update_metadata(fields: dict[str, Any], instrument: InstrumentDep) -> Change[dict[str, Any]]:
    return await instrument.update_metadata(**fields)


@instrument_router.put("/metadata/schema", status_code=204)
async def set_metadata_schema(body: _MetadataSchema, instrument: InstrumentDep) -> None:
    await instrument.set_metadata_schema(body.target)


@instrument_router.post("/tasks")
async def add_task(task: AcquisitionTask, instrument: InstrumentDep) -> Change[list[AcquisitionTask]]:
    return await instrument.add_task(task)


@instrument_router.put("/tasks/order")
async def reorder_tasks(body: _TaskOrder, instrument: InstrumentDep) -> Change[list[AcquisitionTask]]:
    return await instrument.reorder_tasks(body.ids)


@instrument_router.patch("/tasks/{task_id}")
async def update_task(
    task_id: str,
    patch: TaskPatch,
    instrument: InstrumentDep,
    edit_id: UUID | None = None,
) -> Change[AcquisitionTask]:
    return await instrument.update_task(task_id, patch, edit_id=edit_id)


@instrument_router.delete("/tasks")
async def remove_tasks(instrument: InstrumentDep, ids: Annotated[list[str], Query()]) -> Change[list[AcquisitionTask]]:
    return await instrument.remove_tasks(ids)


@instrument_router.post("/preview/start", status_code=204)
async def start_preview(instrument: InstrumentDep) -> None:
    await instrument.start_preview()


@instrument_router.post("/preview/stop", status_code=204)
async def stop_preview(instrument: InstrumentDep) -> None:
    await instrument.stop_preview()


@instrument_router.put("/preview/channels", status_code=204)
async def set_preview_channels(body: _PreviewChannels, instrument: InstrumentDep) -> None:
    await instrument.set_preview_channels(body.channel_ids)


@instrument_router.post("/preview/snapshot")
async def take_snapshot(instrument: InstrumentDep, body: _SnapshotRequest | None = None) -> SnapshotResult:
    return await instrument.snapshot(save_tiff=(body or _SnapshotRequest()).save_tiff)


@instrument_router.post("/diagnostics/snr")
async def run_snr_diagnostics(
    station_id: UUID,
    session_id: UUID,
    request: Request,
    instrument: InstrumentDep,
    body: _SnrDiagnosticsRequest | None = None,
) -> SnrReportResult:
    req = body or _SnrDiagnosticsRequest()
    return await instrument.run_snr_diagnostics(
        num_frames=req.num_frames,
        dark_frames=req.dark_frames,
        report_url_for=lambda rid: (
            request.url_for("get_snr_report_html", station_id=station_id, session_id=session_id, report_id=rid).path
        ),
    )


@instrument_router.get("/diagnostics/reports/{report_id}", response_class=HTMLResponse)
async def get_snr_report_html(report_id: str, instrument: InstrumentDep) -> HTMLResponse:
    try:
        return HTMLResponse(content=await asyncio.to_thread(instrument.get_snr_report_html, report_id))
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@instrument_router.post("/calibrations/stage-camera/task")
async def add_stage_camera_task(
    instrument: InstrumentDep, body: _StageCameraTaskRequest | None = None
) -> AcquisitionTask:
    return await instrument.add_stage_camera_task(**(body or _StageCameraTaskRequest()).model_dump())


@instrument_router.get("/calibrations/stage-camera")
async def list_stage_camera_calibrations(
    station_id: UUID, session_id: UUID, request: Request, instrument: InstrumentDep
) -> list[StageCameraCalibrationInfo]:
    def report_url(calibration_id: str) -> str:
        return request.url_for(
            "get_stage_camera_report_html", station_id=station_id, session_id=session_id, calibration_id=calibration_id
        ).path

    found = await asyncio.to_thread(instrument.stage_camera_calibrations)
    return [info.model_copy(update={"report_url": report_url(info.calibration_id)}) for info in found]


@instrument_router.get("/calibrations/stage-camera/{calibration_id}/report", response_class=HTMLResponse)
async def get_stage_camera_report_html(calibration_id: str, instrument: InstrumentDep) -> HTMLResponse:
    try:
        return HTMLResponse(content=await asyncio.to_thread(instrument.get_stage_camera_report_html, calibration_id))
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@instrument_router.post("/calibrations/stage-camera/{calibration_id}/accept", status_code=204)
async def accept_stage_camera_calibration(
    calibration_id: str,
    instrument: InstrumentDep,
    body: _StageCameraAcceptRequest | None = None,
) -> None:
    try:
        await instrument.accept_stage_camera_calibration(
            calibration_id, camera_ids=body.camera_ids if body is not None else None
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@instrument_router.delete("/optics/cameras/{camera_id}/calibrated-pixel-size", status_code=204)
async def clear_calibrated_pixel_size(camera_id: str, instrument: InstrumentDep) -> None:
    await instrument.clear_calibrated_pixel_size(camera_id)


@instrument_router.get("/devices/{device_id}/properties")
async def get_device_properties(
    device_id: str,
    instrument: InstrumentDep,
    props: list[str] | None = None,
) -> PropResults:
    try:
        return await instrument.get_device_properties(device_id, props)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error.args[0])) from error


@instrument_router.patch("/devices/{device_id}/properties")
async def set_device_properties(device_id: str, body: _SetProps, instrument: InstrumentDep) -> PropResults:
    try:
        return await instrument.set_device_properties(device_id, body.properties)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error.args[0])) from error


@instrument_router.post("/devices/{device_id}/commands/{command_name}")
async def execute_device_command(
    device_id: str,
    command_name: str,
    body: _ExecuteCommand,
    instrument: InstrumentDep,
) -> Result:
    try:
        return await instrument.execute_device_command(device_id, command_name, body.args, body.kwargs)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error.args[0])) from error


@instrument_router.get("/acquisition/options")
async def get_acquisition_options(instrument: InstrumentDep) -> _AcquisitionOptions:
    return _AcquisitionOptions(continue_on_error=instrument.continue_on_error_next)


@instrument_router.post("/acquisition/options", status_code=204)
async def set_acquisition_options(body: _AcquisitionOptions, instrument: InstrumentDep) -> None:
    await instrument.set_continue_on_error_next(body.continue_on_error)


@instrument_router.post("/acquisition")
async def start_acquisition(body: AcquisitionRequest, instrument: InstrumentDep) -> AcquisitionManifest:
    try:
        return await instrument.start_acquisition(body)
    except OSError as error:
        raise HTTPException(status_code=422, detail=f"destination not writable: {error}") from error


@instrument_router.post("/acquisition/pause", status_code=204)
async def pause_acquisition(instrument: InstrumentDep) -> None:
    await instrument.pause_acquisition()


@instrument_router.post("/acquisition/resume", status_code=204)
async def resume_acquisition(instrument: InstrumentDep) -> None:
    await instrument.resume_acquisition()


@instrument_router.post("/acquisition/stop", status_code=204)
async def stop_acquisition(instrument: InstrumentDep) -> None:
    await instrument.stop_acquisition()


class _ScoutRequest(BaseModel):
    x_range_um: tuple[float, float] = (20000.0, 130000.0)
    y_range_um: tuple[float, float] = (20000.0, 82000.0)
    y_step_um: float = 4000.0
    edge_band_um: float = 2000.0
    z_positions_um: list[float] | None = None
    z_probe_points: int = 0
    z_probe_span_um: float | None = None
    speed_um_s: float = 5000.0
    acceleration_um_s2: float = 2500.0
    ramptime_ms: float = 50.0
    exposure_ms: float | None = None
    laser_id: str | None = None
    laser_power_mw: float | None = None
    task_id: str = "scout-roi"
    spacing_um: float = 4.0
    dwell_time_ms: float = 2.5


@instrument_router.get("/scout")
async def get_scout_status(instrument: InstrumentDep) -> ScoutJobStatus:
    return instrument.scout_status()


@instrument_router.post("/scout/cancel")
async def cancel_scout(instrument: InstrumentDep) -> ScoutJobStatus:
    return instrument.cancel_scout()


@instrument_router.post("/scout")
async def start_scout(
    station: ScopedStationDep,
    instrument: InstrumentDep,
    body: _ScoutRequest | None = None,
) -> ScoutJobStatus:
    req = body or _ScoutRequest()
    roots = _scout_roots(station)
    store_root = roots[0] if roots else (Path.home() / ".voxel" / "store")
    stamp = datetime.datetime.now(tz=datetime.UTC).strftime("%Y%m%d-%H%M%S")
    overview_path = store_root / "scouts" / f"scout-{stamp}.ome.zarr"
    cfg = ScoutConfig(
        x_range_um=req.x_range_um,
        y_range_um=req.y_range_um,
        y_step_um=req.y_step_um,
        edge_band_um=req.edge_band_um,
        z_positions_um=tuple(float(z) for z in req.z_positions_um) if req.z_positions_um else (),
        z_probe_points=req.z_probe_points,
        z_probe_span_um=req.z_probe_span_um if req.z_probe_span_um is not None else 2000.0,
        speed_um_s=req.speed_um_s,
        acceleration_um_s2=req.acceleration_um_s2,
        ramptime_ms=req.ramptime_ms,
    )
    try:
        return await instrument.start_scout(
            cfg,
            overview_path=overview_path,
            laser_id=req.laser_id,
            laser_power_mw=req.laser_power_mw,
            exposure_ms=req.exposure_ms,
            task_id=req.task_id,
            spacing_um=req.spacing_um,
            dwell_time_ms=req.dwell_time_ms,
            resolve_z_if_empty=not req.z_positions_um,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


api_router = APIRouter()
api_router.include_router(station_router)
api_router.include_router(instrument_router)


__all__ = ["api_router"]
