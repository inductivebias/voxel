import asyncio
import socketserver
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress

import pytest
from vxl_drivers.axes import newport_xps
from vxl_drivers.axes.newport_xps import NewportXpsAxis, NewportXpsContinuousScanner, NewportXpsError, NewportXpsHub

from vxl.devices.axes.continuous import ContinuousAxisController

_EOT = b",EndOfAPI"
_INACTIVE = set(range(10)) | set(range(20, 37)) | {42, 50, 63}


class _Group:
    def __init__(self, status: int = 11) -> None:
        self.status = status
        self.pos_mm = 0.0
        self.limits = [-25.0, 25.0]
        self.sgamma = [20.0, 100.0, 0.005, 0.05]
        self.backlash: tuple[float, str] = (0.0, "Disable")
        self.pos_err = 0
        self.pco_enabled = False
        self.pco_prescaler: float | None = None
        self.abort = threading.Event()


class FakeXpsServer:
    def __init__(self, statuses: dict[str, int] | None = None) -> None:
        self.groups: dict[str, _Group] = {g: _Group(s) for g, s in (statuses or {"Group1": 11}).items()}
        self.commands: list[str] = []
        self.lock = threading.Lock()
        self.fragment_replies = False
        self.bare_void_replies = False
        self.block_moves = False
        self.move_delay_s = 0.01
        self.abort_block_s = 0.0
        self.jog_disable_rejects = 0
        self.jog_param_error = 0
        self.drift_on_pco_enable_mm = 0.0
        self.drop_on_cmd: str | None = None
        self.hang_on_cmd: str | None = None
        self.fail_next: dict[str, int] = {}
        self.errors = {
            -22: "Function not allowed",
            -27: "Move aborted",
            -35: "Exceeds travel limits",
            -42: "Jog velocity out of range",
        }
        self._srv = _ThreadedTcp(self)
        self.host, self.port = str(self._srv.server_address[0]), int(self._srv.server_address[1])
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()

    def handle(self, cmd: str) -> str | None:
        assert ",EndOfAPI" not in cmd
        assert "\n" not in cmd
        assert "\r" not in cmd
        assert not cmd.startswith("GroupKill(")
        with self.lock:
            self.commands.append(cmd)
        if self.drop_on_cmd and cmd.startswith(self.drop_on_cmd):
            return None
        if self.hang_on_cmd and cmd.startswith(self.hang_on_cmd):
            time.sleep(0.25)
        name, _, raw_args = cmd.rstrip(")").partition("(")
        args = [a.strip() for a in raw_args.split(",")] if raw_args else []
        if name in self.fail_next:
            return f"{self.fail_next.pop(name)},"
        if name == "FirmwareVersionGet":
            return "0,XPS-D8 Firmware V1.4"
        if name == "ErrorStringGet":
            code = int(args[0])
            return f"0,{self.errors.get(code, f'XPS error {code}')}"
        grp = self.groups.setdefault(args[0].split(".", 1)[0], _Group())
        if name in {"GroupMoveAbsolute", "GroupMoveRelative", "GroupHomeSearch"}:
            return self._motion(name, grp, args)
        return self._control(name, grp, args)

    def _motion(self, name: str, grp: _Group, args: list[str]) -> str:
        with self.lock:
            grp.abort.clear()
            grp.status = 43 if name == "GroupHomeSearch" else 44
        if (self.block_moves or self.move_delay_s > 0) and grp.abort.wait(timeout=self.move_delay_s):
            with self.lock:
                grp.status = 11
            return "-27,"
        with self.lock:
            target = (
                0.0
                if name == "GroupHomeSearch"
                else (grp.pos_mm + float(args[1]) if "Relative" in name else float(args[1]))
            )
            if not grp.limits[0] <= target <= grp.limits[1]:
                grp.status = 11
                return "-35,"
            grp.pos_mm, grp.status = target, 11
            return "0,"

    def _control(self, name: str, grp: _Group, args: list[str]) -> str:
        if name == "GroupMoveAbort":
            if self.abort_block_s > 0:
                time.sleep(self.abort_block_s)
            grp.abort.set()
            return "0,"
        with self.lock:
            if name == "GroupStatusGet":
                return f"0,{grp.status}"
            if name == "GroupStatusStringGet":
                return f"0,State {args[0]}"
            if name == "GroupPositionCurrentGet":
                return f"0,{grp.pos_mm:.13g}"
            if name == "GroupInitialize":
                grp.status, grp.sgamma = 42, _Group().sgamma
            elif name == "GroupMotionEnable":
                grp.status = 11
            elif name == "GroupJogModeEnable":
                grp.status = 47
            elif name == "GroupJogParametersSet":
                if self.jog_param_error:
                    return f"{self.jog_param_error},"
            elif name == "GroupJogModeDisable":
                if self.jog_disable_rejects > 0:
                    self.jog_disable_rejects -= 1
                    return "-22,"
                grp.status = 11
            elif name == "PositionerUserTravelLimitsGet":
                return f"0,{grp.limits[0]:.13g},{grp.limits[1]:.13g}"
            elif name == "PositionerUserTravelLimitsSet":
                grp.limits = [float(args[1]), float(args[2])]
            elif name == "PositionerSGammaParametersGet":
                return "0," + ",".join(f"{v:.13g}" for v in grp.sgamma)
            elif name == "PositionerSGammaParametersSet":
                grp.sgamma = [float(v) for v in args[1:5]]
            elif name == "PositionerBacklashGet":
                return f"0,{grp.backlash[0]:.13g},{grp.backlash[1]}"
            elif name == "PositionerBacklashSet":
                grp.backlash = (float(args[1]), "Enable" if float(args[1]) > 0 else "Disable")
            elif name == "PositionerErrorRead":
                return f"0,{grp.pos_err}"
            elif name == "PositionerPositionCompareAquadBPrescalerSet":
                grp.pco_prescaler = float(args[1])
            elif name == "PositionerPositionCompareAquadBAlwaysEnable":
                grp.pco_enabled = True
                grp.pos_mm += self.drift_on_pco_enable_mm
            elif name == "PositionerPositionCompareDisable":
                if grp.status in _INACTIVE:
                    return "-22,"
                grp.pco_enabled = False
            else:
                raise AssertionError(f"Unexpected XPS command: {name}")
            return "0,"


class _Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        srv: FakeXpsServer = self.server.xps  # type: ignore[attr-defined]
        while data := self.request.recv(4096):
            reply = srv.handle(data.decode("latin-1"))
            if reply is None:
                return
            if srv.bare_void_replies and reply.endswith(","):
                reply = reply[:-1]
            wire = reply.encode("latin-1") + _EOT
            with suppress(OSError):
                if srv.fragment_replies:
                    for chunk in (wire[:3], wire[3:9], wire[9:]):
                        if chunk:
                            self.request.sendall(chunk)
                            time.sleep(0.002)
                else:
                    self.request.sendall(wire)


class _ThreadedTcp(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, xps: FakeXpsServer) -> None:
        self.xps = xps
        super().__init__(("127.0.0.1", 0), _Handler)


@contextmanager
def _server(statuses: dict[str, int] | None = None) -> Iterator[tuple[FakeXpsServer, NewportXpsHub]]:
    srv = FakeXpsServer(statuses)
    hub = NewportXpsHub("hub", host=srv.host, port=srv.port, timeout_s=0.5)
    try:
        yield srv, hub
    finally:
        hub.close()
        srv.close()


def _scan_axis(hub: NewportXpsHub, group: str = "Group1", **kw: object) -> NewportXpsAxis:
    defaults: dict[str, object] = {
        "group": group,
        "units": "um",
        "scan_edge_spacing": 5.0,
        "scan_acceleration": 50_000.0,
        "scan_max_speed": 20_000.0,
    }
    defaults.update(kw)
    return NewportXpsAxis("ax", hub=hub, **defaults)  # type: ignore[arg-type]


def test_wire_framing_errors_and_timeouts() -> None:
    with _server() as (srv, hub):
        srv.fragment_replies = True
        assert hub.firmware_version == "XPS-D8 Firmware V1.4"
        assert hub.command("GroupStatusGet(Group1,int *)") == "11"
        srv.fail_next["GroupStatusGet"] = -22
        with pytest.raises(NewportXpsError) as exc:
            hub.command("GroupStatusGet(Group1,int *)")
        assert exc.value.code == -22
        for bare in (False, True):  # void calls may reply "0,,EndOfAPI" or "0,EndOfAPI"
            srv.bare_void_replies = bare
            assert hub.command("GroupMotionEnable(Group1)") == ""
            srv.fail_next["GroupStatusGet"] = -22
            assert hub.command_raw("GroupStatusGet(Group1,int *)") == (-22, "")
        srv.hang_on_cmd = "GroupStatusGet"
        hub.timeout_s = 0.05
        with pytest.raises(TimeoutError):
            hub.command("GroupStatusGet(Group1,int *)")
        srv.hang_on_cmd, hub.timeout_s = None, 0.5
        time.sleep(0.3)  # the late status reply must not be read as the answer to the next command
        with pytest.raises(ConnectionError):
            hub.command("GroupPositionCurrentGet(Group1,double *)")
    with _server() as (srv2, hub2):
        srv2.drop_on_cmd = "GroupStatusGet"
        with pytest.raises(ConnectionError):
            hub2.command("GroupStatusGet(Group1,int *)")


def test_concurrent_poll_abort_and_motion_guards() -> None:
    with _server() as (srv, hub):
        srv.block_moves, srv.move_delay_s = True, 0.4
        ax = NewportXpsAxis("ax", hub=hub, group="Group1", units="um")
        try:
            ax.move_abs(5000.0)
            assert ax.is_moving
            deadline = time.monotonic() + 1.0  # the status poll can reach the server before the move command
            while ax.group_status != 44 and time.monotonic() < deadline:
                time.sleep(0.005)
            assert ax.group_status == 44
            _ = ax.position
            with pytest.raises(RuntimeError, match="already has an active motion"):
                ax.launch_motion("GroupMoveAbsolute(Group1,1)")
            ax.halt()
            assert not ax.is_moving
            assert any(c.startswith("GroupMoveAbort(") for c in srv.commands)
            assert not any(c.startswith("GroupKill(") for c in srv.commands)
            ax.move_abs(50_000.0)
            with pytest.raises(ValueError, match="travel limits"):
                ax.await_movement(timeout_s=1.0)
        finally:
            ax.close()
    with _server() as (srv2, hub2):
        srv2.block_moves, srv2.move_delay_s, srv2.abort_block_s = True, 0.3, 0.15
        hub2.timeout_s = 0.05
        ax2 = NewportXpsAxis("ax2", hub=hub2, group="Group1", units="um")
        try:
            ax2.move_abs(1000.0)
            with pytest.raises(TimeoutError):
                ax2.halt()
        finally:
            srv2.abort_block_s, hub2.timeout_s = 0.0, 0.5
            ax2.close()


def test_jog_lifecycle_and_error_recovery() -> None:
    with _server() as (srv, hub):
        ax = NewportXpsAxis("ax", hub=hub, group="Group1", units="um")
        try:
            ax.move_vel(1000.0)
            assert ax.group_status == 47
            ax.move_vel(-2000.0)
            assert sum(c.startswith("GroupJogModeEnable(") for c in srv.commands) == 1
            srv.jog_disable_rejects = 2
            ax.move_vel(0.0)
            assert ax.group_status == 11
            ax.move_vel(500.0)
            ax.move_abs(100.0, wait=True)
            assert ax.group_status == 11
            srv.jog_param_error = -42
            with pytest.raises(ValueError, match="out of range"):
                ax.move_vel(9e9)
            assert ax.group_status == 11
        finally:
            ax.close()


def test_go_home_state_machine_and_enable_motion() -> None:
    with _server({"Group1": 0, "Group2": 42, "Group3": 20, "Group4": 0}) as (srv, hub):
        a1 = _scan_axis(hub, group="Group1", speed=12_000.0, acceleration=80_000.0, max_jerk_time_s=0.02)
        a2 = NewportXpsAxis("a2", hub=hub, group="Group2", units="mm")
        a3 = NewportXpsAxis("a3", hub=hub, group="Group3", units="mm")
        a4 = _scan_axis(hub, group="Group4")
        try:
            a1.go_home(wait=True)
            assert a1.group_status == 11
            assert a1.speed == pytest.approx(12_000.0)
            assert any(c.startswith("GroupInitialize(Group1)") for c in srv.commands)
            a1.lower_limit, a1.upper_limit = -10_000.0, 10_000.0
            a1.home = 2500.0
            a1.move_abs(5000.0, wait=True)
            a1.go_home(wait=True)
            assert a1.position == pytest.approx(2500.0)
            scanner = a1.get_continuous_scanner()
            assert scanner is not None
            assert scanner.info.ramptime_ms == pytest.approx(20.0)
            srv.groups["Group1"].status = 7  # e.g. after GroupKill; GroupInitialize resets SGamma
            a1.go_home(wait=True)
            assert srv.groups["Group1"].sgamma == pytest.approx([12.0, 80.0, 0.005, 0.02])
            a2.go_home(wait=True)
            assert any(c.startswith("GroupHomeSearch(Group2)") for c in srv.commands)
            with pytest.raises(RuntimeError, match=r"enable_motion\(\)"):
                a3.go_home()
            a3.enable_motion()
            assert a3.group_status == 11
            a4.go_home(wait=True)  # no jerk time configured: the scan ramp is read once the group is initialized
            scanner4 = a4.get_continuous_scanner()
            assert scanner4 is not None
            assert scanner4.info.ramptime_ms == pytest.approx(50.0)
        finally:
            for ax in (a1, a2, a3, a4):
                ax.close()


def test_units_logical_offset_limits_and_properties() -> None:
    with _server() as (srv, hub):
        ax = NewportXpsAxis("ax", hub=hub, group="Group1", units="um")
        try:
            ax.move_abs(2000.0, wait=True)
            ax.set_zero_here()
            assert ax.position == pytest.approx(0.0)
            assert ax.device_position == pytest.approx(2000.0)
            ax.move_rel(500.0, wait=True)
            assert ax.position == pytest.approx(500.0)
            assert ax.device_position == pytest.approx(2500.0)
            ax.set_logical_position(100.0)
            assert ax.lower_limit == pytest.approx(-27_400.0)
            ax.lower_limit, ax.upper_limit = -5000.0, 5000.0
            assert srv.groups["Group1"].limits == pytest.approx([-2.6, 7.4])
            with pytest.raises(ValueError, match="outside limits"):
                ax.home = 6000.0
            assert ax.backlash == 0.0
            ax.backlash = 12.5
            assert ax.backlash == pytest.approx(12.5)
            assert ax.is_homed
            assert ax.group_status_string == "State 11"
        finally:
            ax.close()


def test_continuous_scan_lifecycle_and_faults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(newport_xps, "_SCAN_OUTPUT_SETTLE_S", 0.0)
    with _server() as (srv, hub):
        ax = _scan_axis(hub, scan_pco_prescaler=2.0, scan_min_jerk_time_s=0.01, scan_max_jerk_time_s=0.04)
        sc = ax.get_continuous_scanner()
        assert isinstance(sc, NewportXpsContinuousScanner)
        try:
            assert sc.info.ramptime_ms == pytest.approx(40.0)
            with pytest.raises(ValueError, match="scan speed"):
                sc.prepare(start=0.0, speed=25_000.0)
            snap = sc.prepare(start=0.0, speed=10_000.0)
            assert snap["position"] == pytest.approx(0.0)
            assert srv.groups["Group1"].pco_enabled
            assert srv.groups["Group1"].pco_prescaler == 2.0
            with pytest.raises(RuntimeError, match="Cannot jog"):
                ax.move_vel(100.0)
            sc.start(4000.0)
            while sc.is_scanning():
                time.sleep(0.005)
            out = sc.finish(4000.0)
            assert out["position"] == pytest.approx(4000.0)
            assert not srv.groups["Group1"].pco_enabled
            assert ax.speed == pytest.approx(20_000.0)
            srv.drift_on_pco_enable_mm = 0.01
            with pytest.raises(RuntimeError, match="unsettled"):
                sc.prepare(start=4000.0, speed=10_000.0)
            assert not srv.groups["Group1"].pco_enabled
            assert ax.speed == pytest.approx(20_000.0)
            srv.drift_on_pco_enable_mm = 0.0
            sc.prepare(start=ax.position, speed=10_000.0)
            srv.fail_next["PositionerSGammaParametersSet"] = -22
            with pytest.raises(RuntimeError, match="restore_sgamma"):
                sc.reset()
            assert sc.originals is not None
            sc.reset()
            assert sc.originals is None
        finally:
            ax.close()


async def test_continuous_axis_controller_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(newport_xps, "_SCAN_OUTPUT_SETTLE_S", 0.0)
    with _server() as (srv, hub):
        ax = _scan_axis(hub)
        ctrl = ContinuousAxisController(ax)
        try:
            ax.move_abs(1000.0, wait=True)
            ax.set_zero_here()
            prep = await ctrl.prepare_continuous_scan(start=0.0, speed=10_000.0)
            assert prep["position"] == pytest.approx(0.0)
            assert srv.groups["Group1"].pco_enabled
            await ctrl.start_continuous_scan(target=3000.0)
            for _ in range(100):
                if not await ctrl.continuous_scan_moving():
                    break
                await asyncio.sleep(0.005)
            fin = await ctrl.finish_continuous_scan(target=3000.0)
            assert fin["position"] == pytest.approx(3000.0)
            assert not srv.groups["Group1"].pco_enabled
        finally:
            await ctrl.close()
            ax.close()
