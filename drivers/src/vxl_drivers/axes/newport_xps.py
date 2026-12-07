"""Newport XPS-D motion controller and continuous-axis driver over raw TCP (port 5001)."""

import socket
import threading
import time
from collections.abc import Sequence
from contextlib import suppress
from typing import Any

from rigup import Device, describe
from vxl.devices.axes.continuous import ContinuousAxis, ContinuousScanInfo, ContinuousScanner
from vxl.devices.base import DeviceType

DEFAULT_PORT, DEFAULT_TIMEOUT_S = 5001, 5.0
_POLL_INTERVAL_S, _SCAN_OUTPUT_SETTLE_S = 0.05, 0.2
_SCAN_TOL = {"nm": 1000.0, "um": 1.0, "mm": 0.001}
_UNIT_TO_MM = {"mm": 1.0, "um": 1e-3, "nm": 1e-6}
_EOT = b",EndOfAPI"
_ERR_NOT_ALLOWED, _ERR_ABORTED, _ERR_TRAVEL_LIMITS, _ERR_JOG_OUT_OF_RANGE = -22, -27, -35, -42
_NOT_INIT_STATES = frozenset(range(10)) | {50, 63}
_READY_STATES, _DISABLED_STATES = frozenset(range(10, 20)), frozenset(range(20, 37))
_STATE_NOT_REFERENCED, _STATE_JOGGING = 42, 47
_MOVING_STATES = frozenset({43, 44, 45, 46, 47, 48})


class NewportXpsError(RuntimeError):
    def __init__(self, code: int, message: str = "") -> None:
        self.code, self.xps_message = code, message
        super().__init__(f"Newport XPS error {code}: {message}" if message else f"Newport XPS error {code}")


def _xps_rpc(sock: socket.socket | None, rx: bytearray, cmd: str, timeout_s: float | None) -> tuple[int, str]:
    if sock is None or sock.fileno() == -1:
        raise ConnectionError("Newport XPS socket is closed")
    try:
        sock.settimeout(timeout_s)
        sock.sendall(cmd.encode("latin-1"))
        while (end := rx.find(_EOT)) == -1:
            if not (chunk := sock.recv(4096)):
                raise ConnectionError(f"Newport XPS closed connection on {cmd!r}")
            rx.extend(chunk)
    except OSError:
        # Drop the socket: a late reply would otherwise be read as the answer to the next command.
        rx.clear()
        _xps_close(sock)
        raise
    # Void calls may reply "0,EndOfAPI" or "0,,EndOfAPI"; both parse to an empty payload.
    code_str, _, payload = bytes(rx[:end]).decode("latin-1").partition(",")
    del rx[: end + len(_EOT)]
    return int(code_str), payload


def _xps_close(sock: socket.socket | None) -> None:
    if sock is not None:
        for fn in (lambda: sock.shutdown(socket.SHUT_RDWR), sock.close):
            with suppress(OSError):
                fn()


class NewportXpsHub(Device[DeviceType]):
    """Shared status/control TCP connection to a Newport XPS-D controller."""

    def __init__(self, uid: str, *, host: str, port: int = DEFAULT_PORT, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        super().__init__(uid=uid)
        self.host, self.port, self.timeout_s, self.lock = host.strip(), port, timeout_s, threading.RLock()
        self._rx = bytearray()
        self._sock: socket.socket | None = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        try:
            self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.firmware_version = self.command("FirmwareVersionGet(char *)").strip()
        except Exception:
            self.close()
            raise

    def error_string(self, code: int) -> str:
        with self.lock:
            try:
                err, payload = _xps_rpc(self._sock, self._rx, f"ErrorStringGet({code},char *)", self.timeout_s)
            except OSError:
                return f"error {code}"
            return msg if err == 0 and (msg := payload.strip()) else f"error {code}"

    def command_raw(self, cmd: str) -> tuple[int, str]:
        with self.lock:
            return _xps_rpc(self._sock, self._rx, cmd, self.timeout_s)

    def command(self, cmd: str) -> str:
        with self.lock:
            err, payload = _xps_rpc(self._sock, self._rx, cmd, self.timeout_s)
            if err != 0:
                raise NewportXpsError(err, self.error_string(err))
            return payload

    def close(self) -> None:
        sock, self._sock = self._sock, None
        _xps_close(sock)


class NewportXpsContinuousScanner(ContinuousScanner):
    """Constant-speed scan exporting quadrature A/B via XPS-D PCO."""

    def __init__(self, ax: "NewportXpsAxis", info: ContinuousScanInfo, opts: Sequence[float | None]) -> None:
        self._ax, self._info, (self._jmin, self._jmax, self._prescaler) = ax, info, opts
        self._tol, self.originals, self._started = _SCAN_TOL[ax.units], None, False
        self._ramp_known = self._jmax is not None
        ax.disable_pco(ignore_inactive=True)

    @property
    def info(self) -> ContinuousScanInfo:
        # Without scan_max_jerk_time_s the scan uses the controller's jerk time; read it once the group is initialized.
        if not self._ramp_known and self._ax.group_status not in _NOT_INIT_STATES:
            self._info = self._info.model_copy(update={"ramptime_ms": self._ax.sgamma_mm()[3] * 1000.0})
            self._ramp_known = True
        return self._info

    def _orig(self) -> list[float]:
        if self.originals is None:
            raise RuntimeError("prepare the continuous scan first")
        return self.originals

    def _require_settled(self, ctx: str, expected: float) -> tuple[float, int]:
        ax = self._ax
        status, pos = ax.group_status, ax.position
        err = int(ax.hub.command(f"PositionerErrorRead({ax.positioner},int *)").split(",", 1)[0])
        if ax.motion_active or status not in _READY_STATES or err != 0 or abs(pos - expected) > self._tol:
            raise RuntimeError(f"XPS {ax.group!r} unsettled at scan {ctx} (status={status}, err={err}, pos={pos:g})")
        return pos, status

    def prepare(self, *, start: float, speed: float) -> dict[str, Any]:
        if not 0 < speed <= self._info.max_speed:
            raise ValueError(f"scan speed {speed:g} outside (0, {self._info.max_speed:g}]")
        ax, p = self._ax, self._ax.positioner
        with ax.hub.lock:
            if self.originals is not None:
                raise RuntimeError("continuous scan is already prepared")
            ax.exit_jog()
            self._require_settled("start", start)
            self.originals, self._started = ax.sgamma_mm(), False
        try:
            with ax.hub.lock:
                jmin = self.originals[2] if self._jmin is None else self._jmin
                jmax = self.originals[3] if self._jmax is None else self._jmax
                ax.set_sgamma((speed * ax.scale, self._info.acceleration * ax.scale, jmin, jmax))
                if self._prescaler is not None:
                    ax.hub.command(f"PositionerPositionCompareAquadBPrescalerSet({p},{self._prescaler:.13g})")
                ax.hub.command(f"PositionerPositionCompareAquadBAlwaysEnable({p})")
            time.sleep(_SCAN_OUTPUT_SETTLE_S)
            with ax.hub.lock:
                pos, status = self._require_settled("start", start)
        except BaseException:
            self.reset()
            raise
        return {"position": pos, "origin": pos, "moving": False, "status": status}

    def start(self, target: float) -> None:
        ax = self._ax
        with ax.hub.lock:
            self._orig()
            if self._started:
                raise RuntimeError("continuous scan already started")
            self._started = True
            ax.launch_motion(f"GroupMoveAbsolute({ax.group},{target * ax.scale + ax.offset_mm:.13g})")

    def is_scanning(self) -> bool:
        self._orig()
        ax = self._ax
        status = ax.group_status
        ax.raise_motion_error()
        if status == 44 or ax.motion_active:
            return True
        if status in _READY_STATES:
            return False
        raise RuntimeError(f"XPS group {ax.group!r} entered unexpected status {status} during scan")

    def finish(self, target: float) -> dict[str, Any]:
        ax = self._ax
        with ax.hub.lock:
            orig = self._orig()
            ax.raise_motion_error()
            pos, status = self._require_settled("target", target)
            ax.hub.command(f"PositionerPositionCompareDisable({ax.positioner})")
            ax.set_sgamma(orig)
            self.originals, self._started = None, False
        return {"position": pos, "origin": pos, "moving": False, "status": status}

    def reset(self) -> None:
        ax, errs = self._ax, []
        for step, fn in (
            ("pco_disable", lambda: ax.disable_pco(ignore_inactive=True)),
            ("stop", lambda: ax.halt() if ax.is_moving else None),
            ("restore_sgamma", lambda: ax.set_sgamma(self.originals) if self.originals is not None else None),
        ):
            try:
                fn()
            except Exception as err:
                errs.append(f"{step}: {err}")
        if not any(e.startswith("restore_sgamma") for e in errs):
            self.originals = None
        self._started = False
        if errs:
            raise RuntimeError(f"reset XPS scan failed ({'; '.join(errs)})")


class NewportXpsAxis(ContinuousAxis):
    """Single-axis stage controlled through a ``NewportXpsHub``."""

    def __init__(
        self,
        uid: str,
        *,
        hub: NewportXpsHub,
        group: str,
        positioner: str | None = None,
        units: str = "um",
        speed: float | None = None,
        acceleration: float | None = None,
        min_jerk_time_s: float | None = None,
        max_jerk_time_s: float | None = None,
        scan_edge_spacing: float | None = None,
        scan_acceleration: float | None = None,
        scan_max_speed: float | None = None,
        scan_min_jerk_time_s: float | None = None,
        scan_max_jerk_time_s: float | None = None,
        scan_pco_prescaler: float | None = None,
    ) -> None:
        if len({scan_edge_spacing is None, scan_acceleration is None, scan_max_speed is None}) > 1:
            raise ValueError("configure scan_edge_spacing, scan_acceleration and scan_max_speed together")
        super().__init__(uid=uid, units=units)
        self.hub, self.group = hub, group.strip()
        self.positioner = f"{self.group}.Pos" if positioner is None else positioner.strip()
        self.firmware_version = hub.firmware_version
        self.scale, self.offset_mm, self._home_hw_mm = _UNIT_TO_MM[units], 0.0, 0.0
        self._motion_lock, self._motion_thread, self._motion_error = threading.Lock(), None, None
        self._motion_rx, self._scanner = bytearray(), None
        self._motion_sock: socket.socket | None = socket.create_connection((hub.host, hub.port), timeout=hub.timeout_s)
        try:
            self._motion_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s_mm = None if speed is None else speed * self.scale
            a_mm = None if acceleration is None else acceleration * self.scale
            self._kinematics = (s_mm, a_mm, min_jerk_time_s, max_jerk_time_s)
            if self.group_status not in _NOT_INIT_STATES:
                self._apply_kinematics()
            if scan_edge_spacing is not None and scan_acceleration is not None and scan_max_speed is not None:
                r = (scan_max_jerk_time_s or 0.0) * 1000.0
                s, a, v = scan_edge_spacing, scan_acceleration, scan_max_speed
                info = ContinuousScanInfo(edge_spacing=s, acceleration=a, max_speed=v, ramptime_ms=r)
                opts = (scan_min_jerk_time_s, scan_max_jerk_time_s, scan_pco_prescaler)
                self._scanner = NewportXpsContinuousScanner(self, info, opts)
        except Exception:
            _xps_close(self._motion_sock)
            raise

    def _floats(self, cmd: str) -> list[float]:
        return [float(p) for p in self.hub.command(cmd).split(",") if p.strip()]

    def _limits_mm(self) -> list[float]:
        return self._floats(f"PositionerUserTravelLimitsGet({self.positioner},double *,double *)")[:2]

    def sgamma_mm(self) -> list[float]:
        return self._floats(f"PositionerSGammaParametersGet({self.positioner},double *,double *,double *,double *)")[:4]

    def set_sgamma(self, v: Sequence[float]) -> None:
        p = self.positioner
        self.hub.command(f"PositionerSGammaParametersSet({p},{v[0]:.13g},{v[1]:.13g},{v[2]:.13g},{v[3]:.13g})")

    def _apply_kinematics(self) -> None:
        """Apply the configured speed/acceleration/jerk times; re-applied after every GroupInitialize."""
        if any(v is not None for v in self._kinematics):
            self.set_sgamma([c if v is None else v for c, v in zip(self.sgamma_mm(), self._kinematics, strict=True)])

    def disable_pco(self, *, ignore_inactive: bool) -> None:
        err, _ = self.hub.command_raw(f"PositionerPositionCompareDisable({self.positioner})")
        inactive = _NOT_INIT_STATES | {_STATE_NOT_REFERENCED} | _DISABLED_STATES
        if err != 0 and not (ignore_inactive and err == _ERR_NOT_ALLOWED and self.group_status in inactive):
            raise NewportXpsError(err, self.hub.error_string(err))

    @property
    def motion_active(self) -> bool:
        return self._motion_thread is not None and self._motion_thread.is_alive()

    def raise_motion_error(self) -> None:
        if (err := self._motion_error) is not None:
            self._motion_error = None
            raise err

    def launch_motion(self, cmd: str) -> None:
        def run() -> None:
            try:
                err, _ = _xps_rpc(self._motion_sock, self._motion_rx, cmd, None)
                if err not in {0, _ERR_ABORTED}:
                    m = self.hub.error_string(err)
                    self._motion_error = ValueError(m) if err == _ERR_TRAVEL_LIMITS else NewportXpsError(err, m)
            except BaseException as exc:
                self._motion_error = exc
            if (exc := self._motion_error) is not None:  # wait=False moves may never call await_movement
                self.log.warning("XPS motion %r failed: %s", cmd, exc)

        with self._motion_lock:
            if self.motion_active:
                raise RuntimeError(f"XPS group {self.group!r} already has an active motion command")
            self._motion_error = None
            self._motion_thread = threading.Thread(target=run, daemon=True, name=f"{self.uid}-motion")
            self._motion_thread.start()

    def exit_jog(self) -> None:
        deadline = time.monotonic() + self.hub.timeout_s
        while True:
            with self.hub.lock:
                if self.group_status != _STATE_JOGGING:
                    return
                err, _ = self.hub.command_raw(f"GroupJogModeDisable({self.group})")
                if err == 0:
                    return
                if err != _ERR_NOT_ALLOWED:
                    raise NewportXpsError(err, self.hub.error_string(err))
            if time.monotonic() >= deadline:
                raise TimeoutError(f"XPS group {self.group!r} did not exit jog mode")
            time.sleep(_POLL_INTERVAL_S)

    def _move(self, cmd: str, wait: bool, timeout_s: float | None) -> None:
        self.halt() if self.is_moving else self.exit_jog()
        self.launch_motion(cmd)
        if wait:
            self.await_movement(timeout_s)

    def move_abs(self, position: float, *, wait: bool = False, timeout_s: float | None = None) -> None:
        self._move(f"GroupMoveAbsolute({self.group},{position * self.scale + self.offset_mm:.13g})", wait, timeout_s)

    def move_rel(self, delta: float, *, wait: bool = False, timeout_s: float | None = None) -> None:
        self._move(f"GroupMoveRelative({self.group},{delta * self.scale:.13g})", wait, timeout_s)

    def go_home(self, *, wait: bool = False, timeout_s: float | None = None) -> None:
        self.halt() if self.is_moving else self.exit_jog()
        status = self.group_status
        if status in _NOT_INIT_STATES:
            self.hub.command(f"GroupInitialize({self.group})")
            self._apply_kinematics()
            if self._scanner is not None:
                self.disable_pco(ignore_inactive=True)
        if status in _NOT_INIT_STATES or status == _STATE_NOT_REFERENCED:
            cmd = f"GroupHomeSearch({self.group})"
        elif status in _READY_STATES:
            cmd = f"GroupMoveAbsolute({self.group},{self._home_hw_mm:.13g})"
        else:
            hint = "disabled; call enable_motion()" if status in _DISABLED_STATES else "cannot home"
            raise RuntimeError(f"Group {self.group!r} {hint} (status {status})")
        self.launch_motion(cmd)
        if wait:
            self.await_movement(timeout_s)

    def halt(self) -> None:
        # Never use GroupKill: GroupMoveAbort uses controlled deceleration with servo power held (GTS30V safety).
        err, _ = self.hub.command_raw(f"GroupMoveAbort({self.group})")
        if err not in (0, _ERR_NOT_ALLOWED):
            raise NewportXpsError(err, self.hub.error_string(err))
        self.exit_jog()
        if (t := self._motion_thread) is not None:
            t.join(timeout=self.hub.timeout_s)
            if t.is_alive():
                raise TimeoutError(f"XPS group {self.group!r} did not finish after abort")

    def move_vel(self, velocity: float) -> None:
        if velocity == 0:
            self.halt()
            return
        if self._scanner is not None and self._scanner.originals is not None:
            raise RuntimeError("Cannot jog while a continuous scan is prepared")
        if self.motion_active or self.group_status in (_MOVING_STATES - {_STATE_JOGGING}):
            self.halt()
        accel = self.sgamma_mm()[1]
        with self.hub.lock:
            entered = self.group_status != _STATE_JOGGING
            if entered:
                self.hub.command(f"GroupJogModeEnable({self.group})")
            cmd = f"GroupJogParametersSet({self.group},{velocity * self.scale:.13g},{accel:.13g})"
            err, _ = self.hub.command_raw(cmd)
            if err != 0:
                if entered:
                    with suppress(Exception):
                        self.exit_jog()
                msg = self.hub.error_string(err)
                raise ValueError(msg) if err == _ERR_JOG_OUT_OF_RANGE else NewportXpsError(err, msg)

    def await_movement(self, timeout_s: float | None = None) -> None:
        deadline = time.monotonic() + timeout_s if timeout_s is not None else None
        while self.is_moving:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"XPS group {self.group!r} did not stop within {timeout_s:g}s")
            time.sleep(_POLL_INTERVAL_S)
        self.raise_motion_error()

    @describe(label="Enable Motion", desc="Re-enable motor power after a DISABLED fault state (GroupMotionEnable).")
    def enable_motion(self) -> None:
        self.hub.command(f"GroupMotionEnable({self.group})")

    def _get_position(self) -> float:
        return self.device_position - self.offset_mm / self.scale

    @property
    @describe(label="Device Position", desc="Unoffset hardware position reported by the controller.")
    def device_position(self) -> float:
        return self._floats(f"GroupPositionCurrentGet({self.group},double *)")[0] / self.scale

    @property
    def is_moving(self) -> bool:
        return self.motion_active or (self.group_status in _MOVING_STATES)

    @property
    @describe(label="Is Homed", stream=True)
    def is_homed(self) -> bool:
        return self.group_status in (_READY_STATES | {44, 45, 46, 47, 48})

    @property
    @describe(label="Group Status", stream=True)
    def group_status(self) -> int:
        return int(self.hub.command(f"GroupStatusGet({self.group},int *)").split(",", 1)[0])

    @property
    @describe(label="Group Status String")
    def group_status_string(self) -> str:
        return self.hub.command(f"GroupStatusStringGet({self.group_status},char *)").strip()

    def set_zero_here(self) -> None:
        self.set_logical_position(0.0)

    def set_logical_position(self, position: float) -> None:
        self.offset_mm = (self.device_position - position) * self.scale

    def _set_limit(self, idx: int, value: float) -> None:
        with self.hub.lock:
            limits = self._limits_mm()
            limits[idx] = value * self.scale + self.offset_mm
            self.hub.command(f"PositionerUserTravelLimitsSet({self.positioner},{limits[0]:.13g},{limits[1]:.13g})")

    @property
    def upper_limit(self) -> float:
        return (self._limits_mm()[1] - self.offset_mm) / self.scale

    @upper_limit.setter
    def upper_limit(self, value: float) -> None:
        self._set_limit(1, value)

    @property
    def lower_limit(self) -> float:
        return (self._limits_mm()[0] - self.offset_mm) / self.scale

    @lower_limit.setter
    def lower_limit(self, value: float) -> None:
        self._set_limit(0, value)

    def _set_kinematic(self, idx: int, value: float) -> None:
        with self.hub.lock:
            if (sc := self._scanner) is not None and sc.originals is not None:
                sc.originals[idx] = value
                return
            cur = self.sgamma_mm()
            cur[idx] = value
            self.set_sgamma(cur)

    @property
    def speed(self) -> float:
        return self.sgamma_mm()[0] / self.scale

    @speed.setter
    def speed(self, value: float) -> None:
        self._set_kinematic(0, value * self.scale)

    @property
    def acceleration(self) -> float:
        return self.sgamma_mm()[1] / self.scale

    @acceleration.setter
    def acceleration(self, value: float) -> None:
        self._set_kinematic(1, value * self.scale)

    @property
    def backlash(self) -> float:
        val, _, st = self.hub.command(f"PositionerBacklashGet({self.positioner},double *,char *)").partition(",")
        return 0.0 if st.strip().lower() == "disable" else float(val) / self.scale

    @backlash.setter
    def backlash(self, value: float) -> None:
        self.hub.command(f"PositionerBacklashSet({self.positioner},{value * self.scale:.13g})")

    @property
    def home(self) -> float:
        return (self._home_hw_mm - self.offset_mm) / self.scale

    @home.setter
    def home(self, position: float) -> None:
        if not self.lower_limit <= position <= self.upper_limit:
            raise ValueError(f"home {position:g} outside limits [{self.lower_limit:g}, {self.upper_limit:g}]")
        self._home_hw_mm = position * self.scale + self.offset_mm

    def get_continuous_scanner(self) -> ContinuousScanner | None:
        return self._scanner

    def close(self) -> None:
        if self._motion_sock is None:
            return
        try:
            if self._scanner is not None:
                self._scanner.reset()
        finally:
            with suppress(Exception):
                self.halt()
            sock, self._motion_sock = self._motion_sock, None
            _xps_close(sock)
