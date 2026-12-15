import asyncio
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from rigup.config import DeviceConfig, RigConfig
from rigup.rig import Rig
from serial.tools.list_ports_common import ListPortInfo
from vxl_drivers.lasers import obis
from vxl_drivers.lasers.obis import OBIS_USB_ID, ObisError, ObisLaser, ObisLink, discover_obis_port


class FakeSerial:
    def __init__(self, replies: dict[bytes, bytes | list[bytes]]) -> None:
        self.replies = replies
        self.writes: list[bytes] = []
        self.pending: list[bytes] = []
        self.timeout: float | None = 1.0
        self.write_timeout: float | None = 1.0
        self.in_waiting = 0
        self.is_open = True
        self.baudrate = 115200
        self.port = "/dev/test"

    def write(self, payload: bytes) -> int:
        self.writes.append(payload)
        if payload == b"SYST:COMM:PROM OFF\r\n" or payload == b"SYST:COMM:HAND ON\r\n":
            return len(payload)
        cmd = payload[:-2].decode("ascii")
        if cmd in ("SOUR:AM:STAT ON", "SOUR:AM:STAT OFF"):
            state = b"ON\r\n" if cmd.endswith("ON") else b"OFF\r\n"
            self.replies[b"SOUR:AM:STAT?\r\n"] = [state, b"OK\r\n"]
            self.pending.extend([b"OK\r\n"])
            return len(payload)
        if cmd.startswith(("SOUR:AM:INT ", "SOUR:AM:EXT ")):
            mode = "CWP" if cmd.endswith("CWP") else "DIGITAL" if cmd.endswith("DIG") else "ANALOG"
            self.replies[b"SOUR:AM:SOUR?\r\n"] = [f"{mode}\r\n".encode(), b"OK\r\n"]
            self.pending.extend([b"OK\r\n"])
            return len(payload)
        if cmd.startswith("SOUR:POW:LEV:IMM:AMPL "):
            val = cmd.split()[-1]
            self.replies[b"SOUR:POW:LEV:IMM:AMPL?\r\n"] = [f"{val}\r\n".encode(), b"OK\r\n"]
            self.pending.extend([b"OK\r\n"])
            return len(payload)
        reply = self.replies.get(payload)
        if reply is None:
            raise AssertionError(f"unexpected OBIS command {payload!r}")
        self.pending.extend(reply if isinstance(reply, list) else [reply])
        return len(payload)

    def read(self, _size: int = 1) -> bytes:
        return b""

    def read_until(self, expected: bytes, size: int | None = None) -> bytes:
        del size
        assert expected == b"\r\n"
        return self.pending.pop(0)

    def close(self) -> None:
        self.is_open = False


class FakeTransport:
    def __init__(self, replies: dict[bytes, bytes | list[bytes]]) -> None:
        self.ser = FakeSerial(replies)
        self.close_calls = 0

    @contextmanager
    def transaction(self) -> Iterator[FakeSerial]:
        yield self.ser

    def drain_input(self, quiet_s: float | None = None) -> int:
        del quiet_s
        return 0

    def close(self) -> None:
        self.close_calls += 1
        self.ser.close()


def obis_594_replies() -> dict[bytes, bytes | list[bytes]]:
    return {
        b"SYST:COMM:HAND?\r\n": [b"ON\r\n", b"OK\r\n"],
        b"SYST:INF:WAV?\r\n": [b"594.0\r\n", b"OK\r\n"],
        b"SYST:INF:MOD?\r\n": [b"Coherent OBIS LS 594-100\r\n", b"OK\r\n"],
        b"SYST:INF:SNUM?\r\n": [b"123456\r\n", b"OK\r\n"],
        b"SOUR:AM:STAT?\r\n": [b"OFF\r\n", b"OK\r\n"],
        b"SOUR:POW:LIM:LOW?\r\n": [b"0.001000\r\n", b"OK\r\n"],
        b"SOUR:POW:LIM:HIGH?\r\n": [b"0.100000\r\n", b"OK\r\n"],
        b"SOUR:AM:SOUR?\r\n": [b"CWP\r\n", b"OK\r\n"],
        b"SOUR:POW:LEV:IMM:AMPL?\r\n": [b"0.010000\r\n", b"OK\r\n"],
        b"SOUR:POW:LEV?\r\n": [b"0.009800\r\n", b"OK\r\n"],
        b"SOUR:TEMP:BAS?\r\n": [b"25.3C\r\n", b"OK\r\n"],
        b"SYST:HOUR?\r\n": [b"120\r\n", b"OK\r\n"],
        b"SYST:CDRH?\r\n": [b"OFF\r\n", b"OK\r\n"],
        b"SYST:AUT?\r\n": [b"OFF\r\n", b"OK\r\n"],
        b"SYST:LOCK?\r\n": [b"ERR-100\r\n"],
        b"SYST:STAT?\r\n": [b"00000000\r\n", b"OK\r\n"],
        b"SYST:FAUL?\r\n": [b"00000000\r\n", b"OK\r\n"],
    }


def test_obis_laser_handles_standalone_err100_interlock_and_6_decimal_setpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = FakeTransport(obis_594_replies())
    monkeypatch.setattr("vxl_drivers.lasers.obis.link.SerialTransport", lambda *_a, **_kw: transport)

    laser = ObisLaser("laser_594", "/dev/test", wavelength=594)
    try:
        assert laser.wavelength == 594.0
        assert laser.power_range.low == pytest.approx(1.0)
        assert laser.power_range.high == pytest.approx(100.0)
        assert laser.interlock is None
        assert laser.temperature_c == pytest.approx(25.3)

        laser.set_power(12.345)
        assert b"SOUR:POW:LEV:IMM:AMPL 0.012345\r\n" in transport.ser.writes
        assert laser.power == pytest.approx(12.345)

        laser.set_control_mode("digital")
        assert laser.control_mode == "digital"
        laser.on()
        assert laser.is_on is True
        laser.off()
        assert laser.is_on is False
    finally:
        laser.dispose()
    assert transport.close_calls == 1


def test_obis_laser_builds_through_rigup(monkeypatch: pytest.MonkeyPatch) -> None:
    transport = FakeTransport(obis_594_replies())
    monkeypatch.setattr("vxl_drivers.lasers.obis.link.SerialTransport", lambda *_a, **_kw: transport)
    config = RigConfig(
        devices={
            "laser_594": DeviceConfig(
                target="vxl_drivers.lasers.obis.ObisLaser",
                init={"conn": "/dev/test", "wavelength": 594},
            )
        }
    )

    async def run() -> None:
        rig = Rig(config, name="obis-test")
        await rig.open()
        try:
            assert not rig.build_errors
            laser = rig.devices["laser_594"]
            assert await laser.props.get_value("wavelength") == 594.0
            assert await laser.props.get_value("interlock") is None
        finally:
            await rig.close()

    asyncio.run(run())
    assert transport.close_calls == 1


def test_discover_obis_port_matches_serial_number(monkeypatch: pytest.MonkeyPatch) -> None:
    port_a = ListPortInfo("/dev/ttyACM0")
    port_a.vid, port_a.pid = OBIS_USB_ID
    port_b = ListPortInfo("/dev/ttyACM1")
    port_b.vid, port_b.pid = OBIS_USB_ID
    other = ListPortInfo("/dev/ttyUSB0")
    other.vid, other.pid = 0x0403, 0x6001

    replies_a = obis_594_replies()
    replies_a[b"SYST:INF:SNUM?\r\n"] = [b"999999\r\n", b"OK\r\n"]
    replies_b = obis_594_replies()
    transports = {"/dev/ttyACM0": FakeTransport(replies_a), "/dev/ttyACM1": FakeTransport(replies_b)}

    monkeypatch.setattr(
        "vxl_drivers.lasers.obis.link.SerialTransport",
        lambda port, **_kw: transports[port],
    )
    assert discover_obis_port("123456", ports=[port_a, port_b, other]) == "/dev/ttyACM1"
    with pytest.raises(ObisError, match="no OBIS port found"):
        discover_obis_port("000000", ports=[port_a, port_b, other])
    assert isinstance(obis.ObisLink, type(ObisLink))
