"""Coherent OBIS laser and hub drivers."""

import os
from collections.abc import Iterable

from serial.tools import list_ports
from serial.tools.list_ports_common import ListPortInfo

from .hub import ObisHub
from .laser import ObisChannel, ObisLaser
from .link import ObisError, ObisLink

OBIS_USB_ID = (0x0D4D, 0x003B)


def discover_obis_port(
    serial_number: str,
    timeout_s: float = 1.0,
    ports: Iterable[ListPortInfo] | None = None,
) -> str:
    """Find an OBIS module by querying internal serials on OBIS USB interfaces."""
    by_physical_path: dict[str, list[ListPortInfo]] = {}
    for port in list_ports.comports() if ports is None else ports:
        if (port.vid, port.pid) == OBIS_USB_ID:
            by_physical_path.setdefault(os.path.realpath(port.device), []).append(port)
    candidates = [
        min(aliases, key=lambda port: ("/dev/serial/by-id/" not in port.device, port.device))
        for aliases in by_physical_path.values()
    ]
    matches: list[str] = []
    failures: list[str] = []
    for port in candidates:
        link = None
        try:
            link = ObisLink(port.device, timeout_s=timeout_s)
            model = link.query("SYST:INF:MOD?")
            if "OBIS" in model and link.query("SYST:INF:SNUM?") == serial_number:
                matches.append(port.device)
        except Exception as error:
            failures.append(f"{port.device}: {error}")
        finally:
            if link is not None:
                link.close()
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ObisError(f"OBIS serial {serial_number!r} matched multiple ports: {', '.join(matches)}")
    detail = f"; probe failures: {'; '.join(failures)}" if failures else ""
    raise ObisError(f"no OBIS port found for serial {serial_number!r}{detail}")


__all__ = [
    "OBIS_USB_ID",
    "ObisChannel",
    "ObisError",
    "ObisHub",
    "ObisLaser",
    "ObisLink",
    "discover_obis_port",
]
