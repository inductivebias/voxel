import os

import pytest
from vxl_drivers.lasers.obis import ObisLaser, ObisLink, discover_obis_port

SERIAL_VAR = "VOXEL_OBIS_SERIAL"
WAVELENGTH_VAR = "VOXEL_OBIS_WAVELENGTH_NM"

pytestmark = pytest.mark.hardware


@pytest.mark.skipif(
    not os.getenv(SERIAL_VAR) or not os.getenv(WAVELENGTH_VAR),
    reason=f"set {SERIAL_VAR} and {WAVELENGTH_VAR} to read one OBIS module",
)
def test_obis_hardware_reads_identity_status_and_capabilities_without_control() -> None:
    serial = os.environ[SERIAL_VAR]
    expected_wavelength = int(os.environ[WAVELENGTH_VAR])
    port = discover_obis_port(serial, timeout_s=1.0)
    link = ObisLink(port, timeout_s=1.0)
    try:
        model = link.query("SYST:INF:MOD?")
        assert "OBIS" in model
        assert link.query("SYST:INF:SNUM?") == serial
        wavelength = round(link.number("SYST:INF:WAV?"))
        assert wavelength == expected_wavelength
        laser = ObisLaser("obis_hw_test", port, wavelength=expected_wavelength)
        try:
            assert laser.power_range.high > 0
            print(
                f"OBIS model={laser.model!r} serial={laser.serial_number} "
                f"wavelength_nm={laser.wavelength} max_power_mw={laser.power_range.high} "
                f"is_on={laser.is_on} setpoint_mw={laser.power} "
                f"measured_power_mw={laser.measured_power_mw} temperature_c={laser.temperature_c}"
            )
        finally:
            laser.dispose()
    finally:
        link.close()
