# Hardware test platform: NI DAQ triggers a Tucsen Libra 5514

The `hardware-test-platform` instrument template (`src/vxl/station/templates/builtins/hardware-test-platform.voxel.yaml`)
is a mock instrument with two real devices:

- the exaSPIM NI DAQ (`NiDaqmx` on `Dev3`, copied from `exaspim-beta1`), and
- a Tucsen Libra 5514 (`vxl_drivers.cameras.tucsen.TucsenCamera`).

The stage, filter wheel and laser are simulated. Create an instrument from the template as in the README
(`uv run vxl serve`, then pick `hardware-test-platform`) and run the `trigger_test` profile.

## How Voxel triggers the camera

This works the same way as on exaSPIM (`exaspim-beta1`, camera on `ao21`, a 0–5 V `pulse` waveform):

1. An NI counter makes one start trigger per cycle at `1 / (duration + rest_time)`. By default Voxel uses `ctr0`,
   which also drives its default output PFI at 50 % duty. Voxel's PCIe-6738 table gives this as PFI 7.
2. Each counter edge replays the AO buffer once. The `camera` port (`ao21`) plays a `pulse` waveform: 0 V, then 5 V
   for the `window`, then back to 0 V.
3. The camera runs in TUCam *standard* trigger mode. Each rising edge starts one exposure, and the exposure time is
   set in software (`exposure_time_ms`), not by the pulse width.

The `trigger_test` profile uses a sample rate of 10 kHz, a duration of 100 ms and a rest time of 0. Its camera
window is `[0.0, 0.1)` and its exposure is 10 ms. That gives:

| Quantity | Value |
|---|---|
| Trigger rate | 10 Hz (100 ms period) |
| Rising edge | Sample 0 of every cycle (the AO start trigger) |
| High time | 10 ms (100 samples) |
| Low time | 90 ms; the line ends each cycle at 0 V |
| Exposure | 10 ms from the edge, plus the camera's own trigger delay, which the driver leaves as it finds it |

`drivers/tests/test_tucsen.py::test_template_trigger_timing` checks these numbers against the generated waveform.

## Wiring

Status key:

- **VERIFIED (repo)**: read from this repository.
- **VERIFIED (SDK)**: read from Tucsen's `TUCam.py` and sample code (see Sources).
- **REPORTED**: seen only in web-search excerpts of vendor documents. The documents themselves could not be opened
  from the build environment, because `www.tucsen.com` and `www.ni.com` were blocked.
- **ASSUMPTION**: confirm on the bench.
- **NOT SOURCED**: still needs a value. No pin number in this doc is made up.

| Item | Value | Status / source |
|---|---|---|
| DAQ device | NI-DAQmx `Dev3`, the same device and name as `exaspim-beta1` | VERIFIED (repo). The name on the bench PC is an ASSUMPTION: check NI MAX. |
| DAQ model | PCIe-6738 (32 AO, 4-channel banks, 68-pin VHDCI) | ASSUMPTION. exaSPIM uses ports up to `ao27`, and Voxel models the PCIe-6738/6739 (`hub_ni/resources.py`). `NiDaqmx` logs the model it detects. |
| DAQ output terminal | `ao21` (AO 21) | VERIFIED (repo), copied from the `exaspim-beta1` camera port |
| DAQ connector pin for AO 21 | Not given here | NOT SOURCED. Read it from NI MAX (Device Pinouts) or the SCB-68A/terminal-block label. |
| DAQ reference ground | AO GND, the pin paired with AO 21 in the NI pinout | Pin NOT SOURCED. REPORTED: AO GND is the AO reference, and AO GND and D GND are joined on the device (NI pinout terminology / PCIe-6738 specs). |
| Signal level | 0 V low, 5 V high, driven by AO (not a digital line) | VERIFIED (repo): the template `voltage: {min: 0.0, max: 5.0}` |
| DAQ drive | ±10 V range, 0.2 Ω output impedance, ±10 mA current drive | REPORTED (NI PCIe-6738 specifications) |
| Polarity / edge | Active high, rising edge (`TriggerPolarity.RISING_EDGE` → `TUCTD_RISING`) | VERIFIED (SDK enum `TUCAM_TRIGGER_EDGE.TUCTD_RISING = 1`). The camera's response is an ASSUMPTION until scoped. |
| Camera trigger mode | Standard (`TUCCM_TRIGGER_STANDARD`), exposure from software (`TUCTE_EXPTM`), `nBufFrames = 1` | VERIFIED (SDK): `TUCam.py` and Tucsen sample `11_trigger_hardware.py`. That the Libra 5514 takes this classic API rather than GenICam-only control is an ASSUMPTION. |
| Pulse width | 10 ms (`trigger_test`) | VERIFIED (repo, test). The camera's minimum pulse width is NOT SOURCED; 10 ms should be far above it. |
| Camera trigger connector | Hirose 12-pin | REPORTED (Libra 5514 spec sheet) |
| Trigger In pin, trigger GND pin, mating cable | Not given here | NOT SOURCED. Get them from the Libra 5514/5514 Pro User Manual V1.0.2 ("Hardware Trigger input circuit"). |
| Camera input level | TTL, 3.3–5 V accepted | REPORTED for Tucsen sCMOS cameras in general, not the Libra specifically: ASSUMPTION that 5 V is safe. If the manual says 3.3 V max, set the camera waveform `voltage.max: 3.3`. |
| Camera input type and current | Optocoupler or direct TTL, input current | NOT SOURCED. It must be within the AO's ±10 mA. |
| Exposure range | 2 µs – 10 s (the driver's limits: 0.002–10 000 ms) | REPORTED (Libra 5514 spec sheet) |
| Sensor / pixel | 4608 × 3072, 5.5 µm | REPORTED (spec sheet). The driver reads the frame size from the SDK; `pixel_size_um` comes from the template. |
| Data link | 40G QSFP28 / CoF to a frame grabber, driven by the TUCam SDK | REPORTED. Installing the SDK and frame grabber is outside Voxel. |
| Scope reference (optional) | Counter output PFI 7 (`ctr0`), 50 % duty at the cycle rate | VERIFIED (repo) as Voxel's PCIe-6738 default route. That this PFI is the physical pin you probe is an ASSUMPTION; check NI MAX. Do not wire it to the camera. |

## Before the first trigger

1. **SDK.** Install the TUCam SDK and frame-grabber driver. Put the SDK's `TUCam.py` on `PYTHONPATH`. It loads
   `libTUCam.so.1` on Linux, or `./lib/x64/TUCam.dll` relative to the working directory on Windows. Run Tucsen's
   `11_trigger_hardware.py` sample once. If the Libra 5514 only accepts trigger settings through GenICam
   (`TUCAM_GenICam_*`), the driver's `Cap_SetTrigger` path will not work and needs a GenICam variant.
2. **Bit depth.** The driver expects 16-bit frames (MONO16). If the camera is in an 8-bit mode, `grab_frame` raises
   a size-mismatch error. Pick a 16-bit or 12-bit-in-16 mode in Tucsen's software first.
3. **DAQ.** In NI MAX, confirm the device name (`Dev3`, or edit the template) and model, and find the AO 21 and AO GND
   pins.
4. **Camera pinout.** From the Libra 5514 manual, get the Hirose 12-pin Trigger In and GND pins, the allowed input
   voltage, the input current, and the minimum pulse width. Update this table and replace each NOT SOURCED entry.
5. **Scope before connecting.** Start `trigger_test` with the camera unplugged from the trigger line. On a scope,
   AO 21 against AO GND should show a 0→5 V edge every 100 ms, high for 10 ms. PFI 7 should toggle at 10 Hz.
6. **Connect and acquire.** Wire AO 21 → Trigger In and AO GND → trigger GND. Preview and acquire, and check that
   the camera's `stream_info.frame_index` goes up by one per pulse. If no frames arrive, `grab_frame` raises after
   10 s.

## Sources

- Tucsen SDK: Tucsen's `TUCam.py` ctypes wrapper and sample `11_trigger_hardware.py`. Read from vendored copies at
  github.com/Cephla-Lab/squid (`software/control/TUCam.py`) and github.com/openUC2/ImSwitch
  (`imswitch/imcontrol/model/interfaces/tucam_win/`), because the SDK itself is not public.
- Libra 5514 spec sheet: https://www.tucsen.com/uploads/Libra-5514-Specifications-20260526.pdf (REPORTED)
- Libra 5514/5514 Pro User Manual V1.0.2: https://www.tucsen.com/uploads/Libra-55145514Pro_User-Manual-V1.0.2.pdf
  (has the trigger input circuit and pinout; not read)
- Tucsen, "Introduction to triggering Tucsen sCMOS cameras":
  https://www.tucsen.com/uploads/Introduction-to-triggering-Tucsen-sCMOS-Cameras.pdf (REPORTED, general)
- NI PCIe-6738 specifications: https://www.ni.com/docs/en-US/bundle/pcie-6738-specs/page/specs.html (REPORTED)
- NI pinout terminology:
  https://www.ni.com/en/support/documentation/supplemental/18/pinout-terminology-and-definitions-for-ni-daq-devices.html

## Linux bench setup

Steps and findings from setting up on Ubuntu (`colfax-4`, kernel `7.0.0-48-generic`):

1. **Python workspace & tests**
   ```bash
   uv sync --all-packages
   uv run pytest drivers/tests/test_tucsen.py -v
   ```
   `--all-packages` is required so `vxl-drivers` is installed into `.venv`. Hardware-free tests pass (`9/9`).

2. **Samadhi QSFP+ frame-grabber driver** (from `Libra 5514 Setup.zip` → `Driver/samadhi-x86_64-0.11.14.tar`)
   ```bash
   mkdir -p ~/tucsen-sdk/samadhi
   tar -xf samadhi-x86_64-0.11.14.tar -C ~/tucsen-sdk/samadhi
   sudo ~/tucsen-sdk/samadhi/install.sh
   sudo reboot
   ```
   Builds the `pcie-dma` DKMS kernel module and installs to `/opt/samadhi`. A reboot is required to load `pcie-dma`.

3. **Tucsen `TUCam` Linux SDK (`libTUCam.so.1` + `TUCam.py`) — or use `TucsenGenTLCamera` instead**
   - `Libra 5514 Setup.zip` includes the Windows `SamplePro.exe` + `TUCam.dll` (`SamplePro(General) v1.0.51.0`) but **not** Linux `libTUCam.so.1` or `TUCam.py`.
   - Older Linux SDK `ubuntu18.04_20240628` (`sdk/install.sh` + `bin/libphxapi-x86_64.so` copied to `/usr/lib/`) exports C++ mangled symbols (`_Z14TUCAM_Api_Init...`), and only probes `OpenCyUSB` and `OpenPhxCore` (Active Silicon)—it does **not** probe Samadhi/GenTL for the Libra 5514.
   - To use `vxl_drivers.cameras.tucsen.TucsenCamera`, a current Linux `libTUCam.so.1` built with Samadhi/GenTL support is required from Tucsen (`support@tucsencameras.com`), plus `TUCam.py` on `PYTHONPATH`.
   - **Recommended Linux alternative (`vxl_drivers.cameras.tucsen_gentl.TucsenGenTLCamera`):** bypasses `libTUCam.so.1` and `TUCam.py` completely by talking directly to `/usr/lib/samadhi_cxp.cti` over GenTL via `ctypes` (see [Tucsen GenTL driver](#tucsen-gentl-driver-colfax-4) below).

4. **NI-DAQmx (`ni-daqmx`)**
   Install the NI Linux Device Drivers `.deb` for your Ubuntu release from NI, then:
   ```bash
   sudo apt update
   sudo apt install -y dkms expat libopenal1 ~/Downloads/ni-ubuntu*-drivers-*.deb
   sudo apt update && sudo apt install -y ni-daqmx
   sudo dkms autoinstall
   sudo reboot
   uv run python -c "import nidaqmx.system; print([d.name for d in nidaqmx.system.System.local().devices])"
   ```

5. **Web UI build, station init & serve**
   ```bash
   uv sync --all-packages --extra web
   vp -C web install --frozen-lockfile
   vp -C web/station build
   uv run vxl station init --name colfax-4
   uv run vxl serve
   ```

## Tucsen GenTL driver (`colfax-4`)

Verified on `colfax-4` against `Tucsen L5514 Pro-100G` (serial `RBSI21626006`, firmware `1B01260529010000`) on `Samadhi CXP-QSFP28(A185260803057)`:

- **Driver:** `vxl_drivers.cameras.tucsen_gentl.TucsenGenTLCamera` (`drivers/src/vxl_drivers/cameras/tucsen_gentl.py`).
- **Tests:** `uv run pytest drivers/tests/test_tucsen_gentl.py -v` (hardware-free fake GenTL producer).
- **Exclusive device access:** Only one process can hold `/dev/pcie_dma0`. Close `samadhi_viewer_cxp` before starting Voxel, otherwise `TLUpdateInterfaceList` fails with `set as master failed!: Device or resource busy`. (Note: `/opt/samadhi/start_app.sh` must be launched via its `/usr/bin/samadhi_viewer_cxp` symlink, not directly.)
- **`libstdc++.so.6` preload:** `samadhi_cxp.cti` links `/opt/samadhi/usr/lib/libstdc++.so.6` (`gcc48`), which collides with `numpy` if `numpy` is imported first (causing a segfault in `TLUpdateInterfaceList` and in `harvesters`/`genicam._gentl`). The driver loads `ctypes.CDLL("libstdc++.so.6", mode=ctypes.RTLD_GLOBAL)` before `samadhi_cxp.cti`.
- **Pixel formats & operation modes:** From the camera's `Leo5514_CXP.xml` (GenICam URL `Local:TDI.zip;200000;6738`), `PixelFormat` (`0xA018`) is gated by `SensorOperationMode` (`0xA148`):
  - `MONO8` (`0x0101`) / `MONO10` (`0x0102`) → `SensorOperationMode = 3` (`Speed`)
  - `MONO12` (`0x0103`) → `SensorOperationMode = 1` (`Standard`)
  - `MONO16` (`0x0105`) → `SensorOperationMode = 0` (`Dynamic`)
- **Binning:** `BinningSelector` (`0xA184`) maps `1 → 0` (`4608×3072`), `2 → 1` (`2304×1536`), `4 → 3` (`1152×768`).
- **Stream lifecycle:** `DevOpenDataStream` caches the active format and dimensions, so `_start()` closes any leftover stream and opens a fresh `DataStream` after writing format, binning, and trigger registers, listening on `EVENT_NEW_BUFFER` (`1`).
- **Preview without NI-DAQmx:** Voxel's `start_preview()` defaults to `TriggerMode.ON`. When running with a simulated DAQ (`ao_main` simulated), set `free_run: true` in the camera's `init` config (e.g. `~/.voxel/instruments/libra-5514.voxel/config.yaml`) so preview runs free-running (`TriggerMode = 0`) instead of timing out (`EventGetData` `-1011`).
