# Tucsen Libra 5514 Pro-100G (Samadhi GenTL) — Linux Setup

Verified Ubuntu setup steps from `colfax-4` for running the Tucsen Libra 5514 Pro-100G with
`vxl_drivers.cameras.tucsen_gentl.TucsenGenTLCamera` (no `libTUCam.so.1` or `TUCam.py` required).

## 1. Hardware

- Seat the **Magewell 100G CoF frame grabber** (`1cd7:0085`) in a **PCIe Gen4 x8 (or x16)** slot.
  Check negotiated link speed/width after boot:
  ```bash
  for f in current_link_speed current_link_width max_link_speed max_link_width; do
    echo "$f: $(cat /sys/bus/pci/devices/0000:c1:00.0/$f 2>/dev/null)"
  done
  ```
  (Replace `0000:c1:00.0` with the address from `lspci | grep -i magewell`.)
- Seat the **NI DAQ card** (if using hardware triggering) in an available PCIe slot.
- Connect the QSFP28 CoF fiber cable and power on the camera.

## 2. Samadhi frame-grabber driver

From Tucsen's `Libra 5514 Setup.zip` → `Driver/samadhi-x86_64-0.11.14.tar`:

```bash
mkdir -p ~/tucsen-sdk/samadhi
tar -xf samadhi-x86_64-0.11.14.tar -C ~/tucsen-sdk/samadhi
sudo ~/tucsen-sdk/samadhi/install.sh
sudo reboot
```

This builds the `pcie-dma` DKMS kernel module and installs `/opt/samadhi` and
`/usr/lib/samadhi_cxp.cti`. Rebooting loads the module.

## 3. NI-DAQmx (for hardware triggering)

Download the NI Linux Device Drivers `.deb` for your Ubuntu release from NI, then:

```bash
sudo apt update
sudo apt install -y dkms expat libopenal1 ~/Downloads/ni-ubuntu*-drivers-*.deb
sudo apt update && sudo apt install -y ni-daqmx
sudo dkms autoinstall
sudo reboot
```

Verify detection:

```bash
uv run python -c "import nidaqmx.system; print([d.name for d in nidaqmx.system.System.local().devices])"
```

## 4. Voxel & web UI

Requires Python 3.13+, [`uv`](https://docs.astral.sh/uv/), and [Vite+](https://viteplus.dev/) (`vp`).

```bash
git clone https://github.com/AllenNeuralDynamics/voxel.git
cd voxel
uv sync --all-packages --extra web
vp -C web install --frozen-lockfile
vp -C web/station build

uv run vxl station init --name my-rig
uv run vxl serve
```

`--all-packages` is required so `vxl-drivers` is installed into `.venv`.

## 5. Instrument config

In your instrument's `config.yaml`:

```yaml
camera:
  target: vxl_drivers.cameras.tucsen_gentl.TucsenGenTLCamera
  autosave: [exposure_time_ms]
  init:
    index: 0
    pixel_size_um: "5.5,5.5"
    free_run: true  # set false when wired to a real NI DAQ trigger
```

Optional: set `buffer_count` (default `16`, ~226 MB in `MONO8` at `4608×3072`) or `cti_path`
(default `/usr/lib/samadhi_cxp.cti`).

## Notes & gotchas

- **Exclusive access:** Only one process can hold `/dev/pcie_dma0`. Close `samadhi_viewer_cxp`
  before starting Voxel, otherwise `TLUpdateInterfaceList` fails with `Device or resource busy`.
- **Clean shutdown:** Stop preview or shut down Voxel with `Ctrl+C` / `SIGTERM` rather than
  `kill -9` while streaming. An abrupt kill leaves the camera's CXP link unresponsive
  (`IFOpenDevice` `-1007` / `CXP0.0`) until the camera is power-cycled.
- **Logs:** Samadhi writes low-level GenTL diagnostics (including negotiated `CXP` speed and
  link status) to `/var/log/samadhi/gentl_cti.log`.
- **Throughput reference (`colfax-4`, `MONO8`, `Speed` mode, `4608×3072`):** 670.0 fps full-frame
  (9.5 GB/s) sustained with the high-speed preview drain loop.
- **`MONO10` vs `MONO8`:** `MONO8` is the fastest full-frame mode (670.00 Hz). `MONO10`
  uncompressed is capped at 485.67 Hz and uses 2× the bytes per frame (`uint16`).
- **Mid-stream changes:** Stop preview before changing `pixel_format`, `binning`, or `roi`;
  the driver rejects these while streaming so they cannot wedge the camera's control port.
