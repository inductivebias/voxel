# MOBI Newport XPS-D PCO-to-DAQ wiring plan

Commissioning plan for connecting a Newport **XPS-D** motion controller (XML210 / XML350 scanning stages,
GTS30V vertical stage) to the **NI PCIe-6738 + SCB-68A** terminal block for TTL-synchronized continuous scanning.

References:
- [MOBI_WIRING.md](MOBI_WIRING.md) — existing NI PCIe-6738 / SCB-68A terminal assignments and camera/FIRE wiring
- [NI PCIe-6738 pinout, Figure 3-1](https://docs-be.ni.com/bundle/ni-6738-6739-features/raw/resource/enus/375140b.pdf#page=22)
- Newport XPS-D Controller Start-Up Manual (Appendix D: PCO Connector)
- [newport_xps.py](drivers/src/vxl_drivers/axes/newport_xps.py) — `NewportXpsContinuousScanner` driver

---

## 1. TTL architecture decision (second-pass audit)

The XPS-D PCO port supports two distinct hardware output modes **on the exact same 3 physical wires**
(Pins 2, 3, and 6 for Axis 1/5; Pins 4, 5, and 6 for Axis 2/6):

| Criterion | Mode A: **PCO `AquadB` → NI edge divider + X4 recorder** *(Commission first)* | Mode B: **PCO `Pulse` mode (`PositionerPositionCompareSet`) → NI `InputTrigger`** *(Backup / future)* |
| --- | --- | --- |
| **Trigger mechanism** | XPS-D exports 5 V TTL quadrature A/B (optionally prescaled). NI `ctr` divides `PFI1` rising edges into finite camera/laser AO cycles. | XPS-D FPGA compares signed 0.122 nm encoder position against `[min, max, step]` and emits 1 TTL pulse per step (<35 ns latency) + `PCO Enable` window flag. |
| **Reversal / dither immunity** | **Unsigned divider caveat:** NI `co_pulse_chan_ticks` counts `PFI1` rising edges *without direction*. Any micro-reversal crossing a Quad A edge adds extra edges and shrinks frame spacing (the exact failure mode seen on Zaber in [MOBI_WIRING.md](MOBI_WIRING.md#L128-L134)). **Mitigation:** Prescale `AquadB` so `edge_spacing ≈ 0.10–0.125 µm` (>10× XML210/XML350's ~5–10 nm noise floor). | **Best raw trigger determinism:** Controller tracks signed quadrature inside the FPGA and hardware-gates to `[min, max]`, so runway acceleration and sub-step dither cannot shift frame spacing. |
| **Independent X4 position validation (`scan.json`)** | **Full X4 bidirectional recording** on `NiPositionRecorder` (`PFI1` + `PFI5`) aligned to every camera `FIRE` edge. Independently proves spacing, reversals, and velocity ripple. | **Lost on that PCO port:** Pins 2 & 3 are shared between `Quad A/B` and `PCO Pulse/Enable`, so `NiPositionRecorder` cannot record X4 stage position simultaneously. |
| **Voxel software readiness** | **Ready today** (`NewportXpsContinuousScanner` + `NiSignalGenerator` + `NiPositionRecorder` + `scripts/analyze_scan.py`). | **Requires new code:** `InputTrigger` on `NiSignalGenerator` does not yet support finite `repeat=N` bounding (`NotImplementedError`), and `NiPositionRecorder` requires X4 A/B inputs. |
| **Physical wiring** | 3 wires: PCO `Quad A` → `SCB 38`, `Quad B` → `SCB 7`, `GND` → `SCB 42`. | Same 3 wires (`PCO Pulse` → `SCB 38`, `PCO Enable` → `SCB 7` or `SCB 8`, `GND` → `SCB 42`). |

### Why we commission Mode A (`AquadB`) first — and how we decide if Mode B is needed

1. **Same 3 wires:** Wiring PCO Pins 2, 3, and 6 (or 4, 5, 6) supports **both** modes with zero hardware rework.
2. **Proof over assumptions:** Mode A lets us run `scripts/test_xps_pco.py` and Voxel's full `scan.json` recorder to measure whether the direct-drive XML stage has **zero reversals** at scan speed (`16–40 µm/s`).
3. **Clear decision rule from the bench test:**
   - If `test_xps_pco.py --mode aquadb` shows **0 reversals** and `N_rise == abs(N_x4) / 4` (zero extra unsigned rising edges) at a prescaled `edge_spacing` where `z_step / edge_spacing >= 4` (e.g. `0.10 µm` or `0.125 µm` for `0.5 µm` slices): **stay on Mode A** — you get both clean TTL pacing and full X4 position verification in `scan.json`.
   - If runway acceleration alone causes extra edges before the scan window: switch `NewportXpsContinuousScanner` to hardware-windowed `AquadB` (`PositionerPositionCompareAquadBWindowedSet`) or add a GPIO3 window gate on `SCB 8 / PFI6`.
   - Only if mid-scan servo dither still causes unsigned rising-edge drift at the coarsest allowed `edge_spacing` (`z_step / 4 = 0.125 µm`) should we invest in Mode B (PCO Pulse mode + finite `InputTrigger` support in Voxel).

---

## 2. XPS-D slot assignment

On the XPS-D chassis, Position Compare Output (PCO) is available on **slots 1, 2, 5, and 6 only** (one 6-pin LEMO
connector serves Axes 1 & 2; a second serves Axes 5 & 6).

| XPS-D slot | Stage | PCO connector |
| --- | --- | --- |
| **Slot 1** | Scanning axis (XML210 / XML350 — X) | PCO 1/2 (Pins 2 & 3) |
| **Slot 2** | Second horizontal stage (XML210 / XML350 — Y) | PCO 1/2 (Pins 4 & 5) |
| **Slot 3** | Vertical stage (GTS30V — Z) | None (not needed for X-scan) |

---

## 3. LEMO 6-pin PCO pinout & wire-color verification

**Mating connector:** 6-pin `LEMO FGG.0B.306.CLAD52` (or `CLAD42`), e.g. Newport **XPS-TG5** (5 m LEMO-to-flying-leads).
**Electrical interface:** `SN74ABT541` push-pull **5 V TTL** outputs (≥ 3 V HIGH). Directly compatible with NI PCIe-6738
PFI inputs — **no breadboard, pull-up resistor, or 74HCT14N inverter is needed**.

> [!CAUTION]
> **Do not guess wire colors.** Newport does not publish a single universal wire-color table across all XPS-TG5 batches
> and third-party LEMO assemblies (some use DIN 47100 white/brown/green/yellow/grey/pink; others use US
> red/black/white/green/blue/orange). **Pin 1 carries +5 V fused at 63 mA** — misidentifying Pin 1 or shorting it to
> GND will blow the controller's internal PCO fuse. Always ring out the unplugged cable with a multimeter in continuity
> mode first and record the observed colors below.

### How to identify Pins 1–6 on the LEMO `FGG.0B.306` plug

Hold the **unplugged** LEMO plug facing you (looking straight at the 6 male pins) with the **red alignment dot / keyway at 12 o'clock (top)**:
- Pin **1** is the first pin clockwise from the 12 o'clock keyway (~1 o'clock), and pins **1 → 2 → 3 → 4 → 5** run clockwise around the outer ring, with Pin **6** in the center — **verify the tiny embossed pin numbers (`1`–`6`) molded into the PEEK insulator next to each contact** using a magnifier/phone camera before probing.

### Continuity check & wire-color table (fill in before connecting to DAQ)

With the cable **unplugged from both the XPS-D and the DAQ**, probe each male LEMO pin to each flying lead in continuity mode and fill in the **Observed color** column:

| LEMO Pin | XPS-D PCO function (`AquadB` mode) | XPS-D PCO function (`Pulse` mode) | Observed color *(ring out & fill in)* | Destination on NI SCB-68A |
| :---: | --- | --- | --- | --- |
| **1** | **+5 V** (fused, 63 mA max) | +5 V | `___________` | **DO NOT CONNECT** — insulate/cap end |
| **2** | **Axis 1 Quad A** | Axis 1 PCO Pulse | `___________` | **SCB 38** (`PFI1 / P1.1`) |
| **3** | **Axis 1 Quad B** | Axis 1 PCO Enable | `___________` | **SCB 7** (`PFI5 / P1.5`) |
| **4** | Axis 2 Quad A *(spare)* | Axis 2 PCO Pulse | `___________` | Insulate/cap *(or SCB 38 if scanning Axis 2)* |
| **5** | Axis 2 Quad B *(spare)* | Axis 2 PCO Enable | `___________` | Insulate/cap *(or SCB 7 if scanning Axis 2)* |
| **6** | **GND** | GND | `___________` | **SCB 42** (`D GND PFI6/7`) |
| *Shell* | Cable shield / chassis | Shield | `___________` | Leave disconnected at DAQ end (or single-point chassis GND only) |

### Powered stationary sanity check (before connecting signal wires to SCB-68A)

1. Cap/tape off **Pin 1 (+5 V)** and unused **Pins 4 & 5** (or 2 & 3 if using Axis 2).
2. Plug the LEMO connector into the XPS-D **PCO 1/2** port (with XPS-D powered on and PCO disabled).
3. Measure DC voltage with a multimeter referenced to **Pin 6 (GND)**:
   - **Pin 1 (+5 V)** → should read **+4.9 to +5.1 V**. This double-confirms your Pin 1 and Pin 6 identification.
   - **Pins 2 & 3** → should read valid TTL idle levels (**~0 V** or **~5 V**, never floating at mid-rail and never > 5.2 V).
4. Power down or keep the flying leads clear, then land **only the 3 wires** onto the SCB-68A screw terminals.

---

## 4. NI PCIe-6738 / SCB-68A terminal map

Terminal numbers below are **physical numbered screw terminals** on the SCB-68A (see [MOBI_WIRING.md](MOBI_WIRING.md#L49-L65); ignore generic SCB-68A paper inserts).

```mermaid
flowchart LR
    P2["XPS-D PCO Pin 2 (Axis 1 Quad A)"] --> SCB38["SCB 38: PFI1 (Encoder A / Divider input)"]
    P3["XPS-D PCO Pin 3 (Axis 1 Quad B)"] --> SCB7["SCB 7: PFI5 (Encoder B)"]
    P6["XPS-D PCO Pin 6 (GND)"] --- SCB42["SCB 42: D GND"]
    P1["XPS-D PCO Pin 1 (+5 V, 63 mA)"] -. "Insulate / DO NOT CONNECT" .-> NC["N/C"]
```

| Physical SCB terminal | PCIe-6738 function | Connection for Newport XPS-D | Status vs [MOBI_WIRING.md](MOBI_WIRING.md) |
| :---: | --- | --- | --- |
| **38** | `PFI1 / P1.1` | XPS-D PCO **Pin 2** (Axis 1 Quad A) | Replaces Zaber Encoder A |
| **7** | `PFI5 / P1.5` | XPS-D PCO **Pin 3** (Axis 1 Quad B) | Replaces Zaber Encoder B |
| **42** | `D GND PFI6/7` | XPS-D PCO **Pin 6** (GND) | Shared DAQ digital ground |
| **8** | `PFI6 / P1.6` | *Disconnected for initial unwindowed testing* | Was Zaber DO2 inverter output (`C15`) |
| **53** | `AO12` | Camera 1 Trigger In (branched to SCB 2) | Unchanged |
| **10** | `AO0` | Camera 2 Trigger In (branched to SCB 3) | Unchanged |
| **2** | `P0.0` | Camera 1 trigger TTL loopback | Unchanged |
| **3** | `P0.1` | Camera 2 trigger TTL loopback | Unchanged |
| **40** | `PFI4 / P1.4` | Camera 1 FIRE | Unchanged |
| **4** | `PFI0 / P1.0` | Camera 2 FIRE | Unchanged |

---

## 5. Commissioning & bench test procedure

Close any running Voxel session holding the XPS-D or NI DAQ first, then run [`scripts/test_xps_pco.py`](scripts/test_xps_pco.py):

### Step 1 — Stationary firmware & idle-level probe (no motion)

```bash
uv run python scripts/test_xps_pco.py \
  --host <XPS_IP> \
  --group Group1 \
  --daq Dev1 \
  --probe-only
```

Verify:
- XPS-D connects and prints firmware version, group status (homed/ready), position, and SGamma parameters.
- Check whether the XPS-D firmware accepts `PositionerPositionCompareAquadBPrescalerSet` and `PositionerPositionCompareAquadBAlwaysEnable` (if a command returns an error code, note the exact code/message before moving on).
- NI DAQ reads clean static digital levels on `PFI1` and `PFI5`.

### Step 2 — Short AquadB motion test & `scan_edge_spacing` calibration

```bash
uv run python scripts/test_xps_pco.py \
  --host <XPS_IP> \
  --group Group1 \
  --daq Dev1 \
  --mode aquadb \
  --move-mm 1.0 \
  --speed-mm-s 0.04 \
  --target-step-um 0.5 \
  --allow-motion
```

*(Optionally pass `--prescaler <value>` to test prescaling and target `edge_spacing ≈ 0.10–0.125 µm`.)*

Verify in the output:
1. **Sign:** `net_x4_counts` is **positive** for a `+1.0 mm` move. If negative, swap **Pin 2** and **Pin 3** at `SCB 38` / `SCB 7` (or keep them and note polarity).
2. **Spacing:** Record the measured `edge_spacing_um` (distance per Quad A rising edge) and verify `z_step / edge_spacing_um` is an integer **≥ 4** (required by [scanning.py](src/vxl/instrument/scanning.py#L25)).
3. **Zero reversal / zero extra edges:** Confirm `worst_reversal_x4 == 0` and `extra_rising_edges == 0` (`pfi1_rising_edges == abs(net_x4_counts) / 4`).

### Step 3 — Optional PCO Pulse-mode comparison (exact same 3 wires)

```bash
uv run python scripts/test_xps_pco.py \
  --host <XPS_IP> \
  --group Group1 \
  --daq Dev1 \
  --mode pulse \
  --move-mm 1.0 \
  --speed-mm-s 0.04 \
  --target-step-um 0.5 \
  --pulse-width-us 1.0 \
  --allow-motion
```

This tests the XPS-D's FPGA-generated hardware pulses on `PFI1` and `PCO Enable` window on `PFI5` over the same cable,
giving a direct baseline comparison if Mode A ever shows reversals.

---

## 6. Voxel YAML configuration (after Step 2 passes)

Once `scan_edge_spacing` is measured in Step 2, configure the scanning axis and NI DAQ in your instrument YAML:

```yaml
# Newport XPS-D scanning axis (replace <MEASURED_EDGE_SPACING_UM> from Step 2)
x_axis:
  target: vxl_drivers.axes.newport_xps.NewportXpsAxis
  init:
    hub: xps_hub
    group: Group1
    units: um
    scan_edge_spacing: <MEASURED_EDGE_SPACING_UM>   # e.g. 0.1 or 0.125 (must divide z_step by >= 4)
    scan_acceleration: 20000.0                       # um/s^2 (20 mm/s^2)
    scan_max_speed: 20000.0                          # um/s (verify against PCO max frequency)
    # scan_pco_prescaler: <PRESCALER>                # if used in Step 2

# NI counter trigger (inside NiSignalGenerator's trigger mapping)
trigger:
  type: counter
  edge_source: pfi1
  edge_filter_us: 0.0     # must match NiPositionRecorder filter_us; keep < edge_spacing / (4 * fastest_speed)
  # window_source: omitted (null) — NewportXpsContinuousScanner sets window_available=False
```

Then run a dark continuous X-scan in Voxel (lasers off, cameras + AO trigger loopbacks enabled) and validate `scan.json`
with:

```bash
uv run python scripts/analyze_scan.py /path/to/scan.json
```
