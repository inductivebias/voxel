# Estimated acquisition frame: where each planned volume will land

**Status:** proposal for review. Nothing here is built, and the design questions at the end are open.

## Summary

Before the first volume of an acquisition is written, Voxel would publish an estimate of where every
planned volume's image array will sit in one acquisition-wide coordinate system. The estimate comes
from the plan Voxel already has and from one new piece of calibration: a per-camera map from array
index to stage position.

It is a prior, not a result. Downstream registration still measures the true placement, and the
measured placement supersedes the estimate. Voxel never resamples pixels with it.

## Why

A pipeline that assembles volumes while the acquisition is still running needs to know the layout
before the data exist. With an estimated frame it can:

- allocate the output canvas once, with a fixed origin and size, instead of moving it as volumes
  arrive;
- know every volume's planned neighbours, and so know when a region can no longer change;
- search a few pixels around the estimate when registering a pair, instead of a wide band;
- place each new volume against the estimate and its already-placed neighbours, with no global
  re-solve;
- show volumes in place in a viewer as soon as they land;
- report measured minus estimated per seam as a health check while the sample is still mounted.

Batch pipelines gain the cheaper registration and the health check.

## What Voxel publishes today

- **The plan, in acquisition order.** The acquisition-root `manifest.json` lists every
  `PlannedVolume` from the start: `x`, `y`, `z_start`, `z_step`, `z_end` and the `LineScan`
  (`axis`, `start`, `end`, `spacing`, `y_stack`, `z_stack`). `Instrument._compute_volumes` fixes the
  order; for an X scan with a Z stack, Z planes are the outer loop and Y rows the inner one.
- **Progress.** The manifest is rewritten atomically on every revision and carries each volume's
  status and each dataset's status and location.
- **Settings.** `state_snapshot` holds the profiles and their camera settings, and
  `hardware_snapshot` holds the topology, including each detection path's `acquisition_geometry`.
- **What happened.** Each line-scan volume's `scan.json` records the encoder position of every
  exposure.

## What is missing

1. **A map that can describe an oblique sheet in stage coordinates.** `AcquisitionGeometry` is a
   permutation of stage axes plus `shear_xz` and `shear_yz`, and its docstring says it does not infer
   an oblique angle. The shear attaches the tilt to the frame step. In stage coordinates the tilt
   belongs to the sensor-row step: one frame moves the sample along the scan axis only, while one
   sensor row moves along the sheet, which has a component along the scan axis. The two descriptions
   agree only after a rotation by the sheet angle. As a result, a step of the stage along the axis
   the sheet is tilted in moves the image along the sensor and along the scan axis together, and
   `writer_origin` cannot say that.
2. **The planned array shape per dataset.** Frame count, ROI and binning are all known before the
   pass, but a consumer has to re-derive the stored shape from three places.
3. **A statement of what the estimate is.** Nothing tells a consumer whether a position is nominal,
   calibrated or measured, or where the calibration came from.
4. **The recorded start of each pass, beside the plan.** It is in `scan.json` but not tied back to
   the planned position.

## Proposal

### The index-to-stage map

For each detection path, a 3 × 3 matrix `M` in µm per index step. Its columns are the stage
displacement of one step along each stored array axis, in the dataset's stored order
(frame, sensor row, sensor column):

```text
stage position of array index (k, r, c)  =  origin + M · (k, r, c)
```

For an X scan with spacing `s`, a sheet tilted by angle `β` from stage Z toward stage X, row and
column sampling `p_r` and `p_c`, and no camera roll, with stage axes ordered (x, y, z):

```text
        frame    row          column
M  =  [  s       p_r·sin β    0    ]   x
      [  0       0            p_c  ]   y
      [  0       p_r·cos β    0    ]   z
```

Which sensor axis lies along the sheet, the signs, a camera roll and a lateral walk per stage step
are all entries of the same matrix, so they need no separate fields. Today's permutation with shear
is the special case in which `M` is that permutation with the shear in the frame column. A depth
keystone is not affine and stays out of scope: downstream keeps measuring and applying it.

The frame column follows from the scan (`LineScan.axis` and `spacing`), so the calibration stores
only the row and column vectors and Voxel fills in the frame column per volume.

`origin` is the planned stage position of index (0, 0, 0): the scan start along the scan axis and the
volume's position on the other two, plus a fixed per-detection offset.

### The record

A block in the manifest, written when the acquisition is created and before anything moves:

| Field | Content |
| --- | --- |
| `status` | Always `estimated`. Consumers must not treat it as a registration result |
| `coordinate_system` | Name, axes (`x`, `y`, `z`, the physical stage axes) and unit (µm) |
| `array_axes` | The stored order the matrix columns refer to |
| `calibration[camera]` | The row and column vectors, and their `source`: `nominal` (from magnification and axis assignment) or `measured`, with the acquisition and software that measured them and when |
| `volumes[i].grid_index` | The volume's index along each stepped axis, so neighbours are known without comparing floats |
| `volumes[i].datasets[channel].shape` | Planned stored shape: frames, rows, columns after ROI and binning |
| `volumes[i].datasets[channel].origin` | Stage position of index (0, 0, 0), in µm |
| `volumes[i].datasets[channel].origin_source` | `planned`, then `recorded` once the pass has run |

### Refinement after each pass

When a volume completes, Voxel replaces the scan-axis component of each dataset's `origin` with the
recorded encoder position of that camera's first exposure and sets `origin_source` to `recorded`. The
other two components stay as planned. This is the only update; registration results do not flow back
into the acquisition's record.

### What it is not

- Not a transform applied to pixels. Volumes are written exactly as today.
- Not a replacement for registration or for the transform record a fusion step writes.
- Not a place for rig calibration values in this repository (next section).

## Calibration ownership

The matrix entries are facts about one rig. Following the fork rules, they live in the private rig
repository's instrument template, and this repository ships none: an instrument with no calibration
gets a `nominal` source, or no block at all (open question 3).

The values are measured downstream, not by Voxel. A stitching pipeline that registers a grid of
overlapping volumes recovers exactly the two lattice vectors this proposal needs: the image
displacement per stage step on each stepped axis. Together with the known frame step, those two
vectors determine `M` by one 3 × 3 inversion. The loop is:

1. acquire a grid with overlap, using whatever calibration is current;
2. the pipeline registers it and exports the measured row and column vectors with its residuals;
3. the values go into the rig template, with their source;
4. the next acquisition's estimate cites that source.

Step 2 is a new contract between two codebases and needs agreement before it is built.

## Software design in Voxel

| Component | Change | Owns |
| --- | --- | --- |
| `AcquisitionGeometry` (`vxl/hal/topology.py`) | Optional row and column vectors with a `source`. The existing permutation and shear remain valid and convert to the same form | The rig's index-to-stage calibration |
| New pure module beside `vxl/instrument/scanning.py` | `estimate_frame(volumes, topology, profiles)` returning the record; no hardware | The conventions: stored axis order, which position is index 0, how ROI and binning set the shape |
| `vxl_records` acquisition models | An optional `estimated_frame` block on the manifest, absent on older records | The persisted shape of the record |
| `Instrument` | Calls `estimate_frame` where it builds the manifest, and updates one volume's origins when that volume completes | When the record is written |
| `Instrument._open_stacks` | Takes each dataset's origin from the same function, so the per-volume OME-Zarr metadata and the estimate cannot disagree | Nothing new |

**Alternative considered: publish only the calibration.** Add the vectors to the topology, which the
manifest already snapshots, and let each consumer compute positions itself. It is a smaller change
and loses little information. It is not preferred because every consumer would then re-derive
Voxel's conventions (axis order, index-0 position, shape after binning), and the per-volume OME-Zarr
origin would still be computed separately.

**Alternative considered: a sidecar file.** A `frame.json` beside `manifest.json` avoids touching
the manifest schema. It is not preferred because a consumer would read two files that are rewritten
at different times, and the manifest already gives one atomic, revisioned snapshot.

## Verification

- **Property tests (CPU):** an identity-like calibration reproduces the planned stage positions; the
  permutation-with-shear form and its matrix form give the same origins; grid indices are consistent
  with positions for any plan `_compute_volumes` can produce; a manifest without the block still
  loads.
- **Replay on a stored acquisition:** compute the estimate from its manifest and a calibration fitted
  on a different acquisition, then compare predicted pair offsets with registered ones. This sets
  the accuracy claim and needs no rig time.
- **Scan-axis repeatability:** from stored `scan.json` files, the spread of first-exposure position
  about the plan across volumes. This decides how much the refinement step matters.
- **On the rig:** one overlapping grid, with the estimate checked against registration per pair as
  volumes complete.

## Build steps

Each step is one reviewable commit that builds and passes its tests on its own.

1. **Measure first, no Voxel change.** Fit the vectors on one stored grid and report residuals and
   scan-axis repeatability. *Done when* the numbers say whether a calibrated estimate lands within
   the registration search band.
2. **Calibration field.** Row and column vectors with a source on `AcquisitionGeometry`. *Done when*
   templates with and without them load, and the permutation-with-shear form converts.
3. **Pure estimator and record models.** *Done when* the property tests pass.
4. **Write the block at acquisition creation.** *Done when* a simulated acquisition's manifest
   carries it and older manifests still load.
5. **Refine after each pass.** *Done when* a simulated line scan updates only the scan-axis origin.
6. **One source for the OME-Zarr origin.** *Done when* dataset metadata and the block agree in a
   simulated acquisition.

## Open questions

1. **Manifest block or sidecar?** The manifest is preferred above, but it changes the schema of a
   persisted record.
2. **Does the matrix replace `shear_xz` and `shear_yz`, or sit beside them?** Keeping both means two
   ways to state one tilt.
3. **With no calibration, publish a `nominal` estimate or nothing?** A nominal estimate ignores the
   sheet tilt, so it is wrong by a known systematic amount; the `source` field says so, but a
   consumer may not check.
4. **Who exports the measured vectors, and in what form?** This is the cross-repository contract in
   [Calibration ownership](#calibration-ownership).
5. **Two cameras at different magnifications:** one calibration per detection path is assumed. Is a
   shared scan-axis origin between heads wanted in the record?
6. **Dataset metadata:** should the per-volume OME-Zarr transform carry the full matrix, or stay as
   today's origin and shear?
