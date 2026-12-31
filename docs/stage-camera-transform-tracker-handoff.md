# Handoff: how the transform tracker will use the stage-to-camera calibration

Written 2026-12-31. This records how Flourish's ingest (`flourish.lsm.io.voxel_ingest`, recording into the
transform tracker `flourish.lsm.tform` on Flourish branch `josh-tform-integration`) will read the calibration
files this pull request writes, and what it needs from them that they do not yet hold. Nothing here changes
the calibration in this pull request. It is the plan agreed on 2026-12-31 and the list of what to add next.
The keystone finding it builds on is in `stage-camera-field-scale-handoff.md`.

## Summary

The tracker places every pixel through a fixed chain of elements, each recorded once and shared by every
volume it applies to. For a calibrated camera the chain is:

| Step | What it gives | Recorded | Source |
| --- | --- | --- | --- |
| 1. Stage state at the pixel | Stage travel when each pixel was recorded | Per volume | Frame times, encoder trace, row timing |
| 2. Keystone | Sensor (row, column) corrected for field-dependent scale | Per calibration | This calibration |
| 3. Optics | Row and column to stage x, y, z in um | Per calibration | This calibration |
| 4. Stage position | The volume's start position | Per volume | Manifest |

Step 3 is one affine with six numbers, which replaces the separate pixel scale, sheet angle and camera axes
the tracker used before. It includes scale, rotation, the sheet's tilt and any skew between rows and columns.
Keystone cannot join it: it is not affine, and neither OME-NGFF nor Neuroglancer has a perspective
transform. It is stored as a sampled displacement field in the sensor plane. Every other step is affine, so
viewers still get one matrix for everything after the keystone.

Each element cites the calibration file by sha256 and is labelled with its `calibration_id`, so a newer
calibration replaces one shared element instead of one copy per volume.

## The frame axis comes from the encoder, not the matrix

The matrix's frame column is the stage step per frame measured by registration. The encoder measures the same
thing directly and better:

| Calibration | Frame step from the matrix | Encoder, mean of strips | Difference |
| --- | --- | --- | --- |
| `stage-camera-20261230-224611` | 0.50190 um | 0.50073 um | +0.23% |
| `stage-camera-20261230-232453` | 0.49886 um | 0.50072 um | -0.37% |
| `stage-camera-20261231-001452` | 0.50136 um | 0.50072 um | +0.13% |

0.13% is about 3 um over a 2.1 mm strip. Ingest uses the encoder for step 1 and keeps only the matrix's
sensor columns (row and column) for step 3. It records the matrix's frame step as a cross-check.

## The calibration and ingest must share one timing model

Ingest works out the stage state at the moment each pixel was recorded: the frame's time, plus the row's
readout delay on a rolling shutter, read against the encoder trace. The calibration solves from strip start
positions plus a constant step per frame, so any row readout delay is folded into the rows' x component
(0.0727 um per row). If ingest also applies row timing, that delay is counted twice. The calibration files
say `line_time_s: 0.0`, and ingest will use the calibration's stated timing when the run gives none.

## Independent check

Bead overlaps between z-neighbour volumes of run `20261228-173058`, measured on 2026-12-29 before any
calibration existed, put the row direction at +89.1 um x and -12.4 um y per 200 um of z. The matrix of
`stage-camera-20261231-001452` gives +88.0 and -14.0. The optics recorded in the hardware snapshot are the
same for both runs apart from the calibration block.

## What the calibration needs to add

1. **Solve with the frame step fixed to the encoder.** Fit the six sensor numbers with each strip's encoder
   line as the frame axis, and report the frame step the images imply only as a check.
2. **State the timing model it assumed.** Line time, readout order and exposure offset (`delta_s`) as used
   in the solve, and solve on each pixel's own recording time once the line time is known. Say whether
   `line_time_s: 0.0` is measured or a default.
3. **Keystone in a form ingest can copy.** In whole-sensor pixels, about a stated centre, solved jointly
   with the affine so the affine keeps the field average. Parameters plus either a sampled displacement grid
   (spacing and interpolation error stated) or enough to sample one.
4. **A link from each run to exactly what was accepted.** The hardware snapshot's
   `detection.camera_1.calibrated_pixel_size_um` names the `calibration_id` and pixel sizes only. Add the
   file's sha256 and the sensor matrix, so a run's own manifest says which calibration placed it.
5. **Copy `stage_camera/` with the runs.** The platform index on `colfax-1` holds the run folders but not the
   session's `stage_camera` folder, so ingest there cannot read the file the manifest names.
6. **Name the camera.** `camera.serial` and `camera.model` are `null`. A calibration should be matched to a
   physical camera, not only to `camera_1`.
7. **Uncertainty per number.** A standard error for each sensor number and keystone parameter, which the
   tracker records with the measured element.

Items 1, 2, 4 and 5 are needed before ingest can rely on a calibration without a person naming it. Until
then ingest takes the calibration file as an explicit option and flags each value it had to assume.
