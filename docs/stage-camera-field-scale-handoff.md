# Handoff: the detection path's scale is not uniform across the field

Written 2026-12-31 from the first two stage-to-camera calibrations on `lm-1`. Nothing here changes the
calibration in this pull request. It records a finding that the next piece of work should start from.

## Summary

The stage-to-camera calibration solves one 3x3 matrix per camera, which assumes one scale and one set of
angles everywhere on the sensor. On `lm-1`'s `camera_1` that assumption does not hold:

- Column scale changes by about 1.6% between the first and last sensor row (keystone).
- Row scale changes by about 3 to 4% across the rows.
- Column scale changes by about 1.2% across the columns.
- Along the scan (frames against stage X) the scale is uniform to 0.1%.

The matrix is still the right average, and its fit to the stage is unaffected (0.3 um RMS in the second
run). But it places pixels as if scale were uniform, so a pixel at a corner of the 1600 x 4608 field is
misplaced by roughly 3 um, about 17 pixels, relative to the centre. The effect is optical: a stage error
moves the whole sample together and cannot make the image shift depend on where in the field it is measured.

The next model is the 3x3 plus a keystone term in the sensor plane, measured per camera.

## Data

Two runs of the calibration task on `lm-1`, session `full-setup-tucsen-kinetix-optics`, same target and
position, 100 um shifts, 1000 um strips, 0.5 um spacing, 50 um/s:

| Run | Calibration file | Note |
| --- | --- | --- |
| `20261230-174552` | `stage-camera-20261230-224611` | The stage came back 1.4 um off in Z for the repeat strip. |
| `20261230-182429` | `stage-camera-20261230-232453` | The stage came back within 0.15 um. The cleaner run. |

Copies of both runs and of the session's `stage_camera` folder are on `colfax-2` under
`/data/users/josh/stage-camera-lm1/` (111 GB, dark frames left out).

## Method

For a pair of strips, the calibration measures the image shift on up to 12 blocks and keeps their median.
This analysis instead laid a grid of 3 x 6 x 12 blocks (frames, rows, columns; each 48 x 192 x 192 stored
voxels) over the whole overlap of the pair and measured every block's own shift, by the same iterated phase
correlation, starting from the pair's shift in the calibration file. Only frames inside the scan window were
used, as in the calibration.

For each pair, blocks whose last iteration still moved by 0.05 voxel or more, or whose shift lay far from the
median, were dropped (about 5 to 15% of blocks). The rest were fitted by least squares to

    shift(block) = mean shift + gradient @ (block centre - strip centre) / strip size

One matrix for the whole field predicts a zero gradient. Each gradient entry is the change in shift from one
edge of the strip to the other along one camera axis.

The method was checked on a synthetic run whose column scale was made to change by 2% across the field. It
found the change at ten times its standard error and none on the undistorted axes, but read its size about
25% low. The figures below may be low by a similar amount.

## Results

Change in image shift from one edge of the field to the other, in pixels. Run 1 is `20261230-174552`, run 2
is `20261230-182429`.

| Stage move | Mean image shift | Shift component, and the axis it changes along | Run 1 | Run 2 | Reading |
| --- | --- | --- | --- | --- | --- |
| Y, 100 um | 578 px along columns | column shift, along rows | -9.1 +/- 0.6 | -9.4 +/- 0.6 | column scale differs 1.6% across the 1600 rows |
| Y, 100 um | same | column shift, along columns | +6.7 +/- 0.8 | +7.4 +/- 0.8 | column scale differs 1.2% across the 4608 columns |
| Z, 100 um | 606 px along rows | row shift, along rows | -17.7 +/- 5.0 | -23.9 +/- 1.5 | row scale differs 3 to 4% across the rows |
| Z, 100 um | -41 px in columns | column shift, along columns | -28.5 +/- 1.0 | -26.9 +/- 0.3 | column scale changes 0.6% per 100 um of Z |
| X, 100 um | 200 frames | every component, every axis | see below | 0.2 or less | uniform |

Points that support reading these as real:

- **The keystone is measured twice, independently, and agrees.** The Y move gives 1.6% across the rows. The
  Z move gives 0.6% per 606 rows of image travel, which is also 1.6% across 1600 rows.
- **Both runs agree** on every entry within their errors, 40 minutes apart.
- **Removing the linear trend removes most of the scatter.** On the Z pair of run 2 the column scatter
  between blocks drops from 8.2 to 1.3 pixels. The 2 to 8 pixel block scatter the calibration report shows
  for the Y and Z pairs is therefore mostly this variation, not registration noise.

Per-pair figures for run 2, for reference (shift of frame, row, column in stored voxels):

| Pair | Blocks used | Mean shift | Scatter about one shift | Scatter about a linear field |
| --- | --- | --- | --- | --- |
| origin to y | 185 of 216 | -4.6, -6.3, -578.9 | 0.63, 2.82, 4.08 | 0.61, 2.80, 2.52 |
| origin to z | 204 of 216 | 87.4, -605.6, -42.1 | 0.69, 5.40, 8.16 | 0.69, 3.56, 1.26 |
| origin to x | 215 of 216 | -200.6, -0.0, -0.0 | 0.22, 0.10, 0.13 | 0.21, 0.10, 0.13 |
| origin to origin_repeat | 216 of 216 | -0.0, -0.0, -0.0 | 0.19, 0.10, 0.11 | 0.18, 0.10, 0.10 |

## What this means for the 3x3 matrix

- **Its numbers are averages over where the target sat.** Pixel sizes of 0.1807 and 0.1742 um and the sheet
  angle of 66.4 degrees repeat between runs to 0.2% and 0.1 degree, so they are sound for that part of the
  field.
- **The 94.8 degree angle between rows and columns is partly this effect.** A Z move shifts the image
  sideways by an amount that depends on the column (-27 to -55 pixels across the field). The matrix records
  the average, -41, as a skew. How much of it is true skew cannot be said from one target position.
- **Placement error grows toward the field edges.** About 3 um at the corners, against a 0.3 um fit residual.

## Limits

- Only linear trends were fitted. Curvature, which is distortion proper, needs a target that fills the field.
- One camera, one target, one field position, two runs.
- The target filled only part of the field along some axes, and the fitted trend is extrapolated to the
  strip's edges.
- Run 1 shows a trend of 0.8 frame along rows between its first and last strips, in both the X pair and the
  repeat pair, that run 2 does not. Run 1 is the run where the stage did not return, so that trend is left
  out of the conclusions. It is unexplained.
- The stage Y axis reported exactly its commanded position in both runs, where Z reported encoder values.
  If Y echoes its target, the Y column of the matrix rests on commanded positions.

## Suggested next steps

1. Keep each block's position and shift in the calibration file, and spread the blocks over the field
   on purpose. Today they are the 12 most structured blocks and only their median is kept.
2. Add a per-camera keystone term in the sensor plane to the model, fitted from those block shifts, and
   report the residual with and without it.
3. Calibrate once with a target that fills the field (beads or a grid) to measure curvature and to separate
   true skew from keystone.
4. Check whether the Y axis reports a measured position.

The transform tracker's plan already places a keystone element in the camera frame, ahead of pixel scale and
sheet angle, so a measured keystone has a place to go.
