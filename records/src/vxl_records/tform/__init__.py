"""Where Voxel keeps the plain-JSON facts that follow an image through later processing.

Every dataset Voxel writes holds them inside itself, under ``tform/voxel/``, so they travel with the pixels
wherever the dataset is copied:

- ``acquisition.json`` in an acquired dataset: the camera and every step from its sensor to the stored array.
- ``calibration.json`` in a calibrated dataset: compact stage-to-camera affine, keystone, and offset record.
- ``resample.json`` in a resampled dataset: the one geometric step from the acquired dataset.
- ``source_acquisition.json`` in a resampled dataset: a copy of the acquired dataset's ``acquisition.json``.
- ``tform_track.json`` in a 2D picture made from a dataset: what it was made from, how, and where its pixels sit.

Each file is written once and never changed afterwards. This package builds the records from plain values;
the code that knows the values writes the files.
"""

from pathlib import PurePosixPath

SCHEMA_VERSION = "0.1"

TFORM_DIR = PurePosixPath("tform/voxel")
ACQUISITION_RECORD = TFORM_DIR / "acquisition.json"
CALIBRATION_RECORD = TFORM_DIR / "calibration.json"
RESAMPLE_RECORD = TFORM_DIR / "resample.json"
SOURCE_ACQUISITION_RECORD = TFORM_DIR / "source_acquisition.json"
TFORM_TRACK_RECORD = TFORM_DIR / "tform_track.json"
