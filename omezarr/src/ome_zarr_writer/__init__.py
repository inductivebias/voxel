"""Stream frames into multiscale OME-Zarr datasets on local storage or S3."""

from vxlib.vector import UIVec2D, UIVec3D, UVec3D, Vec3D

from .dataset import (
    BinningMode,
    Compression,
    DownscaleType,
    Dtype,
    OmeZarrDataset,
    PreFilterType,
    ScaleLevel,
)
from .deskew import (
    deskew_dataset,
    deskew_slice,
    deskew_volume,
    deskewed_width,
    shear_factor_from_angle,
    shear_xz_from_angle,
)
from .preprocess import (
    PreprocessConfig,
    filter_and_bin_2d,
    filter_and_bin_volume,
)
from .sizing import vram_fits_batch
from .storage import DirectS3, Local, S3Store, StagedS3, StagingConfig, Storage
from .writer import BatchMetrics, FrameLease, OMEZarrWriter, WriterConfig, WriterSettings

__all__ = [
    "BatchMetrics",
    "BinningMode",
    "Compression",
    "DirectS3",
    "DownscaleType",
    "Dtype",
    "FrameLease",
    "Local",
    "OMEZarrWriter",
    "OmeZarrDataset",
    "PreFilterType",
    "PreprocessConfig",
    "S3Store",
    "ScaleLevel",
    "StagedS3",
    "StagingConfig",
    "Storage",
    "UIVec2D",
    "UIVec3D",
    "UVec3D",
    "Vec3D",
    "WriterConfig",
    "WriterSettings",
    "deskew_dataset",
    "deskew_slice",
    "deskew_volume",
    "deskewed_width",
    "filter_and_bin_2d",
    "filter_and_bin_volume",
    "shear_factor_from_angle",
    "shear_xz_from_angle",
    "vram_fits_batch",
]
