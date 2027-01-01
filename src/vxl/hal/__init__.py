"""Microscope hardware topology and runtime."""

from .core import HAL, Stage
from .errors import HALError, HALStartupError, Violation, ViolationLoc, assignment_violations
from .topology import (
    CalibratedKeystone,
    CalibratedPixelSize,
    ContinuousScan,
    DetectionAssembly,
    DetectionOptics,
    DiscreteAxisPositions,
    HardwareTopology,
    IlluminationAssembly,
    LensSpec,
    OpticalAssembly,
    OpticalRouteDefinition,
    OpticalRouting,
    RouteByDimension,
    StageAxes,
)

__all__ = [
    "HAL",
    "CalibratedKeystone",
    "CalibratedPixelSize",
    "ContinuousScan",
    "DetectionAssembly",
    "DetectionOptics",
    "DiscreteAxisPositions",
    "HALError",
    "HALStartupError",
    "HardwareTopology",
    "IlluminationAssembly",
    "LensSpec",
    "OpticalAssembly",
    "OpticalRouteDefinition",
    "OpticalRouting",
    "RouteByDimension",
    "Stage",
    "StageAxes",
    "Violation",
    "ViolationLoc",
    "assignment_violations",
]
