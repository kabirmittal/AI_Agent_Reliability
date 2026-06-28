"""Detectors package.

Public surface for building and extending the detection suite.
"""

from .base import Detector, DetectorContext, FailureCategory, Finding
from .cost_latency import CostLatencyDetector
from .error_handling import ErrorHandlingDetector
from .hallucination import HallucinationDetector
from .instruction_drift import InstructionDriftDetector
from .looping import LoopingDetector
from .no_progress import NoProgressDetector
from .output_quality import OutputQualityDetector
from .registry import (
    REGISTRY,
    all_detector_classes,
    default_detectors,
    get_detector,
    register,
)
from .tool_misuse import ToolMisuseDetector

__all__ = [
    "Detector",
    "DetectorContext",
    "FailureCategory",
    "Finding",
    "CostLatencyDetector",
    "ErrorHandlingDetector",
    "HallucinationDetector",
    "InstructionDriftDetector",
    "LoopingDetector",
    "NoProgressDetector",
    "OutputQualityDetector",
    "ToolMisuseDetector",
    "REGISTRY",
    "register",
    "get_detector",
    "default_detectors",
    "all_detector_classes",
]
