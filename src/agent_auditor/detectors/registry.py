"""Detector registry.

A tiny plugin system. Built-in detectors register themselves here; users can
add their own with the :func:`register` decorator or by passing instances
directly to the engine. Keeping registration explicit (rather than import-time
magic scanning) makes the available set predictable and testable.
"""

from __future__ import annotations

from typing import Callable, Iterable, Type

from .base import Detector
from .cost_latency import CostLatencyDetector
from .error_handling import ErrorHandlingDetector
from .hallucination import HallucinationDetector
from .instruction_drift import InstructionDriftDetector
from .looping import LoopingDetector
from .no_progress import NoProgressDetector
from .output_quality import OutputQualityDetector
from .tool_misuse import ToolMisuseDetector

__all__ = [
    "register",
    "get_detector",
    "all_detector_classes",
    "default_detectors",
    "REGISTRY",
]

REGISTRY: dict[str, Type[Detector]] = {}


def register(cls: Type[Detector]) -> Type[Detector]:
    """Class decorator / function to add a detector to the registry."""
    if not getattr(cls, "name", None) or cls.name == "base":
        raise ValueError(f"Detector {cls!r} must define a unique 'name'.")
    if cls.name in REGISTRY and REGISTRY[cls.name] is not cls:
        raise ValueError(f"Detector name '{cls.name}' already registered.")
    REGISTRY[cls.name] = cls
    return cls


# Register built-ins.
for _cls in (
    LoopingDetector,
    ToolMisuseDetector,
    ErrorHandlingDetector,
    InstructionDriftDetector,
    HallucinationDetector,
    NoProgressDetector,
    CostLatencyDetector,
    OutputQualityDetector,
):
    register(_cls)


def get_detector(name: str, **options) -> Detector:
    """Instantiate a registered detector by name."""
    if name not in REGISTRY:
        raise KeyError(
            f"Unknown detector '{name}'. Available: {sorted(REGISTRY)}"
        )
    return REGISTRY[name](**options)


def all_detector_classes() -> list[Type[Detector]]:
    return list(REGISTRY.values())


def default_detectors(
    *,
    include: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
    options: dict[str, dict] | None = None,
) -> list[Detector]:
    """Build the standard detector suite.

    ``include`` / ``exclude`` filter by name; ``options`` maps detector name to
    its kwargs so callers can retune thresholds without subclassing.
    """
    options = options or {}
    names = set(include) if include else set(REGISTRY)
    if exclude:
        names -= set(exclude)
    out: list[Detector] = []
    for name in REGISTRY:
        if name in names:
            out.append(REGISTRY[name](**options.get(name, {})))
    return out
