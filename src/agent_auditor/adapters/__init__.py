"""Adapters: convert framework-specific logs into canonical Traces."""

from . import generic, openai

__all__ = ["generic", "openai"]
