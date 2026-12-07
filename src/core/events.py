"""Typed event models shared across audio, ASR, and UI layers."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import time


class EngineState(str, Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    ERROR = "error"


@dataclass(frozen=True)
class CensorEvent:
    """Represents a detected profanity occurrence."""

    word: str
    start_frame: int
    end_frame: int
    is_partial: bool = False
    timestamp: float = 0.0

    def __post_init__(self) -> None:
        if self.timestamp == 0.0:
            object.__setattr__(self, "timestamp", time.monotonic())


@dataclass(frozen=True)
class StatusEvent:
    """Engine status update emitted to the UI."""

    state: EngineState
    message: str = ""
    mode: str = ""
