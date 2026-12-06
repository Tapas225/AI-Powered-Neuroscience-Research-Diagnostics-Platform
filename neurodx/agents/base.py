"""Minimal agent contract shared by all pipeline agents."""
from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any


class Agent(ABC):
    name: str = "agent"

    def __init__(self):
        self.log = logging.getLogger(f"neurodx.{self.name}")

    @abstractmethod
    def run(self, *args, **kwargs) -> Any:  # pragma: no cover - interface
        ...

    def __call__(self, *args, **kwargs) -> Any:
        t0 = time.perf_counter()
        out = self.run(*args, **kwargs)
        self.log.info("%s finished in %.2fs", self.name, time.perf_counter() - t0)
        return out
