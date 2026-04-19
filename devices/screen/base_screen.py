from __future__ import annotations

import platform
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Tuple

from PIL.Image import Image


class BaseScreen(ABC):
    @abstractmethod
    def capture(self, win_title: str | None = None, k: float = 1.0) -> Tuple[Optional[Image], Optional[Path]]:
        raise NotImplementedError()


def create_screen() -> BaseScreen:
    if platform.system() == "Windows":
        from .win_screen import WindowsScreen

        return WindowsScreen()
    from .linux_screen import LinuxScreen

    return LinuxScreen()

