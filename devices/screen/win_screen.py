from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import mss
import pygetwindow as gw
from loguru import logger
from PIL import Image
from PIL.Image import Image as PilImage

from ZerolanDesktopAssistantCore.utils.fs import next_temp_file


class WindowsScreen:
    def capture(self, win_title: str | None = None, k: float = 1.0) -> Tuple[Optional[PilImage], Optional[Path]]:
        try:
            if win_title:
                return self._capture_window(win_title, k=k)
            return self._capture_primary_monitor(k=k)
        except Exception:
            logger.exception("Screen capture failed")
            return None, None

    def _capture_primary_monitor(self, k: float) -> Tuple[PilImage, Path]:
        with mss.mss() as sct:
            mon = sct.monitors[1]
            region = self._shrink_region(mon, k)
            img = sct.grab(region)
            pil = Image.frombytes("RGB", img.size, img.rgb)
            path = next_temp_file("screenshot", "png")
            pil.save(path)
            return pil, path

    def _capture_window(self, win_title: str, k: float) -> Tuple[PilImage, Path]:
        wins = gw.getWindowsWithTitle(win_title)
        if not wins:
            raise RuntimeError(f"Window not found: {win_title}")
        w = wins[0]
        try:
            w.activate()
        except Exception:
            pass
        region = {
            "left": max(0, int(w.left)),
            "top": max(0, int(w.top)),
            "width": max(1, int(w.width)),
            "height": max(1, int(w.height)),
        }
        region = self._shrink_region(region, k)
        with mss.mss() as sct:
            img = sct.grab(region)
            pil = Image.frombytes("RGB", img.size, img.rgb)
            path = next_temp_file("screenshot", "png")
            pil.save(path)
            return pil, path

    @staticmethod
    def _shrink_region(region: dict, k: float) -> dict:
        if k is None or k >= 1.0:
            return region
        w = int(region["width"] * k)
        h = int(region["height"] * k)
        left = int(region["left"] + (region["width"] - w) / 2)
        top = int(region["top"] + (region["height"] - h) / 2)
        return {"left": left, "top": top, "width": w, "height": h}

