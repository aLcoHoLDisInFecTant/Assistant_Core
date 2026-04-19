from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import mss
from loguru import logger
from PIL import Image
from PIL.Image import Image as PilImage

from ZerolanDesktopAssistantCore.utils.fs import next_temp_file


class LinuxScreen:
    def capture(self, win_title: str | None = None, k: float = 1.0) -> Tuple[Optional[PilImage], Optional[Path]]:
        try:
            with mss.mss() as sct:
                mon = sct.monitors[1]
                region = self._shrink_region(mon, k)
                img = sct.grab(region)
                pil = Image.frombytes("RGB", img.size, img.rgb)
                path = next_temp_file("screenshot", "png")
                pil.save(path)
                return pil, path
        except Exception:
            logger.exception("Screen capture failed")
            return None, None

    @staticmethod
    def _shrink_region(region: dict, k: float) -> dict:
        if k is None or k >= 1.0:
            return region
        w = int(region["width"] * k)
        h = int(region["height"] * k)
        left = int(region["left"] + (region["width"] - w) / 2)
        top = int(region["top"] + (region["height"] - h) / 2)
        return {"left": left, "top": top, "width": w, "height": h}

