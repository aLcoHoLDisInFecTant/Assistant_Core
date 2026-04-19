from __future__ import annotations

import requests

from ZerolanDesktopAssistantCore.config import AppConfig
from ZerolanDesktopAssistantCore.event.events import OCRPrediction


class OCRPipeline:
    def __init__(self, cfg: AppConfig):
        self._cfg = cfg

    def recognize(self, img_path: str) -> OCRPrediction:
        if not self._cfg.ocr.http_url:
            raise RuntimeError("OCR_HTTP_URL is required")
        with open(img_path, "rb") as f:
            resp = requests.post(self._cfg.ocr.http_url, files={"image": f})
        resp.raise_for_status()
        data = resp.json()
        return OCRPrediction(text=data.get("text", ""), avg_confidence=float(data.get("avg_confidence", 0.0)))

