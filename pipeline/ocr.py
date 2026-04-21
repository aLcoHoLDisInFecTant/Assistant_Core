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
        if "text" in data:
            return OCRPrediction(text=data.get("text", ""), avg_confidence=float(data.get("avg_confidence", 0.0)))

        region_results = data.get("region_results") or []
        if isinstance(region_results, list) and region_results:
            texts: list[str] = []
            confs: list[float] = []
            for r in region_results:
                if not isinstance(r, dict):
                    continue
                t = r.get("content")
                if isinstance(t, str) and t.strip():
                    texts.append(t.strip())
                c = r.get("confidence")
                if isinstance(c, (int, float)):
                    confs.append(float(c))
            avg = (sum(confs) / len(confs)) if confs else 0.0
            return OCRPrediction(text="\n".join(texts), avg_confidence=avg)

        return OCRPrediction(text="", avg_confidence=0.0)
