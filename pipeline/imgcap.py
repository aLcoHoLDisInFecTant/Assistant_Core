from __future__ import annotations

import base64

import requests
from openai import OpenAI

from ZerolanDesktopAssistantCore.config import AppConfig
from ZerolanDesktopAssistantCore.event.events import ImgCapPrediction


class ImgCapPipeline:
    def __init__(self, cfg: AppConfig):
        self._cfg = cfg
        self._client = OpenAI(api_key=cfg.openai.api_key, base_url=cfg.openai.base_url)

    def caption(self, img_path: str, prompt: str = "Describe the image") -> ImgCapPrediction:
        if self._cfg.imgcap.mode == "openai_vision":
            with open(img_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            resp = self._client.chat.completions.create(
                model=self._cfg.imgcap.openai_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        ],
                    }
                ],
                temperature=0.2,
            )
            text = resp.choices[0].message.content or ""
            return ImgCapPrediction(caption=text.strip())

        if not self._cfg.imgcap.http_url:
            raise RuntimeError("IMGCAP_HTTP_URL is required when IMGCAP_MODE=http")
        with open(img_path, "rb") as f:
            resp = requests.post(self._cfg.imgcap.http_url, files={"image": f}, data={"prompt": prompt})
        resp.raise_for_status()
        data = resp.json()
        return ImgCapPrediction(caption=(data.get("caption") or "").strip())

