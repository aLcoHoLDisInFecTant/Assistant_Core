from __future__ import annotations

import io

import requests
from openai import OpenAI

from ZerolanDesktopAssistantCore.config import AppConfig


class ASRPipeline:
    def __init__(self, cfg: AppConfig):
        self._cfg = cfg
        self._client = OpenAI(api_key=cfg.openai.api_key, base_url=cfg.openai.base_url)

    def transcribe_wav_bytes(self, wav_bytes: bytes) -> str:
        if self._cfg.asr.mode == "openai":
            f = io.BytesIO(wav_bytes)
            f.name = "speech.wav"
            resp = self._client.audio.transcriptions.create(
                model=self._cfg.asr.openai_model,
                file=f,
            )
            return (resp.text or "").strip()

        if not self._cfg.asr.http_url:
            raise RuntimeError("ASR_HTTP_URL is required when ASR_MODE=http")

        resp = requests.post(self._cfg.asr.http_url, files={"audio": wav_bytes})
        resp.raise_for_status()
        data = resp.json()
        return (data.get("transcript") or "").strip()

