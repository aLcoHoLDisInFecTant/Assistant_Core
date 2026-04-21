from __future__ import annotations

import inspect

import requests
from openai import OpenAI

from ZerolanDesktopAssistantCore.config import AppConfig


class TTSPipeline:
    def __init__(self, cfg: AppConfig):
        self._cfg = cfg
        self._client = OpenAI(api_key=cfg.openai.api_key, base_url=cfg.openai.base_url)

    def synthesize(self, text: str, emotion: str = "Default") -> tuple[bytes, str]:
        emotion = (emotion or "Default").lower()
        if emotion in ("happy", "开心"):
            voice = self._cfg.tts.voice_happy
        elif emotion in ("sad", "难过", "伤心"):
            voice = self._cfg.tts.voice_sad
        elif emotion in ("angry", "生气"):
            voice = self._cfg.tts.voice_angry
        else:
            voice = self._cfg.tts.voice_default

        if self._cfg.tts.mode == "openai":
            create = self._client.audio.speech.create
            kwargs = {
                "model": self._cfg.tts.openai_model,
                "voice": voice,
                "input": text,
            }
            params = inspect.signature(create).parameters
            if "format" in params:
                kwargs["format"] = self._cfg.tts.audio_format
            elif "response_format" in params:
                kwargs["response_format"] = self._cfg.tts.audio_format
            elif "audio_format" in params:
                kwargs["audio_format"] = self._cfg.tts.audio_format

            audio = create(**kwargs)
            return audio.read(), self._cfg.tts.audio_format

        if not self._cfg.tts.http_url:
            raise RuntimeError("TTS_HTTP_URL is required when TTS_MODE=http")

        resp = requests.post(self._cfg.tts.http_url, json={"text": text, "emotion": emotion, "format": "wav"})
        resp.raise_for_status()
        return resp.content, "wav"
