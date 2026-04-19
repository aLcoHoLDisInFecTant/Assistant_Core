from __future__ import annotations

from openai import OpenAI

from ZerolanDesktopAssistantCore.config import AppConfig


class LLMPipeline:
    def __init__(self, cfg: AppConfig):
        self._client = OpenAI(api_key=cfg.openai.api_key, base_url=cfg.openai.base_url)
        self._model = cfg.llm.model
        self._temperature = cfg.llm.temperature

    def chat(self, messages: list[dict]) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=self._temperature,
        )
        return resp.choices[0].message.content or ""

