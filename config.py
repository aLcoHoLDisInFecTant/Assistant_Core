from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field


class OpenAIConfig(BaseModel):
    api_key: str | None = Field(default=None)
    base_url: str | None = Field(default=None)


class LLMConfig(BaseModel):
    model: str = Field(default="gpt-4o-mini")
    temperature: float = Field(default=0.3)


class ASRConfig(BaseModel):
    mode: Literal["http", "openai"] = Field(default="http")
    http_url: str | None = Field(default=None)
    openai_model: str = Field(default="gpt-4o-mini-transcribe")


class TTSConfig(BaseModel):
    mode: Literal["http", "openai"] = Field(default="http")
    http_url: str | None = Field(default=None)
    openai_model: str = Field(default="gpt-4o-mini-tts")
    audio_format: Literal["wav", "mp3"] = Field(default="wav")
    voice_default: str = Field(default="alloy")
    voice_happy: str = Field(default="alloy")
    voice_sad: str = Field(default="alloy")
    voice_angry: str = Field(default="alloy")


class OCRConfig(BaseModel):
    mode: Literal["http"] = Field(default="http")
    http_url: str | None = Field(default=None)


class ImgCapConfig(BaseModel):
    mode: Literal["http", "openai_vision"] = Field(default="http")
    http_url: str | None = Field(default=None)
    openai_model: str = Field(default="gpt-4o-mini")


class MilvusConfig(BaseModel):
    enable: bool = Field(default=True)
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=19530)
    collection: str = Field(default="assistant_memory")
    embedding_model: str = Field(default="text-embedding-3-small")
    dim: int = Field(default=1536)


class AppConfig(BaseModel):
    openai: OpenAIConfig = Field(default_factory=OpenAIConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    imgcap: ImgCapConfig = Field(default_factory=ImgCapConfig)
    milvus: MilvusConfig = Field(default_factory=MilvusConfig)

    microphone_enabled: bool = Field(default=True)
    vad_mode: int = Field(default=2)
    vad_frame_ms: int = Field(default=30)


def load_config_from_env() -> AppConfig:
    cfg = AppConfig()
    cfg.openai.api_key = os.getenv("OPENAI_API_KEY") or cfg.openai.api_key
    cfg.openai.base_url = os.getenv("OPENAI_BASE_URL") or cfg.openai.base_url

    cfg.llm.model = os.getenv("LLM_MODEL") or cfg.llm.model

    cfg.asr.mode = os.getenv("ASR_MODE", cfg.asr.mode)
    cfg.asr.http_url = os.getenv("ASR_HTTP_URL") or cfg.asr.http_url
    cfg.asr.openai_model = os.getenv("ASR_OPENAI_MODEL") or cfg.asr.openai_model

    cfg.tts.mode = os.getenv("TTS_MODE", cfg.tts.mode)
    cfg.tts.http_url = os.getenv("TTS_HTTP_URL") or cfg.tts.http_url
    cfg.tts.openai_model = os.getenv("TTS_OPENAI_MODEL") or cfg.tts.openai_model

    cfg.ocr.http_url = os.getenv("OCR_HTTP_URL") or cfg.ocr.http_url

    cfg.imgcap.mode = os.getenv("IMGCAP_MODE", cfg.imgcap.mode)
    cfg.imgcap.http_url = os.getenv("IMGCAP_HTTP_URL") or cfg.imgcap.http_url
    cfg.imgcap.openai_model = os.getenv("IMGCAP_OPENAI_MODEL") or cfg.imgcap.openai_model

    cfg.milvus.enable = os.getenv("MILVUS_ENABLE", "true").lower() in ("1", "true", "yes", "y")
    cfg.milvus.host = os.getenv("MILVUS_HOST") or cfg.milvus.host
    cfg.milvus.port = int(os.getenv("MILVUS_PORT") or cfg.milvus.port)
    cfg.milvus.collection = os.getenv("MILVUS_COLLECTION") or cfg.milvus.collection
    cfg.milvus.embedding_model = os.getenv("MILVUS_EMBEDDING_MODEL") or cfg.milvus.embedding_model

    cfg.microphone_enabled = os.getenv("MICROPHONE_ENABLED", "true").lower() in ("1", "true", "yes", "y")
    cfg.vad_mode = int(os.getenv("VAD_MODE") or cfg.vad_mode)
    cfg.vad_frame_ms = int(os.getenv("VAD_FRAME_MS") or cfg.vad_frame_ms)
    return cfg

