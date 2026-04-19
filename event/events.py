from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .registry import EventKeyRegistry


class BaseEvent(BaseModel):
    type: str


class SystemShutdownEvent(BaseEvent):
    type: str = Field(default=EventKeyRegistry.System.SHUTDOWN)


class ScreenAnalyzeRequestEvent(BaseEvent):
    win_title: str | None = Field(default=None)
    k: float = Field(default=1.0)
    type: str = Field(default=EventKeyRegistry.System.SCREEN_ANALYZE_REQUEST)


class DeviceMicrophoneVADEvent(BaseEvent):
    speech_wav: bytes
    audio_type: Literal["wav"] = "wav"
    channels: int = 1
    sample_rate: int = 16000
    type: str = Field(default=EventKeyRegistry.Device.MICROPHONE_VAD)


class DeviceScreenCapturedEvent(BaseEvent):
    img_path: Path
    type: str = Field(default=EventKeyRegistry.Device.SCREEN_CAPTURED)


class ASRPrediction(BaseModel):
    transcript: str


class PipelineASREvent(BaseEvent):
    prediction: ASRPrediction
    type: str = Field(default=EventKeyRegistry.Pipeline.ASR)


class PipelineOutputLLMEvent(BaseEvent):
    text: str
    type: str = Field(default=EventKeyRegistry.Pipeline.LLM)


class PipelineOutputTTSEvent(BaseEvent):
    audio_bytes: bytes
    audio_type: Literal["wav", "mp3"] = "wav"
    transcript: str
    type: str = Field(default=EventKeyRegistry.Pipeline.TTS)


class OCRPrediction(BaseModel):
    text: str
    avg_confidence: float = 0.0


class PipelineOCREvent(BaseEvent):
    prediction: OCRPrediction
    type: str = Field(default=EventKeyRegistry.Pipeline.OCR)


class ImgCapPrediction(BaseModel):
    caption: str


class PipelineImgCapEvent(BaseEvent):
    prediction: ImgCapPrediction
    type: str = Field(default=EventKeyRegistry.Pipeline.IMG_CAP)

