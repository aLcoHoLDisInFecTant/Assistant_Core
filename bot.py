from __future__ import annotations

import threading

from loguru import logger

from ZerolanDesktopAssistantCore.config import AppConfig
from ZerolanDesktopAssistantCore.devices.microphone import SmartMicrophone
from ZerolanDesktopAssistantCore.devices.screen.base_screen import create_screen
from ZerolanDesktopAssistantCore.devices.speaker import Speaker
from ZerolanDesktopAssistantCore.event.event_emitter import emitter
from ZerolanDesktopAssistantCore.event.registry import EventKeyRegistry
from ZerolanDesktopAssistantCore.event.events import (
    DeviceMicrophoneVADEvent,
    DeviceScreenCapturedEvent,
    PipelineASREvent,
    PipelineImgCapEvent,
    PipelineOCREvent,
    PipelineOutputLLMEvent,
    PipelineOutputTTSEvent,
    ScreenAnalyzeRequestEvent,
    SystemShutdownEvent,
)
from ZerolanDesktopAssistantCore.memory.short_term import SlidingWindowMemory
from ZerolanDesktopAssistantCore.pipeline.asr import ASRPipeline
from ZerolanDesktopAssistantCore.pipeline.imgcap import ImgCapPipeline
from ZerolanDesktopAssistantCore.pipeline.llm import LLMPipeline
from ZerolanDesktopAssistantCore.pipeline.memory_store import MilvusMemoryStore
from ZerolanDesktopAssistantCore.pipeline.ocr import OCRPipeline
from ZerolanDesktopAssistantCore.pipeline.tts import TTSPipeline


class DesktopAssistantBot:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg

        self.llm = LLMPipeline(cfg)
        self.asr = ASRPipeline(cfg)
        self.tts = TTSPipeline(cfg)
        self.ocr = OCRPipeline(cfg)
        self.imgcap = ImgCapPipeline(cfg)
        self.mem_store = MilvusMemoryStore(cfg)
        self.short_mem = SlidingWindowMemory(max_messages=20)

        self.speaker = Speaker()
        self.mic = SmartMicrophone(vad_mode=cfg.vad_mode, frame_duration_ms=cfg.vad_frame_ms)
        self.screen = create_screen()

        self._threads: list[threading.Thread] = []
        self._running = False
        self._register_listeners()

    def start(self) -> None:
        self.mem_store.start()
        emitter.start()
        self.speaker.start()
        if self.cfg.microphone_enabled:
            t = threading.Thread(target=self.mic.start, daemon=True, name="MicVADThread")
            t.start()
            self._threads.append(t)
        self._running = True
        logger.info("DesktopAssistantBot started")

    def stop(self) -> None:
        self._running = False
        try:
            self.mic.stop()
        except Exception:
            pass
        try:
            self.speaker.stop()
        except Exception:
            pass
        emitter.stop()
        logger.info("DesktopAssistantBot stopped")

    def _register_listeners(self) -> None:
        @emitter.on(EventKeyRegistry.Device.MICROPHONE_VAD)
        def on_vad(event: DeviceMicrophoneVADEvent) -> None:
            transcript = self.asr.transcribe_wav_bytes(event.speech_wav)
            if not transcript:
                return
            emitter.emit(PipelineASREvent(prediction={"transcript": transcript}))

        @emitter.on(EventKeyRegistry.Pipeline.ASR)
        def on_asr(event: PipelineASREvent) -> None:
            self.handle_user_text(event.prediction.transcript)

        @emitter.on(EventKeyRegistry.System.SCREEN_ANALYZE_REQUEST)
        def on_screen_request(event: ScreenAnalyzeRequestEvent) -> None:
            _, path = self.screen.capture(win_title=event.win_title, k=event.k)
            if path is None:
                self.handle_user_text("屏幕截图失败。")
                return
            emitter.emit(DeviceScreenCapturedEvent(img_path=path))

        @emitter.on(EventKeyRegistry.Device.SCREEN_CAPTURED)
        def on_screen_captured(event: DeviceScreenCapturedEvent) -> None:
            ocr_pred = self.ocr.recognize(str(event.img_path))
            if ocr_pred.avg_confidence >= 0.6 and ocr_pred.text.strip():
                emitter.emit(PipelineOCREvent(prediction=ocr_pred))
                return
            cap_pred = self.imgcap.caption(str(event.img_path))
            emitter.emit(PipelineImgCapEvent(prediction=cap_pred))

        @emitter.on(EventKeyRegistry.Pipeline.OCR)
        def on_ocr(event: PipelineOCREvent) -> None:
            self.handle_user_text(f"我从屏幕里识别到的文字：\n{event.prediction.text}")

        @emitter.on(EventKeyRegistry.Pipeline.IMG_CAP)
        def on_imgcap(event: PipelineImgCapEvent) -> None:
            self.handle_user_text(f"我看到的画面描述：\n{event.prediction.caption}")

        @emitter.on(EventKeyRegistry.Pipeline.LLM)
        def on_llm(event: PipelineOutputLLMEvent) -> None:
            audio_bytes, audio_type = self.tts.synthesize(event.text, emotion="Default")
            emitter.emit(PipelineOutputTTSEvent(audio_bytes=audio_bytes, audio_type=audio_type, transcript=event.text))

        @emitter.on(EventKeyRegistry.Pipeline.TTS)
        def on_tts(event: PipelineOutputTTSEvent) -> None:
            self.speaker.enqueue_audio_bytes(event.audio_bytes, audio_type=event.audio_type)

        @emitter.on(EventKeyRegistry.System.SHUTDOWN)
        def on_shutdown(_: SystemShutdownEvent) -> None:
            self.stop()

    def handle_user_text(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return

        if text.startswith("/screen"):
            title = text[len("/screen") :].strip() or None
            emitter.emit(ScreenAnalyzeRequestEvent(win_title=title, k=1.0))
            return

        if text.startswith("/remember"):
            payload = text[len("/remember") :].strip()
            if payload:
                self.mem_store.add_text(payload, subject="manual")
                emitter.emit(PipelineOutputLLMEvent(text="已记录到长期记忆。"))
            return

        if text.startswith("/clear"):
            self.short_mem.clear()
            emitter.emit(PipelineOutputLLMEvent(text="已清空短期对话记忆。"))
            return

        memory_hits = self.mem_store.search(text, top_k=3)
        memory_block = ""
        if memory_hits:
            lines = [f"- {h.text}" for h in memory_hits if h.text]
            if lines:
                memory_block = "长期记忆检索到：\n" + "\n".join(lines)

        self.short_mem.add("user", text)
        messages = self.short_mem.messages()
        if memory_block:
            messages = [{"role": "system", "content": memory_block}] + messages

        reply = self.llm.chat(messages)
        self.short_mem.add("assistant", reply)

        try:
            self.mem_store.add_text(f"Q: {text}\nA: {reply}", subject="chat")
        except Exception:
            logger.exception("Failed to save memory")

        emitter.emit(PipelineOutputLLMEvent(text=reply))
