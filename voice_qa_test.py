from __future__ import annotations

import threading
import time

from loguru import logger

from ZerolanDesktopAssistantCore.config import load_config_from_env
from ZerolanDesktopAssistantCore.devices.microphone import SmartMicrophone
from ZerolanDesktopAssistantCore.devices.speaker import Speaker
from ZerolanDesktopAssistantCore.event.event_emitter import emitter
from ZerolanDesktopAssistantCore.event.events import DeviceMicrophoneVADEvent
from ZerolanDesktopAssistantCore.event.registry import EventKeyRegistry
from ZerolanDesktopAssistantCore.pipeline.asr import ASRPipeline
from ZerolanDesktopAssistantCore.pipeline.llm import LLMPipeline
from ZerolanDesktopAssistantCore.pipeline.tts import TTSPipeline


def main() -> None:
    try:
        from dotenv import find_dotenv, load_dotenv

        load_dotenv(find_dotenv(), override=False)
    except Exception:
        pass

    cfg = load_config_from_env()
    asr = ASRPipeline(cfg)
    llm = LLMPipeline(cfg)
    tts = TTSPipeline(cfg)
    speaker = Speaker()
    mic = SmartMicrophone(vad_mode=cfg.vad_mode, frame_duration_ms=cfg.vad_frame_ms)

    emitter.start()
    speaker.start()

    state = {"n": 0}
    lock = threading.Lock()

    @emitter.on(EventKeyRegistry.Device.MICROPHONE_VAD)
    def on_vad(event: DeviceMicrophoneVADEvent) -> None:
        if not lock.acquire(blocking=False):
            return
        mic.pause()
        try:
            question = asr.transcribe_wav_bytes(event.speech_wav).strip()
            if not question:
                return
            state["n"] += 1
            n = state["n"]
            print(f"Q[{n:03d}] {question}")

            answer = llm.chat([{"role": "user", "content": question}]).strip()
            print(f"A[{n:03d}] {answer}")

            audio_bytes, audio_type = tts.synthesize(answer, emotion="Default")
            speaker.enqueue_audio_bytes(audio_bytes, audio_type=audio_type)
        finally:
            mic.resume()
            lock.release()

    t = threading.Thread(target=mic.start, daemon=True, name="MicVADThread")
    t.start()

    logger.info("Voice QA running. Speak a question and wait for answer. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            mic.stop()
        except Exception:
            pass
        try:
            speaker.stop()
        except Exception:
            pass
        emitter.stop()


if __name__ == "__main__":
    main()
