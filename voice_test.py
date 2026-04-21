from __future__ import annotations

import threading
import time

from loguru import logger

from ZerolanDesktopAssistantCore.config import load_config_from_env
from ZerolanDesktopAssistantCore.devices.microphone import SmartMicrophone
from ZerolanDesktopAssistantCore.event.event_emitter import emitter
from ZerolanDesktopAssistantCore.event.events import DeviceMicrophoneVADEvent
from ZerolanDesktopAssistantCore.event.registry import EventKeyRegistry
from ZerolanDesktopAssistantCore.pipeline.asr import ASRPipeline


def main() -> None:
    try:
        from dotenv import find_dotenv, load_dotenv

        load_dotenv(find_dotenv(), override=False)
    except Exception:
        pass

    cfg = load_config_from_env()
    asr = ASRPipeline(cfg)
    mic = SmartMicrophone(vad_mode=cfg.vad_mode, frame_duration_ms=cfg.vad_frame_ms)

    emitter.start()

    counter = {"n": 0}

    @emitter.on(EventKeyRegistry.Device.MICROPHONE_VAD)
    def on_vad(event: DeviceMicrophoneVADEvent) -> None:
        transcript = asr.transcribe_wav_bytes(event.speech_wav)
        transcript = (transcript or "").strip()
        if not transcript:
            return
        counter["n"] += 1
        print(f"[{counter['n']:03d}] {transcript}")

    t = threading.Thread(target=mic.start, daemon=True, name="MicVADThread")
    t.start()

    logger.info("Voice test running. Speak and wait for VAD end. Press Ctrl+C to stop.")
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
        emitter.stop()


if __name__ == "__main__":
    main()
