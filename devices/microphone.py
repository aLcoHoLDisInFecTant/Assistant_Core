from __future__ import annotations

import threading

import pyaudio
from loguru import logger

from ZerolanDesktopAssistantCore.event.event_emitter import emitter
from ZerolanDesktopAssistantCore.event.events import DeviceMicrophoneVADEvent
from ZerolanDesktopAssistantCore.utils.audio import wav_bytes_from_pcm16

try:
    import pkg_resources
except ModuleNotFoundError:
    import importlib.metadata
    import sys
    import types

    _m = types.ModuleType("pkg_resources")

    class _Dist:
        def __init__(self, version: str):
            self.version = version

    def get_distribution(name: str) -> _Dist:
        return _Dist(importlib.metadata.version(name))

    _m.get_distribution = get_distribution
    sys.modules["pkg_resources"] = _m

import webrtcvad


class SmartMicrophone:
    def __init__(self, vad_mode: int = 2, frame_duration_ms: int = 30):
        if frame_duration_ms not in (10, 20, 30):
            raise ValueError("frame_duration_ms must be 10/20/30")

        self._format = pyaudio.paInt16
        self._channels = 1
        self._sample_rate = 16000
        self._chunk = int(self._sample_rate * frame_duration_ms / 1000)

        self._audio = pyaudio.PyAudio()
        self._vad = webrtcvad.Vad(vad_mode)
        self._stream = self._audio.open(
            format=self._format,
            channels=self._channels,
            rate=self._sample_rate,
            input=True,
            frames_per_buffer=self._chunk,
        )

        self._frames: list[bytes] = []
        self._speaking = False
        self._pause = threading.Event()
        self._stop = False

    @property
    def is_recording(self) -> bool:
        return self._pause.is_set() and (not self._stop)

    def start(self) -> None:
        self._pause.set()
        self._stop = False
        try:
            while not self._stop:
                self._pause.wait()
                if self._stop:
                    break
                data = self._stream.read(self._chunk, exception_on_overflow=False)
                is_speech = self._vad.is_speech(data, self._sample_rate)
                if is_speech:
                    if not self._speaking:
                        self._speaking = True
                        logger.debug("VAD: begin")
                    self._frames.append(data)
                else:
                    if self._speaking:
                        self._speaking = False
                        logger.debug("VAD: end")
                        self._emit()
                        self._frames = []
        except Exception:
            logger.exception("Microphone loop failed")
        finally:
            try:
                self._stream.stop_stream()
                self._stream.close()
            finally:
                self._audio.terminate()

    def _emit(self) -> None:
        if not self._frames:
            return
        wav_bytes = wav_bytes_from_pcm16(
            frames=self._frames,
            channels=self._channels,
            sample_rate=self._sample_rate,
            sample_width=self._audio.get_sample_size(self._format),
        )
        emitter.emit(
            DeviceMicrophoneVADEvent(
                speech_wav=wav_bytes,
                channels=self._channels,
                sample_rate=self._sample_rate,
            )
        )

    def pause(self) -> None:
        self._pause.clear()

    def resume(self) -> None:
        self._pause.set()

    def stop(self) -> None:
        self._stop = True
        self._pause.set()
