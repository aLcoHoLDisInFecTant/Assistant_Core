from __future__ import annotations

import threading
from pathlib import Path
from queue import Queue

import pygame
from loguru import logger

from ZerolanDesktopAssistantCore.utils.audio import save_audio_bytes


class Speaker:
    def __init__(self):
        pygame.mixer.init()
        self._stop = False
        self._evt = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="SpeakerThread")
        self._q: Queue[Path] = Queue()

    def start(self) -> None:
        self._stop = False
        if not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, daemon=True, name="SpeakerThread")
            self._thread.start()

    def stop(self) -> None:
        self._stop = True
        self._evt.set()

    def enqueue_audio_bytes(self, audio_bytes: bytes, audio_type: str = "wav") -> Path:
        path = save_audio_bytes(audio_bytes, audio_type=audio_type, prefix="tts")
        self.enqueue_path(path)
        return path

    def enqueue_path(self, path: Path) -> None:
        self._q.put(path)
        self._evt.set()

    def _run(self) -> None:
        while not self._stop:
            if self._q.empty():
                self._evt.clear()
            self._evt.wait(timeout=0.5)
            if self._stop:
                break
            try:
                path = self._q.get_nowait()
            except Exception:
                continue
            try:
                self.playsound(path)
            except Exception:
                logger.exception("Speaker play failed")

    @staticmethod
    def playsound(path: Path) -> None:
        pygame.mixer.music.load(str(path))
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.wait(10)

