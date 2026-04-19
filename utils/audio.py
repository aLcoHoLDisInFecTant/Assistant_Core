from __future__ import annotations

import io
import wave
from pathlib import Path

from .fs import next_temp_file, write_bytes


def wav_bytes_from_pcm16(frames: list[bytes], channels: int, sample_rate: int, sample_width: int = 2) -> bytes:
    buf = io.BytesIO()
    wf = wave.open(buf, "wb")
    wf.setnchannels(channels)
    wf.setsampwidth(sample_width)
    wf.setframerate(sample_rate)
    wf.writeframes(b"".join(frames))
    wf.close()
    return buf.getvalue()


def save_audio_bytes(data: bytes, audio_type: str = "wav", prefix: str = "audio") -> Path:
    p = next_temp_file(prefix=prefix, suffix=audio_type)
    return write_bytes(p, data)

