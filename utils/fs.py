from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def temp_dir() -> Path:
    p = project_root() / ".temp"
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(data)
    return path


def next_temp_file(prefix: str, suffix: str) -> Path:
    import time

    if not suffix.startswith("."):
        suffix = "." + suffix
    return temp_dir() / f"{prefix}-{int(time.time() * 1000)}{suffix}"

