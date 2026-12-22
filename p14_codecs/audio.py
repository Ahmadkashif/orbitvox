"""Audio in and out: load, resample, match loudness, write, play.

Why it exists: a scorer hears level and rate mistakes as codec damage. Every
clip goes through the same steps, so the codec is the only thing that differs.
"""
from __future__ import annotations

import shutil
import subprocess
import wave
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from p14_codecs import SPEECH_RATE_HZ

PEAK_LIMIT = 0.99


def resample(samples: np.ndarray, from_hz: int, to_hz: int) -> np.ndarray:
    if from_hz == to_hz:
        return samples.astype(np.float32)
    common = gcd(from_hz, to_hz)
    return resample_poly(samples, to_hz // common, from_hz // common).astype(np.float32)


def load(path: str | Path, rate_hz: int = SPEECH_RATE_HZ) -> np.ndarray:
    samples, native_hz = sf.read(str(path), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    return resample(samples, native_hz, rate_hz)


def fit_length(samples: np.ndarray, length: int) -> np.ndarray:
    return np.pad(samples, (0, max(0, length - len(samples))))[:length]


def write_wav(path: Path, samples: np.ndarray, rate_hz: int = SPEECH_RATE_HZ) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(samples, -PEAK_LIMIT, PEAK_LIMIT) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate_hz)
        out.writeframes(pcm.tobytes())
    return path


def can_play() -> bool:
    return shutil.which("aplay") is not None


def play(path: Path) -> None:
    subprocess.run(["aplay", "-q", str(path)], check=False)
