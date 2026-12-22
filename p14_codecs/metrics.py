"""Three scores for a damaged clip: words, speaker, and overall quality.

What it is: WER with Whisper base.en, speaker similarity with a WavLM speaker
model, and a predicted opinion score with UTMOS (version 1). Every average
comes with a 95% bootstrap interval.

Why it exists in a voice agent: a codec can keep the words and lose the voice,
or the other way round. One score would hide that.

Tour stop: S4.
"""
from __future__ import annotations

import os
import re
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from p14_codecs import CACHE_DIR, DEFAULT_SEED, MODEL_DIR, SPEECH_RATE_HZ, quiet_transformers
from p14_codecs.fetch import WHISPER_DIR, model_dir, model_path

BOOTSTRAP_ROUNDS = 2000
METRICS = ("wer", "sim", "mos")


@lru_cache(maxsize=1)
def _whisper():
    import whisper

    if not (WHISPER_DIR / "base.en.pt").exists():
        raise SystemExit("whisper is missing. Run: ./vl -m p14_codecs fetch --what whisper")
    return whisper.load_model("base.en", device="cpu", download_root=str(WHISPER_DIR))


@lru_cache(maxsize=1)
def _normalizer():
    from whisper.normalizers import EnglishTextNormalizer

    return EnglishTextNormalizer()


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", _normalizer()(text)).strip()


def transcribe(samples: np.ndarray) -> str:
    """Greedy decoding with no memory of earlier text, so the same audio gives the same words."""
    result = _whisper().transcribe(samples.astype(np.float32), language="en", temperature=0.0, fp16=False,
                                   condition_on_previous_text=False)
    return result["text"].strip()


def word_errors(reference: str, heard: str) -> dict[str, int]:
    """[S4] Counts, not a ratio: a set's WER is total errors over total words."""
    import jiwer

    ref, hyp = normalize(reference), normalize(heard)
    if not hyp:
        return {"errors": len(ref.split()), "insertions": 0, "words": len(ref.split())}
    out = jiwer.process_words(ref, hyp)
    return {"errors": out.substitutions + out.deletions + out.insertions, "insertions": out.insertions,
            "words": len(ref.split())}


@lru_cache(maxsize=1)
def _speaker_model():
    lib, folder = quiet_transformers(), model_dir("speaker")
    return lib.AutoFeatureExtractor.from_pretrained(folder), lib.WavLMForXVector.from_pretrained(folder).eval()


@torch.inference_mode()
def voice_print(samples: np.ndarray) -> np.ndarray:
    """A unit vector for who is speaking. Kept in memory or the untracked cache, never committed."""
    extractor, model = _speaker_model()
    inputs = extractor(samples, sampling_rate=SPEECH_RATE_HZ, return_tensors="pt")
    vector = model(**inputs).embeddings[0].numpy()
    return vector / np.linalg.norm(vector)


def reference_print(clip_id: str, samples: np.ndarray) -> np.ndarray:
    """The original clip's voice print. Every setting needs it, so it is computed once."""
    path = CACHE_DIR / "voice_prints" / f"{clip_id}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.npy")
        np.save(partial, voice_print(samples))
        partial.rename(path)
    return np.load(path)


def utmos_for_cpu() -> Path:
    """The published file was traced on a GPU and names "cuda:0" in its code. Copy it with "cpu" instead.

    Only that device name changes. The weights are copied byte for byte.
    """
    target = MODEL_DIR / "utmos-cpu.jit"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(f".{os.getpid()}.partial")
        with zipfile.ZipFile(model_path("utmos", "utmos.jit")) as source, zipfile.ZipFile(partial, "w") as copy:
            for name in source.namelist():
                data = source.read(name)
                copy.writestr(name, data.replace(b'"cuda:0"', b'"cpu"') if name.endswith(".py") else data)
        partial.rename(target)
    return target


@lru_cache(maxsize=1)
def _utmos():
    return torch.jit.load(str(utmos_for_cpu()), map_location="cpu").eval()


@torch.inference_mode()
def predicted_mos(samples: np.ndarray) -> float:
    pcm = torch.from_numpy((np.clip(samples, -1, 1) * 32767).astype(np.int16))[None]
    return float(_utmos()(pcm))


def bootstrap(values: np.ndarray, weights: np.ndarray | None = None, seed: int = DEFAULT_SEED,
              rounds: int = BOOTSTRAP_ROUNDS) -> tuple[float, float, float]:
    """[S4] Mean and 95% interval, resampling whole clips. With weights: total value over total weight."""
    values = np.asarray(values, dtype=float)
    weights = np.ones_like(values) if weights is None else np.asarray(weights, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(values), (rounds, len(values)))
    means = values[picks].sum(axis=1) / weights[picks].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.sum() / weights.sum()), float(low), float(high)
