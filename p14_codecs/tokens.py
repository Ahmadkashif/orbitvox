"""Turns LibriSpeech dev-clean into Mimi latents and Mimi codes, once.

What it is: a resumable job that saves, for each speaker, the encoder's
latents (before quantization) and the first 8 codebooks.

Why it exists in a voice agent: the latents train our own quantizer, and the
codes are the "text" the token language model reads.

Tour stops: S11, S12.
"""
from __future__ import annotations

import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from p14_codecs import CACHE_DIR, SPEECH_RATE_HZ, cap_threads, pool_shape
from p14_codecs.audio import load
from p14_codecs.console import kv
from p14_codecs.fetch import DEV_CLEAN_DIR

TOKEN_DIR = CACHE_DIR / "tokens"
CORPUS_CODEBOOKS = 8
THREADS_PER_WORKER = 2
MAX_UTTERANCE_S = 20.0                # longer recordings are cut here to bound memory
HELD_OUT_SPEAKERS = 4                 # whole speakers, so validation voices are never trained on


def speakers() -> list[str]:
    return sorted(p.name for p in DEV_CLEAN_DIR.iterdir() if p.is_dir())


def encode_speaker(speaker: str) -> tuple[str, float]:
    import torch

    from p14_codecs.codecs import _wave, load_model

    model, latents, codes, ends, seconds = load_model("mimi"), [], [], [], 0.0
    with torch.inference_mode():
        for path in sorted((DEV_CLEAN_DIR / speaker).glob("*/*.flac")):
            samples = load(path)[:int(MAX_UTTERANCE_S * SPEECH_RATE_HZ)]
            z = model.encoder(_wave(samples)).latents
            codes.append(model.quantizer.encode(z, CORPUS_CODEBOOKS)[:, 0].numpy().astype(np.int16))
            latents.append(z[0].T.numpy().astype(np.float16))
            ends.append(z.shape[-1])
            seconds += len(samples) / SPEECH_RATE_HZ
    TOKEN_DIR.mkdir(parents=True, exist_ok=True)
    partial = TOKEN_DIR / f"{speaker}.partial.npz"
    np.savez(partial, latents=np.concatenate(latents), codes=np.concatenate(codes, axis=1),
             ends=np.cumsum(ends), seconds=seconds)
    partial.rename(TOKEN_DIR / f"{speaker}.npz")       # a stopped run never leaves a half file
    return speaker, seconds


def run_encode_corpus(args) -> None:
    started = time.perf_counter()
    todo = [s for s in speakers() if not (TOKEN_DIR / f"{s}.npz").exists()]
    if todo:
        workers, threads = pool_shape(args.workers, THREADS_PER_WORKER)
        with mp.get_context("spawn").Pool(workers, cap_threads, (threads,)) as pool:
            for speaker, seconds in pool.imap_unordered(encode_speaker, todo):
                print(f"speaker {speaker}: {seconds / 60:.1f} min of speech encoded")
                if time.perf_counter() - started > args.max_seconds:
                    pool.terminate()
                    print("time limit reached; run the same command again to go on")
                    break
    done = [s for s in speakers() if (TOKEN_DIR / f"{s}.npz").exists()]
    seconds = sum(float(np.load(TOKEN_DIR / f"{s}.npz")["seconds"]) for s in done)
    kv("speakers encoded", f"{len(done)} of {len(speakers())}")
    kv("speech", seconds / 3600, "hours")
    kv("frames at 12.5 per second", round(seconds * 12.5))


def split_speakers() -> dict[str, list[str]]:
    everyone = speakers()
    missing = [s for s in everyone if not (TOKEN_DIR / f"{s}.npz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} speakers are not encoded. Run: ./vl -m p14_codecs encode-corpus")
    order = np.random.default_rng(0).permutation(len(everyone))
    held = {everyone[i] for i in order[:HELD_OUT_SPEAKERS]}
    return {"train": [s for s in everyone if s not in held], "val": sorted(held)}


def load_latents(split: str) -> np.ndarray:
    return np.concatenate([np.load(TOKEN_DIR / f"{s}.npz")["latents"] for s in split_speakers()[split]]
                          ).astype(np.float32)


def load_utterances(split: str) -> list[np.ndarray]:
    """Codes (8, frames) for each recording."""
    found = []
    for speaker in split_speakers()[split]:
        with np.load(TOKEN_DIR / f"{speaker}.npz") as data:
            found += np.split(data["codes"], data["ends"][:-1], axis=1)
    return found
