"""One interface over four pretrained neural codecs: encode to codes, decode to speech.

What it is: Mimi, EnCodec, DAC and SNAC behind the same two calls, so the
bench can swap them with a flag. All run at 24 kHz; callers pass 16 kHz speech.

Why it exists in a voice agent: these are the tokenizers inside speech
models. A token LM can never sound better than its codec's own round trip.

Tour stops: S1, S4.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import torch

from p14_codecs import CACHE_DIR, CODEC_RATE_HZ, SPEECH_RATE_HZ, quiet_transformers
from p14_codecs.audio import fit_length, resample
from p14_codecs.bitrate import SPECS
from p14_codecs.fetch import model_dir

DEFAULT_CODEBOOKS = {"mimi": 8, "encodec": 8, "dac": 32, "snac": 3}
ENCODEC_KBPS_PER_CODEBOOK = 0.75


def _wave(samples: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(resample(samples, SPEECH_RATE_HZ, CODEC_RATE_HZ))[None, None]


def _speech(wave: torch.Tensor, length: int) -> np.ndarray:
    return fit_length(resample(wave.squeeze().numpy(), CODEC_RATE_HZ, SPEECH_RATE_HZ), length)


@lru_cache(maxsize=2)
def load_model(name: str) -> torch.nn.Module:
    folder = model_dir(name)
    if name == "snac":
        from snac import SNAC

        return SNAC.from_pretrained(folder).eval()
    classes = {"mimi": "MimiModel", "encodec": "EncodecModel", "dac": "DacModel"}
    return getattr(quiet_transformers(), classes[name]).from_pretrained(folder).eval()


@torch.inference_mode()
def encode(name: str, samples: np.ndarray, codebooks: int | None = None) -> list[np.ndarray]:
    """[S4] One array of codes per codebook. SNAC's arrays have different lengths; the others match."""
    model, wave = load_model(name), _wave(samples)
    k = codebooks or DEFAULT_CODEBOOKS[name]
    if name == "mimi":
        codes = model.encode(wave, num_quantizers=k).audio_codes[0]
    elif name == "encodec":
        codes = model.encode(wave, bandwidth=k * ENCODEC_KBPS_PER_CODEBOOK).audio_codes[0, 0]
    elif name == "dac":
        hop = model.config.hop_length
        wave = torch.nn.functional.pad(wave, (0, -wave.shape[-1] % hop))
        codes = model.encode(wave, n_quantizers=k).audio_codes[0]
    else:
        codes = [c[0] for c in model.encode(wave)]
    return [c.numpy().astype(np.int64) for c in codes][:k]


def encode_clip(name: str, clip_id: str, samples: np.ndarray, codebooks: int | None = None) -> list[np.ndarray]:
    """`encode`, remembered on disk. Every link setting starts from the same codes.

    Mimi's codes for k codebooks are the first k of its 32, so one encoding serves them all.
    """
    k = codebooks or DEFAULT_CODEBOOKS[name]
    stored = 32 if name == "mimi" else k
    path = CACHE_DIR / "codes" / f"{name}-{stored}-{clip_id}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.npy")
        np.save(partial, np.stack(encode(name, samples, stored)))
        partial.rename(path)
    return list(np.load(path)[:k])


@torch.inference_mode()
def skip_mimi_quantizer(latents: torch.Tensor) -> torch.Tensor:
    """[S11] (N, 512) encoder latents to what Mimi's decoder would get if nothing were rounded.

    Mimi's quantizer projects latents on the way in and again on the way out, once for the
    semantic codebook and once for the acoustic ones, and adds the two. So the decoder reads a
    different space from the one the encoder writes, about 30 times larger. A replacement
    quantizer must work in the decoder's space, or its output decodes to noise.
    """
    quantizer = load_model("mimi").quantizer
    halves = quantizer.semantic_residual_vector_quantizer, quantizer.acoustic_residual_vector_quantizer
    z = latents.T[None]
    return sum(half.output_proj(half.input_proj(z)) for half in halves)[0].T


@torch.inference_mode()
def decode(name: str, codes: list[np.ndarray], length: int) -> np.ndarray:
    model = load_model(name)
    if name == "snac":
        # SNAC adds random noise inside its decoder, so fix the seed for repeatable audio.
        torch.manual_seed(0)
        return _speech(model.decode([torch.from_numpy(c)[None] for c in codes]), length)
    stacked = torch.from_numpy(np.stack(codes).astype(np.int64))[None]      # the corpus stores 16-bit codes
    if name == "encodec":
        return _speech(model.decode(stacked[None], [None]).audio_values, length)
    if name == "dac":
        return _speech(model.decode(audio_codes=stacked).audio_values, length)
    return _speech(model.decode(stacked).audio_values, length)


def measured_bps(name: str, codes: list[np.ndarray], seconds: float) -> float:
    """Bits really produced, counted from the codes, not from the model card."""
    return sum(len(c) for c in codes) * SPECS[name].bits_per_code / seconds
