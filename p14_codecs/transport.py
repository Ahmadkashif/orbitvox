"""Speech over a link: codec frames into packets, across, and back to speech.

What it is: `send` runs one clip through Opus or a neural codec over a Link.
Opus fills gaps with its own concealment. Mimi has none, so this file adds a
simple one: repeat the last frame, or play silence.

Why it exists in a voice agent: a lost Opus packet is a 20 ms hole. A lost
Mimi packet is an 80 ms hole, and the decoder's memory carries the damage on.

Tour stops: S5, S8.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from p14_codecs import SPEECH_RATE_HZ, codecs, opus
from p14_codecs.audio import fit_length
from p14_codecs.bitrate import IP_UDP_RTP_HEADER_BYTES, SPECS, wire_bps
from p14_codecs.link import Link, deliver, mouth_to_ear_ms

FADE_MS = 5


@dataclass(frozen=True)
class Setup:
    """Everything about the sender that a flag can change."""
    codec: str = "opus"
    kbps: float = 6.0                    # Opus only
    codebooks: int | None = None         # neural codecs only
    frames_per_packet: int = 1
    conceal: str = "repeat"              # neural codecs only: repeat, silence or drop
    fec: bool = False                    # Opus only
    header_bytes: int = IP_UDP_RTP_HEADER_BYTES

    @property
    def label(self) -> str:
        if self.codec == "opus":
            return f"opus {self.kbps:g} kbps"
        return f"{self.codec} x{self.codebooks or codecs.DEFAULT_CODEBOOKS[self.codec]}"

    @property
    def packet_ms(self) -> float:
        frame = opus.DEFAULT_FRAME_MS if self.codec == "opus" else SPECS[self.codec].packet_ms
        return frame * self.frames_per_packet

    @property
    def codec_bps(self) -> float:
        return self.kbps * 1000 if self.codec == "opus" else SPECS[self.codec].bps(self.codebooks)

    @property
    def on_wire_bps(self) -> float:
        return wire_bps(self.codec_bps, self.packet_ms, self.header_bytes)


@dataclass
class Received:
    samples: np.ndarray
    arrived: np.ndarray        # one flag per packet
    arrive_ms: np.ndarray
    mouth_to_ear_ms: float


def frame_flags(arrived: np.ndarray, frames: int, frames_per_packet: int) -> np.ndarray:
    """[S5] Bundling: one lost packet takes every frame inside it."""
    return np.repeat(arrived, frames_per_packet)[:frames]


def conceal_codes(codes: list[np.ndarray], ok: np.ndarray, mode: str) -> list[np.ndarray]:
    """[S8] Fill or remove lost frames before decoding."""
    if mode == "drop":
        return [c[ok] for c in codes]
    last_good = np.maximum.accumulate(np.where(ok, np.arange(len(ok)), -1))
    # Frames lost before anything arrived have nothing to repeat, so use the first good one.
    first_good = int(np.argmax(ok)) if ok.any() else 0
    source = np.where(last_good >= 0, last_good, first_good)
    return [c[source] for c in codes]


def mute_lost(samples: np.ndarray, ok: np.ndarray, frame_ms: float) -> np.ndarray:
    """Silence during lost frames, with a short fade so the edges do not click."""
    frame = round(frame_ms * SPEECH_RATE_HZ / 1000)
    gain = fit_length(np.repeat(ok.astype(np.float32), frame), len(samples))
    fade = np.ones(FADE_MS * SPEECH_RATE_HZ // 1000) / (FADE_MS * SPEECH_RATE_HZ // 1000)
    return samples * np.convolve(gain, fade, mode="same").astype(np.float32)


def packet_times_ms(frames: int, setup: Setup) -> np.ndarray:
    return np.arange(-(-frames // setup.frames_per_packet)) * setup.packet_ms


def _send_opus(samples: np.ndarray, setup: Setup, link: Link, seed: int, total_ms: float, _clip_id: str | None):
    packets, lookahead = opus.encode(samples, setup.kbps, fec=setup.fec,
                                     expected_loss_pct=round(link.loss_pct) if setup.fec else 0)
    arrived, arrive_ms = deliver(packet_times_ms(len(packets), setup), link, total_ms, seed)
    ok = frame_flags(arrived, len(packets), setup.frames_per_packet)
    kept = [p if good else None for p, good in zip(packets, ok)]
    return opus.decode(kept, lookahead, len(samples), fec=setup.fec), arrived, arrive_ms


def _send_neural(samples: np.ndarray, setup: Setup, link: Link, seed: int, total_ms: float, clip_id: str | None):
    if clip_id:
        codes = codecs.encode_clip(setup.codec, clip_id, samples, setup.codebooks)
    else:
        codes = codecs.encode(setup.codec, samples, setup.codebooks)
    if setup.codec == "snac":
        raise SystemExit("snac runs in `bench` only: its three code rates need their own packet format")
    arrived, arrive_ms = deliver(packet_times_ms(len(codes[0]), setup), link, total_ms, seed)
    ok = frame_flags(arrived, len(codes[0]), setup.frames_per_packet)
    if not ok.any():
        return np.zeros_like(samples), arrived, arrive_ms
    out = codecs.decode(setup.codec, conceal_codes(codes, ok, setup.conceal), len(samples))
    if setup.conceal == "silence":
        out = mute_lost(out, ok, SPECS[setup.codec].packet_ms)
    return out, arrived, arrive_ms


def send(samples: np.ndarray, setup: Setup, link: Link, seed: int, clip_id: str | None = None) -> Received:
    """One clip through one codec and one link. Pass `clip_id` to reuse the clip's saved codes."""
    total_ms = len(samples) * 1000 / SPEECH_RATE_HZ
    route = _send_opus if setup.codec == "opus" else _send_neural
    out, arrived, arrive_ms = route(samples, setup, link, seed, total_ms, clip_id)
    return Received(out, arrived, arrive_ms, mouth_to_ear_ms(link, setup.packet_ms))
