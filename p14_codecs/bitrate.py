"""Bitrate arithmetic: what a codec sends, and what the network carries.

What it is: frame rate x codebooks x bits per code gives the codec rate. Adding
the IP, UDP and RTP headers gives the rate on the wire.

Why it exists in a voice agent: at 1 kbps the headers weigh more than the
speech, so the number on a codec's model card is not the number a link sees.

Tour stops: S1, S2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

IP_UDP_RTP_HEADER_BYTES = 40      # IPv4 20 + UDP 8 + RTP 12, no header compression


@dataclass(frozen=True)
class CodecSpec:
    name: str
    frame_rates_hz: tuple[float, ...]    # one entry per codebook
    codebook_size: int
    published_bps: float
    published_codebooks: int             # how many codebooks the published figure counts
    packet_ms: float                     # smallest useful unit to send

    @property
    def bits_per_code(self) -> int:
        return math.ceil(math.log2(self.codebook_size))

    def bps(self, codebooks: int | None = None) -> float:
        # [S1] codec rate: codes per second, summed over codebooks, times bits per code
        return sum(self.frame_rates_hz[:codebooks or self.published_codebooks]) * self.bits_per_code


SNAC_FRAME_HZ = 24_000 / 2048        # hop 512 times the coarsest stride 4
SPECS = {
    "mimi": CodecSpec("mimi", (12.5,) * 32, 2048, 1_100, 8, 80),
    "encodec": CodecSpec("encodec", (75.0,) * 32, 1024, 6_000, 8, 1000 / 75),
    "dac": CodecSpec("dac", (75.0,) * 32, 1024, 24_000, 32, 1000 / 75),
    # SNAC's three codebooks run at 1, 2 and 4 codes per coarse frame.
    "snac": CodecSpec("snac", (SNAC_FRAME_HZ, 2 * SNAC_FRAME_HZ, 4 * SNAC_FRAME_HZ), 4096, 980, 3, 1000 / SNAC_FRAME_HZ),
}


def codec_bps(frame_rate_hz: float, codebooks: int, bits_per_code: int) -> float:
    return frame_rate_hz * codebooks * bits_per_code


def wire_bps(payload_bps: float, packet_ms: float, header_bytes: int = IP_UDP_RTP_HEADER_BYTES) -> float:
    """[S2] Each packet carries whole bytes of payload plus its headers."""
    payload_bytes = math.ceil(payload_bps * packet_ms / 1000 / 8 - 1e-9)
    return (payload_bytes + header_bytes) * 8 * 1000 / packet_ms


def run_bitrate(args) -> None:
    from p14_codecs.console import heading, kv, print_table

    if args.frame_rate:
        rate = codec_bps(args.frame_rate, args.codebooks or 8, args.bits)
        kv(f"{args.frame_rate:g} frames/s x {args.codebooks or 8} codebooks x {args.bits} bits", rate / 1000, "kbps")
        return
    heading("Codec rate: codes per second x bits per code")
    rows = []
    for name in ([args.codec] if args.codec in SPECS else SPECS):
        spec = SPECS[name]
        books = args.codebooks or spec.published_codebooks
        rows.append((name, books, sum(spec.frame_rates_hz[:books]), spec.bits_per_code, spec.bps(books) / 1000,
                     spec.published_bps / 1000 if books == spec.published_codebooks else "-"))
    print_table(["codec", "codebooks", "codes/s", "bits", "computed kbps", "published kbps"], rows)
    heading(f"Rate on the wire: every packet adds {args.header_bytes} header bytes")
    rows = []
    for name, payload, frame_ms in (("opus 6 kbps", 6000, 20), ("mimi x8", 1100, 80)):
        for bundle in sorted({1, 2, 3, args.frames_per_packet}):
            packet_ms = frame_ms * bundle
            wire = wire_bps(payload, packet_ms, args.header_bytes)
            rows.append((name, bundle, packet_ms, wire / 1000, round(100 * payload / wire)))
    print_table(["codec", "frames/packet", "packet ms", "wire kbps", "speech share %"], rows)
