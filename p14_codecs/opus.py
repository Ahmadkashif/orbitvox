"""Opus through the system libopus, one packet at a time.

What it is: a small ctypes wrapper. It encodes 16 kHz speech into packets and
decodes them, passing "nothing arrived" for each lost packet.

Why it exists in a voice agent: Opus is what calls use today. ffmpeg can
encode Opus but can't drop chosen packets and run the decoder's own packet
loss concealment, and that behaviour is the thing this bench compares.

Tour stops: S3, S8.
"""
from __future__ import annotations

import ctypes
import ctypes.util
from functools import lru_cache

import numpy as np

from p14_codecs import SPEECH_RATE_HZ

OPUS_APPLICATION_VOIP = 2048
SET_BITRATE, SET_VBR, SET_COMPLEXITY = 4002, 4006, 4010
SET_INBAND_FEC, SET_PACKET_LOSS_PERC, GET_LOOKAHEAD = 4012, 4014, 4027
MAX_PACKET_BYTES = 1500
COMPLEXITY = 10
DEFAULT_FRAME_MS = 20
FLOAT_P, BYTE_P, INT_P = (ctypes.POINTER(t) for t in (ctypes.c_float, ctypes.c_ubyte, ctypes.c_int))


@lru_cache(maxsize=1)
def library() -> ctypes.CDLL:
    lib = ctypes.CDLL(ctypes.util.find_library("opus") or "libopus.so.0")
    lib.opus_get_version_string.restype = ctypes.c_char_p
    lib.opus_encoder_create.restype = lib.opus_decoder_create.restype = ctypes.c_void_p
    lib.opus_encoder_create.argtypes = [ctypes.c_int32, ctypes.c_int, ctypes.c_int, INT_P]
    lib.opus_decoder_create.argtypes = [ctypes.c_int32, ctypes.c_int, INT_P]
    lib.opus_encode_float.argtypes = [ctypes.c_void_p, FLOAT_P, ctypes.c_int, BYTE_P, ctypes.c_int32]
    lib.opus_decode_float.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, FLOAT_P,
                                      ctypes.c_int, ctypes.c_int]
    lib.opus_encoder_destroy.argtypes = lib.opus_decoder_destroy.argtypes = [ctypes.c_void_p]
    return lib


def version() -> str:
    return library().opus_get_version_string().decode()


def check(code: int) -> int:
    if code < 0:
        raise RuntimeError(f"libopus returned error {code}")
    return code


def _set(encoder: int, request: int, value: int) -> None:
    # opus_encoder_ctl takes variable arguments, so the pointer needs an explicit type.
    check(library().opus_encoder_ctl(ctypes.c_void_p(encoder), ctypes.c_int(request), ctypes.c_int32(value)))


def _lookahead_samples(encoder: int) -> int:
    value = ctypes.c_int32()
    check(library().opus_encoder_ctl(ctypes.c_void_p(encoder), ctypes.c_int(GET_LOOKAHEAD), ctypes.byref(value)))
    return value.value


def encode(samples: np.ndarray, kbps: float, frame_ms: int = DEFAULT_FRAME_MS, fec: bool = False,
           expected_loss_pct: int = 0) -> tuple[list[bytes], int]:
    """[S3] Speech to constant-size packets. Also returns the encoder's delay in samples."""
    lib, error = library(), ctypes.c_int()
    frame = SPEECH_RATE_HZ * frame_ms // 1000
    encoder = lib.opus_encoder_create(SPEECH_RATE_HZ, 1, OPUS_APPLICATION_VOIP, ctypes.byref(error))
    check(error.value)
    for request, value in ((SET_BITRATE, round(kbps * 1000)), (SET_VBR, 0), (SET_COMPLEXITY, COMPLEXITY),
                           (SET_INBAND_FEC, int(fec)), (SET_PACKET_LOSS_PERC, expected_loss_pct)):
        _set(encoder, request, value)
    lookahead = _lookahead_samples(encoder)
    count = -(-(len(samples) + lookahead) // frame)       # enough packets to flush the delay
    padded = np.ascontiguousarray(np.pad(samples, (0, count * frame - len(samples))), dtype=np.float32)
    out, packets = (ctypes.c_ubyte * MAX_PACKET_BYTES)(), []
    for i in range(count):
        pcm = padded[i * frame:(i + 1) * frame].ctypes.data_as(FLOAT_P)
        size = check(lib.opus_encode_float(encoder, pcm, frame, out, MAX_PACKET_BYTES))
        packets.append(bytes(out[:size]))
    lib.opus_encoder_destroy(encoder)
    return packets, lookahead


def decode(packets: list[bytes | None], lookahead: int, length: int, frame_ms: int = DEFAULT_FRAME_MS,
           fec: bool = False) -> np.ndarray:
    """[S8] None means the packet was lost. libopus then makes up the missing 20 ms itself."""
    lib, error = library(), ctypes.c_int()
    frame = SPEECH_RATE_HZ * frame_ms // 1000
    decoder = lib.opus_decoder_create(SPEECH_RATE_HZ, 1, ctypes.byref(error))
    check(error.value)
    out = np.zeros(len(packets) * frame, dtype=np.float32)
    for i, packet in enumerate(packets):
        target = out[i * frame:].ctypes.data_as(FLOAT_P)
        following = packets[i + 1] if i + 1 < len(packets) else None
        if packet is not None:
            check(lib.opus_decode_float(decoder, packet, len(packet), target, frame, 0))
        elif fec and following is not None:
            # In-band FEC: the next packet carries a coarse copy of this one.
            check(lib.opus_decode_float(decoder, following, len(following), target, frame, 1))
        else:
            check(lib.opus_decode_float(decoder, None, 0, target, frame, 0))
    lib.opus_decoder_destroy(decoder)
    return np.pad(out[lookahead:], (0, length))[:length]


def packets_bps(packets: list[bytes], frame_ms: int = DEFAULT_FRAME_MS) -> float:
    return sum(map(len, packets)) * 8 * 1000 / (len(packets) * frame_ms)
