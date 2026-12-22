"""Five ways to break a codec pipeline, each with a symptom you can hear or measure.

Why it exists: most codec bugs do not raise an error. The audio is just
wrong, and it helps to know what each mistake sounds like.

Tour stop: S15.
"""
from __future__ import annotations

import numpy as np

from p14_codecs import CACHE_DIR, SPEECH_RATE_HZ

FAULTS = ("shuffle-codebooks", "sample-rate", "drop-frames", "flat-offset", "dead-codes")
LOOK_FOR = {
    "shuffle-codebooks": "codes decoded with the wrong codebooks: speech turns to noise",
    "sample-rate": "16 kHz audio fed to a 24 kHz codec as if it matched: fast and high",
    "drop-frames": "lost frames removed instead of filled: the clip gets shorter and drifts",
    "flat-offset": "the flattened row read one token late: every code lands in the next codebook",
    "dead-codes": "no k-means start and no resets: few codes are used and the error stays high",
}


def shuffled_codebooks(codes: list[np.ndarray]) -> list[np.ndarray]:
    return codes[1:] + codes[:1]


def off_by_one(codes: list[np.ndarray]) -> list[np.ndarray]:
    from p14_codecs.patterns import flatten, unflatten

    row = flatten(np.stack(codes))
    return list(unflatten(np.roll(row, -1), len(codes)))


def wrong_rate(samples: np.ndarray) -> np.ndarray:
    """What the codec hears when 16 kHz samples are labelled 24 kHz: the clip lasts two thirds as long."""
    from p14_codecs.audio import resample

    return resample(samples, 24_000, SPEECH_RATE_HZ)


def dropped_frames(codes: list[np.ndarray], seed: int) -> tuple[list[np.ndarray], int]:
    from p14_codecs.link import LINKS, deliver
    from p14_codecs.transport import conceal_codes

    count = len(codes[0])
    ok, _ = deliver(np.arange(count) * 80.0, LINKS["leo"].with_changes(outage_ms=600), count * 80.0, seed)
    return conceal_codes(codes, ok, "drop"), int((~ok).sum())


def broken_audio(name: str, samples: np.ndarray, seed: int) -> tuple[np.ndarray, str]:
    """The damaged clip, and one line about what changed."""
    from p14_codecs import codecs

    if name == "sample-rate":
        short = wrong_rate(samples)
        codes = codecs.encode("mimi", short)
        return codecs.decode("mimi", codes, len(short)), f"{len(short) / len(samples):.2f} of the original length"
    codes = codecs.encode("mimi", samples)
    if name == "drop-frames":
        codes, gone = dropped_frames(codes, seed)
        length = len(codes[0]) * SPEECH_RATE_HZ * 80 // 1000
        return codecs.decode("mimi", codes, length), f"{gone} frames gone, {gone * 80} ms shorter"
    codes = shuffled_codebooks(codes) if name == "shuffle-codebooks" else off_by_one(codes)
    return codecs.decode("mimi", codes, len(samples)), "same length, same codes, wrong places"


def run_break(args) -> None:
    from p14_codecs.console import heading, kv, print_table

    heading(f"Fault: {args.inject}")
    kv("look for", LOOK_FOR[args.inject])
    if args.inject == "dead-codes":
        show_dead_codes(args.seed)
        return
    from p14_codecs import codecs
    from p14_codecs.audio import can_play, play, write_wav
    from p14_codecs.evalset import eval_clips
    from p14_codecs.metrics import normalize, predicted_mos, transcribe, voice_print, word_errors

    clip = eval_clips(args.clip + 1, args.seed)[args.clip]
    samples = clip.samples()
    healthy = codecs.decode("mimi", codecs.encode("mimi", samples), len(samples))
    broken, note = broken_audio(args.inject, samples, args.seed)
    kv("what changed", note)
    voice, rows = voice_print(samples), []
    for label, audio in (("healthy", healthy), ("broken", broken)):
        heard = transcribe(audio)
        errors = word_errors(clip.text, heard)
        rows.append((label, len(audio) / SPEECH_RATE_HZ, 100 * errors["errors"] / errors["words"],
                     float(voice @ voice_print(audio)), predicted_mos(audio)))
        print(f"{label} transcript: {normalize(heard)[:90]}")
    print_table(["version", "seconds", "WER %", "speaker similarity", "predicted MOS"], rows)
    path = write_wav(CACHE_DIR / "break" / f"{args.inject}.wav", broken)
    if can_play() and not args.no_play:
        play(path)


def show_dead_codes(seed: int) -> None:
    """A small quantizer on toy data, so the fault shows in a second."""
    from p14_codecs.console import print_table
    from p14_codecs.rvq import RVQConfig, fit, toy_latents

    data, rows = toy_latents(8000, seed), []
    for label, init, reset in (("healthy", "kmeans", True), ("broken", "random", False)):
        log: list[tuple] = []
        fit(data, RVQConfig(4, 128, 40, 2048, init=init, dead_code_reset=reset, seed=seed), lambda *r: log.append(r))
        rows += [(label, stage, f"{mse:.4f}", f"{used} of 128") for stage, mse, used in log]
    print_table(["version", "stage", "error left", "codes in use"], rows)
