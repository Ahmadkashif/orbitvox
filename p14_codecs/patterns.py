"""Three ways to feed several codebooks to a language model that reads one token at a time.

What it is: flattening (used by our token LM), the delay pattern (implemented
and tested here, not trained) and the step arithmetic for a depth transformer.

Why it exists in a voice agent: the choice decides how many model steps one
frame of speech costs, and so whether a speech model can talk in real time.

Tour stop: S13.
"""
from __future__ import annotations

import numpy as np

CODEBOOK_SIZE = 2048                  # Mimi
FRAME_RATE_HZ = 12.5
PAD = CODEBOOK_SIZE                   # fills the holes the delay leaves


def flatten(codes: np.ndarray) -> np.ndarray:
    """[S13] (K, T) codes to one row: frame by frame, each codebook with its own range of ids."""
    books = codes.shape[0]
    offsets = np.arange(books)[:, None] * CODEBOOK_SIZE
    return (codes.astype(np.int64) + offsets).T.reshape(-1)


def unflatten(ids: np.ndarray, books: int) -> np.ndarray:
    """Back to (K, T). An unfinished last frame is dropped."""
    whole = len(ids) // books * books
    return (np.asarray(ids[:whole]) % CODEBOOK_SIZE).reshape(-1, books).T


def delay(codes: np.ndarray) -> np.ndarray:
    """[S13] Shift codebook k right by k steps, so step t can see the coarser codes of its own frame."""
    books, frames = codes.shape
    out = np.full((books, frames + books - 1), PAD, dtype=np.int64)
    for k in range(books):
        out[k, k:k + frames] = codes[k]
    return out


def undelay(delayed: np.ndarray) -> np.ndarray:
    books, steps = delayed.shape
    frames = steps - books + 1
    return np.stack([delayed[k, k:k + frames] for k in range(books)])


def step_costs(books: int) -> list[tuple[str, float, float, int]]:
    """Pattern, big-model steps per second, small-model steps per second, frames of extra delay."""
    return [("flatten", books * FRAME_RATE_HZ, 0.0, 0),
            ("delay pattern", FRAME_RATE_HZ, 0.0, books - 1),
            ("depth transformer", FRAME_RATE_HZ, books * FRAME_RATE_HZ, 0)]


def run_delay_pattern(args) -> None:
    from p14_codecs.console import heading, print_table

    books = args.codebooks or 4
    codes = np.arange(5)[None] + 10 * np.arange(1, books + 1)[:, None]
    heading(f"Delay pattern, {books} codebooks, 5 frames ('-' is padding)")
    for k, row in enumerate(delay(codes)):
        print(f"codebook {k}: " + " ".join("  -" if v == PAD else f"{v:3d}" for v in row))
    assert (undelay(delay(codes)) == codes).all()
    heading("What each pattern costs per second of speech")
    print_table(["pattern", "main model steps/s", "small model steps/s", "extra frames of delay", "extra ms"],
                [(*row, round(row[3] * 1000 / FRAME_RATE_HZ)) for row in step_costs(books)])
