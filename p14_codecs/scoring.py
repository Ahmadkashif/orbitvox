"""Runs clips through a codec and a link, scores them, and remembers the result.

What it is: a small process pool plus a cache with one JSON line per clip and
setting. A stopped run picks up where it left off, and the same setting is
never scored twice.

Why it exists: Whisper and two scorers on every clip is the slow part of this
project. Short clips do not spread well over 8 threads, so two processes with
four threads each finish sooner.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
from dataclasses import asdict
from pathlib import Path

import numpy as np

from p14_codecs import CACHE_DIR, OUTPUT_DIR, cap_threads, pool_shape
from p14_codecs.evalset import Clip
from p14_codecs.link import LINKS, Link
from p14_codecs.metrics import bootstrap
from p14_codecs.transport import Setup

SCORING_VERSION = 1           # raise it when a change makes old scores wrong
WORKERS, THREADS_PER_WORKER = 2, 4         # each worker holds about 1.5 GB of models
CLEAN = LINKS["clean"]


def job_key(setup: Setup, link: Link, seed: int) -> str:
    # Header bytes change the arithmetic only, never the audio.
    audio_setup = {k: v for k, v in asdict(setup).items() if k != "header_bytes"}
    link_part = {k: v for k, v in asdict(link).items() if k not in ("name", "rtt_ms")}
    text = json.dumps([SCORING_VERSION, audio_setup, link_part, seed], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def cache_path(setup: Setup, link: Link, seed: int) -> Path:
    return CACHE_DIR / "scores" / f"{job_key(setup, link, seed)}.jsonl"


def read_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {row["clip"]: row for row in map(json.loads, path.read_text().splitlines())}


def clip_seed(clip_id: str, seed: int) -> int:
    """The link seed depends on the clip, not on the codec: both codecs meet the same outage."""
    return int(hashlib.sha256(f"{seed}:{clip_id}".encode()).hexdigest()[:8], 16)


def score_clip(job: tuple[Clip, Setup, Link, int]) -> dict:
    from p14_codecs import metrics
    from p14_codecs.transport import send

    clip, setup, link, seed = job
    original = clip.samples()
    if setup.codec == "original":
        heard, lost = original, 0.0
    elif setup.codec == "snac":
        from p14_codecs import codecs

        heard, lost = codecs.decode("snac", codecs.encode("snac", original), len(original)), 0.0
    else:
        received = send(original, setup, link, clip_seed(clip.clip_id, seed), clip.clip_id)
        heard, lost = received.samples, float(1 - received.arrived.mean())
    text = metrics.transcribe(heard)
    return {"clip": clip.clip_id, "seconds": clip.seconds, "lost": lost, "text": text,
            **metrics.word_errors(clip.text, text),
            "sim": float(metrics.reference_print(clip.clip_id, original) @ metrics.voice_print(heard)),
            "mos": metrics.predicted_mos(heard)}


def score(clips: list[Clip], jobs: list[tuple[Setup, Link]], seed: int, workers: int = WORKERS) -> list[list[dict]]:
    """Per-clip rows for each job, in clip order. Only missing rows are computed."""
    caches = [read_cache(cache_path(*job, seed)) for job in jobs]
    todo = [(j, clip) for j, cache in enumerate(caches) for clip in clips if clip.clip_id not in cache]
    if todo:
        (CACHE_DIR / "scores").mkdir(parents=True, exist_ok=True)
        work = [(clip, *jobs[j], seed) for j, clip in todo]
        workers, threads = pool_shape(min(workers, len(work)), THREADS_PER_WORKER)
        with mp.get_context("spawn").Pool(workers, cap_threads, (threads,)) as pool:
            for (j, clip), row in zip(todo, pool.imap(score_clip, work)):
                caches[j][clip.clip_id] = row
                with open(cache_path(*jobs[j], seed), "a") as handle:
                    handle.write(json.dumps(row) + "\n")
    return [[cache[clip.clip_id] for clip in clips] for cache in caches]


def summarize(rows: list[dict]) -> dict:
    """Averages with 95% intervals. WER pools errors over words, so long clips count more.

    [S4] A clip's errors are capped at its word count: no clip is worse than "every word wrong".
    Whisper sometimes loops after a gap ("Okay. Okay. Okay."), and one looping clip can add
    184 errors to a 23-word sentence. The rule was added after the first LEO run showed this.
    It applies to every codec, and the uncapped WER and the number of capped clips are kept.
    """
    words = [r["words"] for r in rows]
    capped = [min(r["errors"], r["words"]) for r in rows]
    return {"clips": len(rows),
            "wer": bootstrap(capped, words),
            "wer_uncapped": bootstrap([r["errors"] for r in rows], words),
            "capped_clips": sum(r["errors"] > r["words"] for r in rows),
            "insertions": sum(r["insertions"] for r in rows) / sum(words),
            "sim": bootstrap([r["sim"] for r in rows]),
            "mos": bootstrap([r["mos"] for r in rows]),
            "lost": float(np.mean([r["lost"] for r in rows]))}


def interval(stat: tuple[float, float, float], digits: int = 2, scale: float = 1.0) -> str:
    mean, low, high = (x * scale for x in stat)
    return f"{mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def cap_note(result: dict) -> str:
    """Says so in the output whenever the cap changed a number."""
    if not result["capped_clips"]:
        return ""
    return f"  ({result['capped_clips']} looping clips capped, uncapped WER {interval(result['wer_uncapped'], 1, 100)} %)"


def separated(a: tuple, b: tuple) -> bool:
    """True when two 95% intervals do not touch. The deck claims a difference only then."""
    return a[1] > b[2] or b[1] > a[2]


def save_result(filename: str, key: str, value: dict) -> None:
    path = OUTPUT_DIR / filename
    stored = json.loads(path.read_text()) if path.exists() else {}
    stored[key] = value
    path.write_text(json.dumps(stored, indent=1, sort_keys=True) + "\n")


def load_results(filename: str) -> dict:
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise SystemExit(f"{filename} is missing. Run the matching command first (see `all`).")
    return json.loads(path.read_text())
