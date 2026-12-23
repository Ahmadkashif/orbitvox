"""The fixed evaluation clips: one per speaker from LibriSpeech test-clean.

Why it exists: every codec and every link must be judged on the same
sentences. Test-clean has exactly 40 speakers, so 40 clips is one each.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from p14_codecs import DEFAULT_SEED
from p14_codecs.audio import load
from p14_codecs.fetch import TEST_CLEAN_DIR

MIN_CLIP_S, MAX_CLIP_S = 4.0, 10.0
EVAL_CLIPS = 40
SWEEP_CLIPS = 20      # the break-point sweep has many settings, so it uses the first 20


@dataclass(frozen=True)
class Clip:
    clip_id: str
    speaker: str
    path: Path
    text: str
    seconds: float

    def samples(self) -> np.ndarray:
        return load(self.path)


def transcripts(speaker_dir: Path) -> dict[str, str]:
    lines = [line for f in sorted(speaker_dir.glob("*/*.trans.txt")) for line in f.read_text().splitlines()]
    return dict(line.split(" ", 1) for line in lines)


def clips_of(speaker_dir: Path) -> list[Clip]:
    texts, found = transcripts(speaker_dir), []
    for path in sorted(speaker_dir.glob("*/*.flac")):
        seconds = sf.info(str(path)).duration
        if MIN_CLIP_S <= seconds <= MAX_CLIP_S:
            found.append(Clip(path.stem, speaker_dir.name, path, texts[path.stem], seconds))
    return found


def eval_clips(count: int = EVAL_CLIPS, seed: int = DEFAULT_SEED, per_speaker: int = 1,
               root: Path = TEST_CLEAN_DIR) -> list[Clip]:
    """The same clips for the same seed. A smaller count is always a prefix of a larger one."""
    if not root.exists():
        raise SystemExit("LibriSpeech test-clean is missing. Run: ./vl -m p14_codecs fetch --what test-clean")
    rng = np.random.default_rng(seed)
    speakers = sorted(p for p in root.iterdir() if p.is_dir())
    chosen: list[Clip] = []
    for index in rng.permutation(len(speakers)):
        options = clips_of(speakers[index])
        picks = rng.choice(len(options), size=min(per_speaker, len(options)), replace=False)
        chosen += [options[i] for i in picks]
    return chosen[:count]
