"""P14 Codec and Token Lab (Orbitvox): which voice codecs hold up over satellite links.

What it is: a bench for neural audio codecs (Mimi, EnCodec, DAC, SNAC) and
Opus, a satellite link simulator, residual vector quantization from scratch,
and the P9 GPT trained on speech tokens.

Why it exists in a voice agent: speech models read and write codec tokens, and
a call over a thin link lives or dies by its codec. This package measures how
many bits each one needs and how each one fails when packets go missing.

Run it with `./vl -m p14_codecs <subcommand>`; `demo` is the guided tour.
"""
import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
DATA_DIR = PROJECT_DIR / "data"                 # shared, never committed
MODEL_DIR = DATA_DIR / "p14_models"             # every pretrained model this build downloads
CACHE_DIR = DATA_DIR / "p14_cache"              # decoded audio, scores and tokens, so stopped runs resume
OUTPUT_DIR = PACKAGE_DIR / "outputs"            # committed logs, tables and plots
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"    # ignored by git

SPEECH_RATE_HZ = 16_000      # LibriSpeech, Opus, Whisper and both scorers
CODEC_RATE_HZ = 24_000       # every neural codec here
DEFAULT_SEED = 0

# Keep Hugging Face files inside this project's folder. The user-wide cache belongs to other programs.
os.environ["HF_HOME"] = str(MODEL_DIR / "hf_home")


def quiet_transformers():
    """The transformers package without its progress bars, which would clutter the saved outputs."""
    import transformers

    transformers.utils.logging.disable_progress_bar()
    transformers.utils.logging.set_verbosity_error()
    return transformers


def pool_shape(workers: int, threads: int) -> tuple[int, int]:
    """Processes and threads for a scoring pool. ORBITVOX_POOL=1x1 shrinks it to share the machine."""
    asked = os.environ.get("ORBITVOX_POOL")
    return tuple(int(n) for n in asked.split("x")) if asked else (workers, threads)


def cap_threads(count: int) -> None:
    """Limit NumPy and PyTorch alike. Worker processes call this first, so the pool never overloads the CPU.

    Never ask PyTorch for more threads than OMP_THREAD_LIMIT allows. It does not
    raise an error: it returns wrong numbers. We saw a clip's MOS fall from 4.35 to 1.7 that way.
    """
    count = min(count, int(os.environ.get("OMP_THREAD_LIMIT", count)))
    import torch
    from threadpoolctl import threadpool_limits

    threadpool_limits(count)
    torch.set_num_threads(count)
