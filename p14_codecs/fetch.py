"""Downloads: prints each item's size and licence first, then fetches it into data/.

Why it exists: licences decide what may be published. The table here is the
one source for NOTICE.md and the deck.
"""
from __future__ import annotations

import tarfile
import urllib.request
from dataclasses import dataclass

from p14_codecs import DATA_DIR, MODEL_DIR
from p14_codecs.console import heading, kv, print_table


@dataclass(frozen=True)
class Item:
    source: str
    size_mb: int
    licence: str
    files: tuple[str, ...] = ()     # empty means it is not on Hugging Face


ITEMS = {
    "test-clean": Item("https://openslr.elda.org/resources/12/test-clean.tar.gz", 347, "CC BY 4.0"),
    "whisper": Item("openai-whisper base.en", 145, "MIT"),
    "mimi": Item("kyutai/mimi", 385, "CC BY 4.0", ("config.json", "model.safetensors", "preprocessor_config.json")),
    "encodec": Item("facebook/encodec_24khz", 93, "weights not stated, treated as non-commercial",
                    ("config.json", "model.safetensors", "preprocessor_config.json")),
    "dac": Item("descript/dac_24khz", 299, "MIT (from the DAC repo)",
                ("config.json", "model.safetensors", "preprocessor_config.json")),
    "snac": Item("hubertsiuzdak/snac_24khz", 79, "MIT", ("config.json", "pytorch_model.bin")),
    "speaker": Item("microsoft/wavlm-base-plus-sv", 405, "CC BY-SA 3.0 (from the UniSpeech repo)",
                    ("config.json", "pytorch_model.bin", "preprocessor_config.json")),
    "utmos": Item("balacoon/utmos", 413, "MIT", ("utmos.jit",)),
}
TEST_CLEAN_DIR = DATA_DIR / "LibriSpeech" / "test-clean"
DEV_CLEAN_DIR = DATA_DIR / "LibriSpeech" / "dev-clean"
WHISPER_DIR = MODEL_DIR / "whisper"


def model_path(name: str, filename: str = "config.json") -> str:
    """Local path of a downloaded file. Never touches the network."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return hf_hub_download(ITEMS[name].source, filename, cache_dir=MODEL_DIR, local_files_only=True)
    except LocalEntryNotFoundError:
        raise SystemExit(f"{name} is missing. Run: ./vl -m p14_codecs fetch --what {name}") from None


def model_dir(name: str) -> str:
    return model_path(name).rsplit("/", 1)[0]


def fetch_test_clean() -> None:
    if TEST_CLEAN_DIR.exists():
        return
    archive = DATA_DIR / "p14_test-clean.tar.gz"
    urllib.request.urlretrieve(ITEMS["test-clean"].source, archive)
    with tarfile.open(archive) as tar:
        # Only the new split: the shared LibriSpeech folder already holds dev-clean and its text files.
        members = [m for m in tar.getmembers() if m.name.startswith("LibriSpeech/test-clean")]
        tar.extractall(DATA_DIR, members=members, filter="data")
    archive.unlink()


def fetch_one(name: str) -> str:
    if name == "test-clean":
        fetch_test_clean()
        return str(TEST_CLEAN_DIR)
    if name == "whisper":
        import whisper

        whisper.load_model("base.en", device="cpu", download_root=str(WHISPER_DIR))
        return str(WHISPER_DIR)
    from huggingface_hub import hf_hub_download

    for filename in ITEMS[name].files:
        path = hf_hub_download(ITEMS[name].source, filename, cache_dir=MODEL_DIR)
    return path


def run_fetch(args) -> None:
    names = args.what or list(ITEMS)
    heading("Downloads: size and licence")
    print_table(["item", "source", "MB", "licence"],
                [(n, ITEMS[n].source, ITEMS[n].size_mb, ITEMS[n].licence) for n in names])
    kv("total", sum(ITEMS[n].size_mb for n in names), "MB")
    if args.list:
        return
    for name in names:
        fetch_one(name)
        kv("ready", name)
