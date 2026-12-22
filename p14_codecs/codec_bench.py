"""Quality against bitrate on a clean link, for every codec.

What it is: runs the same 40 sentences through each codec setting, scores
them, and builds the quality curves and the semantic-against-acoustic split.

Why it exists in a voice agent: it says how many bits the words need, how many
the voice needs, and which codec spends them best.

Tour stops: S4, S9.
"""
from __future__ import annotations

from p14_codecs import opus
from p14_codecs.console import heading, kv, print_table
from p14_codecs.evalset import eval_clips
from p14_codecs.scoring import cap_note, CLEAN, interval, load_results, save_result, score, separated, summarize
from p14_codecs.transport import Setup

RESULTS = "bench.json"
SCALE_RESULTS = "speaker_scale.json"
BENCH_CODEBOOKS = {"mimi": (1, 2, 4, 8, 16, 32), "encodec": (2, 4, 8), "dac": (2, 4, 8, 32), "snac": (3,)}
OPUS_KBPS = (6, 8, 12, 24)
ORIGINAL = Setup(codec="original")


def bench_setups(codec: str, codebooks: list[int] | None, kbps: list[float] | None) -> list[Setup]:
    if codec == "original":
        return [ORIGINAL]
    if codec == "opus":
        return [Setup("opus", kbps=k) for k in kbps or OPUS_KBPS]
    return [Setup(codec, codebooks=k) for k in codebooks or BENCH_CODEBOOKS[codec]]


def label(setup: Setup) -> str:
    return "original" if setup.codec == "original" else setup.label


def codec_kbps(setup: Setup) -> float:
    if setup.codec == "original":
        return 256.0                       # 16 kHz x 16 bits
    return setup.codec_bps / 1000


def run_bench(args) -> None:
    if args.report:
        report()
        return
    if args.codec == "opus":
        kv("Opus library", opus.version())
    clips = eval_clips(args.clips, args.seed)
    setups = bench_setups(args.codec, args.codebooks, args.kbps)
    for setup, rows in zip(setups, score(clips, [(s, CLEAN) for s in setups], args.seed, args.workers)):
        result = summarize(rows) | {"codec": setup.codec, "codebooks": setup.codebooks, "kbps": codec_kbps(setup)}
        save_result(RESULTS, label(setup), result)
        print_one(label(setup), result)


def print_one(name: str, result: dict) -> None:
    kv(name, f"{result['kbps']:.2f} kbps  WER {interval(result['wer'], 1, 100)} %  "
             f"similarity {interval(result['sim'])}  MOS {interval(result['mos'])}{cap_note(result)}")


def report() -> None:
    results = load_results(RESULTS)
    heading("Quality against bitrate, clean link, mean [95% interval]")
    ordered = sorted(results.items(), key=lambda item: (item[1]["codec"], item[1]["kbps"]))
    print_table(["codec", "kbps", "WER %", "uncapped", "made-up words %", "speaker similarity", "predicted MOS"],
                [(n, r["kbps"], interval(r["wer"], 1, 100), 100 * r["wer_uncapped"][0], 100 * r["insertions"], interval(r["sim"]),
                  interval(r["mos"])) for n, r in ordered])
    clips = {r["clips"] for r in results.values()}
    kv("clips per row", "/".join(map(str, sorted(clips))), "(one per speaker, LibriSpeech test-clean)")
    print("MOS here is UTMOS version 1. Whisper may have seen LibriSpeech, so compare rows, not absolute WER.")


# --- which codebooks carry the words, and which carry the voice --------------------------------

def run_semantic(args) -> None:
    """[S9] Mimi decoded from its first k codebooks only."""
    clips = eval_clips(args.clips, args.seed)
    setups = bench_setups("mimi", args.codebooks, None)
    results = {}
    for setup, rows in zip(setups, score(clips, [(s, CLEAN) for s in setups], args.seed, args.workers)):
        results[setup.codebooks] = summarize(rows) | {"codec": "mimi", "codebooks": setup.codebooks,
                                                      "kbps": codec_kbps(setup)}
        save_result(RESULTS, setup.label, results[setup.codebooks])
    heading("Mimi decoded from its first k codebooks, mean [95% interval]")
    print_table(["codebooks", "kbps", "WER %", "uncapped", "speaker similarity", "predicted MOS"],
                [(k, r["kbps"], interval(r["wer"], 1, 100), 100 * r["wer_uncapped"][0], interval(r["sim"]), interval(r["mos"]))
                 for k, r in results.items()])
    ks = sorted(results)
    for a, b in zip(ks, ks[1:]):
        gains = [name for name, metric in (("WER", "wer"), ("similarity", "sim"), ("MOS", "mos"))
                 if separated(results[a][metric], results[b][metric])]
        kv(f"{a} to {b} codebooks: intervals separate for", ", ".join(gains) or "nothing")


def run_speaker_scale(args) -> None:
    """Similarity between two different original clips: the ruler for every similarity here."""
    import numpy as np

    from p14_codecs.metrics import bootstrap, voice_print

    clips = eval_clips(2 * args.clips, args.seed, per_speaker=2)
    prints = np.stack([voice_print(c.samples()) for c in clips])
    first, second = prints[0::2], prints[1::2]
    same = (first * second).sum(axis=1)
    different = (first * np.roll(second, 1, axis=0)).sum(axis=1)
    heading("What a similarity score means (original audio, no codec)")
    rows = {"same speaker, two sentences": bootstrap(same), "two different speakers": bootstrap(different)}
    print_table(["pair", "similarity"], [(name, interval(stat)) for name, stat in rows.items()])
    kv("pairs of each kind", len(same))
    for name, stat in rows.items():
        save_result(SCALE_RESULTS, name, {"sim": stat, "pairs": len(same)})
