"""Command line for the Codec and Token Lab. Every experiment in the deck is a flag here.

Run `./vl -m p14_codecs --help`. `demo` is the guided tour and `all` rebuilds
every saved output.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import os
import shlex
import sys

from p14_codecs import DEFAULT_SEED, OUTPUT_DIR, cap_threads
from p14_codecs.bitrate import IP_UDP_RTP_HEADER_BYTES
from p14_codecs.evalset import EVAL_CLIPS, SWEEP_CLIPS
from p14_codecs.faults import FAULTS
from p14_codecs.scoring import WORKERS

NEURAL = ("mimi", "encodec", "dac", "snac")
# subcommand -> (module, function). Modules load on use, so `bitrate` does not wait for PyTorch models.
TRAIN_THREADS = 4          # cores 0-7 share physical cores with other work, so 8 threads wait on each other
HANDLERS = {
    "fetch": ("fetch", "run_fetch"), "bitrate": ("bitrate", "run_bitrate"), "bench": ("codec_bench", "run_bench"),
    "semantic": ("codec_bench", "run_semantic"), "speaker-scale": ("codec_bench", "run_speaker_scale"),
    "link": ("link_bench", "run_link"), "sweep": ("link_bench", "run_sweep"),
    "encode-corpus": ("tokens", "run_encode_corpus"), "rvq": ("rvq", "run_rvq"),
    "rvq-listen": ("rvq_bench", "run_rvq_listen"), "delay-pattern": ("patterns", "run_delay_pattern"),
    "train-lm": ("token_lm", "run_train_lm"), "sample-lm": ("token_lm", "run_sample_lm"),
    "viewer": ("viewer", "run_viewer"), "break": ("faults", "run_break"), "plots": ("plots", "run_plots"),
    "demo": ("demo", "run_demo"),
}


def add_scoring(parser: argparse.ArgumentParser, clips: int = EVAL_CLIPS) -> None:
    parser.add_argument("--clips", type=int, default=clips, help="how many test-clean sentences to score")
    parser.add_argument("--workers", type=int, default=WORKERS, help="scoring processes")


def add_link(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--orbit", choices=("clean", "geo", "leo"), default="geo")
    parser.add_argument("--rtt-ms", type=float)
    parser.add_argument("--loss-pct", type=float)
    parser.add_argument("--loss-model", choices=("random", "burst"))
    parser.add_argument("--jitter-ms", type=float)
    parser.add_argument("--outage-ms", type=float)
    parser.add_argument("--outage-period-s", type=float, help="0 places one outage inside each clip")
    parser.add_argument("--playout-ms", type=float, help="how long the receiver waits for a late packet")
    parser.add_argument("--conceal", choices=("repeat", "silence", "drop"), default="repeat",
                        help="what to do with a lost neural-codec frame")
    parser.add_argument("--fec", action="store_true", help="Opus in-band error correction")
    parser.add_argument("--kbps", type=float, default=6.0, help="Opus bitrate")
    add_packets(parser)


def add_packets(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--frames-per-packet", type=int, default=1)
    parser.add_argument("--header-bytes", type=int, default=IP_UDP_RTP_HEADER_BYTES)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="p14_codecs", description="Codec and Token Lab (Orbitvox)")
    subs = parser.add_subparsers(dest="command", required=True)

    def command(name: str, text: str) -> argparse.ArgumentParser:
        sub = subs.add_parser(name, help=text)
        sub.add_argument("--seed", type=int, default=DEFAULT_SEED)
        return sub

    sub = command("fetch", "show sizes and licences, then download")
    sub.add_argument("--what", nargs="*")
    sub.add_argument("--list", action="store_true", help="only print the table")
    sub = command("bitrate", "codec rate and wire rate arithmetic")
    sub.add_argument("--codec", choices=NEURAL)
    sub.add_argument("--codebooks", type=int)
    sub.add_argument("--frame-rate", type=float, help="work out a made-up codec instead")
    sub.add_argument("--bits", type=int, default=11)
    add_packets(sub)
    sub = command("bench", "score one codec on a clean link")
    sub.add_argument("--codec", choices=("original", "opus", *NEURAL), default="mimi")
    sub.add_argument("--codebooks", type=int, nargs="*")
    sub.add_argument("--kbps", type=float, nargs="*", help="Opus bitrates")
    sub.add_argument("--report", action="store_true", help="print the saved table")
    add_scoring(sub)
    sub = command("semantic", "Mimi from its first k codebooks")
    sub.add_argument("--codebooks", type=int, nargs="*")
    add_scoring(sub)
    add_scoring(command("speaker-scale", "same-speaker and different-speaker similarity"))
    sub = command("link", "score a codec over a satellite link")
    sub.add_argument("--codec", choices=("both", "opus", "mimi", "encodec", "dac"), default="both")
    sub.add_argument("--codebooks", type=int)
    sub.add_argument("--report", action="store_true", help="print the customer table")
    add_link(sub)
    add_scoring(sub)
    sub = command("sweep", "find where each codec breaks")
    sub.add_argument("--kind", choices=("loss", "outage"), default="loss")
    sub.add_argument("--codec", choices=("both", "opus", "mimi"), default="both")
    add_scoring(sub, SWEEP_CLIPS)
    sub = command("encode-corpus", "dev-clean to Mimi latents and codes, resumable")
    sub.add_argument("--max-seconds", type=float, default=150)
    sub.add_argument("--workers", type=int, default=4)
    sub = command("rvq", "train our own residual quantizer")
    sub.add_argument("--stages", type=int, default=8)
    sub.add_argument("--codebook-size", type=int, default=2048)
    sub.add_argument("--iters", type=int, default=60)
    sub.add_argument("--init", choices=("kmeans", "random"), default="kmeans")
    sub.add_argument("--no-dead-code-reset", action="store_true")
    sub.add_argument("--threads", type=int, default=TRAIN_THREADS)
    sub = command("rvq-listen", "score speech rebuilt through our quantizer and Mimi's")
    sub.add_argument("--stages", type=int, nargs="*", default=[1, 2, 4, 8])
    add_scoring(sub)
    command("delay-pattern", "show the delay pattern and its cost").add_argument("--codebooks", type=int, default=4)
    sub = command("train-lm", "train the P9 GPT on speech tokens")
    sub.add_argument("--codebooks", type=int, default=4, help="1, 4 or 8 codebooks, flattened")
    sub.add_argument("--steps", type=int, default=1050)
    sub.add_argument("--max-minutes", type=float, default=18)
    sub.add_argument("--eval-every", type=int, default=100)
    sub.add_argument("--context", type=int, default=400)
    sub.add_argument("--layers", type=int, default=4)
    sub.add_argument("--heads", type=int, default=4)
    sub.add_argument("--d-model", type=int, default=256)
    sub.add_argument("--batch", type=int, default=8)
    sub.add_argument("--lr", type=float, default=1e-3)
    sub.add_argument("--threads", type=int, default=TRAIN_THREADS, help="4 ran 2.5 times faster than 8 here")
    sub = command("sample-lm", "continue a held-out voice")
    sub.add_argument("--codebooks", type=int, default=4)
    sub.add_argument("--prompt-seconds", type=float, default=3)
    sub.add_argument("--seconds", type=float, default=4)
    sub.add_argument("--samples", type=int, default=8)
    sub.add_argument("--temperature", type=float, default=0.9)
    sub.add_argument("--top-p", type=float, default=0.95)
    sub.add_argument("--inject", choices=("none", "flat-offset"), default="none")
    sub = command("viewer", "write the token viewer page")
    sub.add_argument("--clip", type=int, default=0)
    sub.add_argument("--codebooks", type=int, default=8)
    sub = command("break", "inject a fault and hear or see it")
    sub.add_argument("--inject", choices=FAULTS, required=True)
    sub.add_argument("--clip", type=int, default=0)
    sub.add_argument("--no-play", action="store_true")
    command("plots", "draw every figure from the saved results")
    sub = command("demo", "the guided tour, with audio")
    sub.add_argument("--clip", type=int, default=0)
    sub.add_argument("--no-pause", action="store_true")
    sub.add_argument("--no-play", action="store_true")
    sub = command("all", "rerun every saved output")
    sub.add_argument("--only", nargs="*", help="name prefixes, for example: link sweep")
    return parser


ALL_RUNS = [
    ("bitrate", "bitrate"),
    ("bitrate_custom", "bitrate --frame-rate 12.5 --codebooks 8 --bits 11"),
    ("delay_pattern", "delay-pattern"),
    ("speaker_scale", "speaker-scale"),
    ("bench_original", "bench --codec original"),
    ("bench_opus_low", "bench --codec opus --kbps 6 8"),
    ("bench_opus_high", "bench --codec opus --kbps 12 24"),
    ("bench_mimi_low", "bench --codec mimi --codebooks 1 2"),
    ("bench_mimi_mid", "bench --codec mimi --codebooks 4 8"),
    ("bench_mimi_high", "bench --codec mimi --codebooks 16 32"),
    ("bench_encodec_low", "bench --codec encodec --codebooks 2 4"),
    ("bench_encodec_8", "bench --codec encodec --codebooks 8"),
    ("bench_dac_low", "bench --codec dac --codebooks 2 4"),
    ("bench_dac_high", "bench --codec dac --codebooks 8 32"),
    ("bench_snac", "bench --codec snac"),
    ("semantic", "semantic"),
    ("bench_report", "bench --report"),
    ("link_clean", "link --orbit clean"),
    ("link_geo_0", "link --orbit geo --loss-pct 0"),
    ("link_geo_1", "link --orbit geo --loss-pct 1"),
    ("link_geo_5", "link --orbit geo --loss-pct 5"),
    ("link_geo_5_burst", "link --orbit geo --loss-pct 5 --loss-model burst"),
    ("link_leo", "link --orbit leo"),
    ("link_leo_silence", "link --orbit leo --codec mimi --conceal silence"),
    ("link_geo_5_bundled", "link --orbit geo --loss-pct 5 --codec opus --frames-per-packet 3"),
    ("link_report", "link --report"),
    ("sweep_loss_opus", "sweep --kind loss --codec opus"),
    ("sweep_loss_mimi", "sweep --kind loss --codec mimi"),
    ("sweep_outage_opus", "sweep --kind outage --codec opus"),
    ("sweep_outage_mimi", "sweep --kind outage --codec mimi"),
    ("rvq", "rvq"),
    ("rvq_random", "rvq --init random --no-dead-code-reset"),
    ("rvq_listen_low", "rvq-listen --stages 1 2"),
    ("rvq_listen_high", "rvq-listen --stages 4 8"),
    ("train_lm_flat4", "train-lm --codebooks 4"),
    ("train_lm_cb0", "train-lm --codebooks 1"),
    ("train_lm_flat8", "train-lm --codebooks 8 --context 500"),
    ("sample_lm", "sample-lm --codebooks 4"),
    ("viewer", "viewer"),
    *((f"break_{name.replace('-', '_')}", f"break --inject {name} --no-play") for name in FAULTS),
    ("plots", "plots"),
    ("demo", "demo --no-pause --no-play"),
]


class Tee:
    """Writes to the screen and to a file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def chosen_runs(only: list[str] | None) -> list[tuple[str, str]]:
    """An exact name picks one run. Anything else is a prefix."""
    names = {name for name, _ in ALL_RUNS}
    return [(name, line) for name, line in ALL_RUNS
            if not only or any(name == o or (o not in names and name.startswith(o)) for o in only)]


def run_all(only: list[str] | None) -> None:
    for name, line in chosen_runs(only):
        argv = shlex.split(line)
        with open(OUTPUT_DIR / f"{name}.txt", "w") as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
            print(f"$ ./vl -m p14_codecs {line}")
            main(argv)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if "OMP_THREAD_LIMIT" in os.environ:
        cap_threads(int(os.environ["OMP_THREAD_LIMIT"]))      # see cap_threads: a mismatch corrupts results
    if args.command == "all":
        run_all(args.only)
        return 0
    module, function = HANDLERS[args.command]
    getattr(importlib.import_module(f"p14_codecs.{module}"), function)(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
