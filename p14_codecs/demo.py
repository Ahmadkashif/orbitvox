"""Live demo: one sentence, two codecs, two satellite links.

    ./vl -m p14_codecs demo                       pause after each step, play audio
    ./vl -m p14_codecs demo --no-pause --no-play  print everything in one go

Why it exists in a voice agent: a table says a codec lost 5% of its words.
This lets you hear which words, and how the voice changed on the way.
"""
from __future__ import annotations

import sys

import numpy as np

from p14_codecs import CACHE_DIR, codec_bench, link_bench
from p14_codecs.audio import can_play, play, write_wav
from p14_codecs.console import kv, print_table, short_path
from p14_codecs.evalset import eval_clips
from p14_codecs.link import LINKS
from p14_codecs.metrics import normalize, transcribe, word_errors
from p14_codecs.scoring import clip_seed, interval, load_results
from p14_codecs.transport import Setup, send

DEMO_DIR = CACHE_DIR / "demo"
TOTAL_STEPS = 7
STRIP_MARKS = 130
OPUS, MIMI = link_bench.CUSTOMER_PAIR


class Stepper:
    """Prints a banner per step, plays files, waits for Enter."""

    def __init__(self, pause: bool, play_audio: bool):
        self.pause = pause and sys.stdin.isatty()
        self.play_audio = play_audio and can_play()
        self.number = 0

    def start(self, title: str, what: str) -> None:
        self.number += 1
        print("\n" + "=" * 78 + f"\n STEP {self.number} of {TOTAL_STEPS}  {title}\n" + "=" * 78 + f"\n{what}\n")

    def listen(self, label: str, name: str, samples: np.ndarray) -> None:
        path = write_wav(DEMO_DIR / f"{name}.wav", samples)
        print(f"  audio: {label}   ({short_path(path)})")
        if self.play_audio:
            play(path)

    def wait(self) -> None:
        if self.pause:
            input("\n  press Enter for the next step ")


def packet_strip(arrived, width: int = STRIP_MARKS) -> tuple[str, int]:
    """The whole clip in at most `width` marks, and how many packets each mark covers."""
    group = max(1, -(-len(arrived) // width))
    parts = [arrived[i:i + group] for i in range(0, len(arrived), group)]
    return "".join("#" if all(part) else "." for part in parts), group


def hear_both(step: Stepper, clip, link, name: str) -> None:
    """Send the sentence through each codec and say what Whisper made of it."""
    for setup in (OPUS, MIMI):
        got = send(clip.samples(), setup, link, clip_seed(clip.clip_id, 0))
        heard = transcribe(got.samples)
        errors = word_errors(clip.text, heard)
        strip, group = packet_strip(got.arrived)
        print(f"\n  {setup.label}: {setup.codec_bps / 1000:.1f} kbps of speech, {setup.on_wire_bps / 1000:.1f} on the wire")
        print(f"  one mark is {group * setup.packet_ms:g} ms ('.' means a packet was lost): {strip}")
        print(f"  heard: {normalize(heard)}")
        print(f"  {errors['errors']} wrong of {errors['words']} words, one-way delay about {got.mouth_to_ear_ms:.0f} ms")
        step.listen(f"{setup.label}, {name}", f"{name}-{setup.codec}", got.samples)


def step_original(step: Stepper, clip) -> None:
    step.start("The sentence", "A reader from LibriSpeech. Everything after this is the same sentence.")
    print(f"  text: {normalize(clip.text)}")
    kv("length", clip.seconds, "s")
    kv("uncompressed", codec_bench.codec_kbps(codec_bench.ORIGINAL), "kbps")
    step.listen("original", "original", clip.samples())
    step.wait()


def step_links(step: Stepper, clip) -> None:
    step.start("A clean link", "Opus at 6 kbps against Mimi at 1.1 kbps. Nothing is lost.")
    hear_both(step, clip, LINKS["clean"], "clean")
    step.wait()
    geo = LINKS["geo"].with_changes(loss_pct=5)
    step.start("GEO: far away, with some loss", link_bench.describe(geo) + " (estimates).\n"
               "The distance adds delay. It does not touch the sound. Only the lost packets do.")
    hear_both(step, clip, geo, "geo")
    step.wait()
    step.start("LEO: a handover mid-sentence", link_bench.describe(LINKS["leo"]) + " (estimates).\n"
               "The link is quick, then gone for a moment. Both codecs lose the same moment.")
    hear_both(step, clip, LINKS["leo"], "leo")
    step.wait()


def step_table(step: Stepper) -> None:
    step.start("The customer table", "One sentence proves little. These are saved results over 40 speakers.")
    link_bench.report()
    sweep = load_results(link_bench.SWEEP_RESULTS)
    print()
    for key, r in sweep.items():
        where = "not reached in this sweep" if r["cross"] is None else f"{r['cross']:.0f} {r['unit']}"
        kv(f"{key}: WER passes {100 * r['limit']:.0f}% at", where)
    step.wait()


def step_codebooks(step: Stepper, clip) -> None:
    step.start("Words first, voice later", "Mimi decoded from its first 1, 2 and 8 codebooks.")
    saved = load_results(codec_bench.RESULTS)
    for k in (1, 2, 8):
        got = send(clip.samples(), Setup("mimi", codebooks=k), LINKS["clean"], 0)
        step.listen(f"{k} codebook(s)", f"mimi-{k}", got.samples)
    print()
    print_table(["codebooks", "WER %", "speaker similarity"],
                [(k, interval(saved[f"mimi x{k}"]["wer"], 1, 100), interval(saved[f"mimi x{k}"]["sim"])) for k in (1, 2, 8)])
    step.wait()


def step_token_lm(step: Stepper, seed: int) -> None:
    from p09_gpt.sampling import SamplingConfig
    from p14_codecs.token_lm import continue_codes, load, to_speech
    from p14_codecs.tokens import load_utterances

    step.start("A language model that speaks", "3 seconds of a real voice, then 4 seconds our small GPT made up.\n"
               "It read 5 hours of speech, so expect the sound of talking without real words.")
    prompt = next(u for u in load_utterances("val") if u.shape[1] >= 90)[:4, :38]
    made = continue_codes(load(4), prompt, 50, SamplingConfig(0.9, top_p=0.95, seed=seed))
    kv("tokens in, tokens out", f"{prompt.size} in, {made.size} out")
    step.listen("prompt, then the model", "token-lm", to_speech(np.concatenate([prompt, made], axis=1)))
    print("\nWhat this does not prove: the customer's problem is a router that mistakes a handover for a dead link.")
    print("This build measures codecs. It does not steer traffic.")


def run_demo(args) -> None:
    clip = eval_clips(args.clip + 1, args.seed)[args.clip]
    step = Stepper(not args.no_pause, not args.no_play)
    step_original(step, clip)
    step_links(step, clip)
    step_table(step)
    step_codebooks(step, clip)
    step_token_lm(step, args.seed)
