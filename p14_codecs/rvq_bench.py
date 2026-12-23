"""Speech rebuilt through our quantizer, next to Mimi's own.

What it is: Mimi's encoder makes the latents, one of two quantizers turns
them into codes and back, and Mimi's decoder makes the sound.

Why it exists: it tests our quantizer with ears, not only with an error number.

Tour stop: S11.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from p14_codecs import cap_threads, pool_shape
from p14_codecs.console import heading, print_table
from p14_codecs.evalset import Clip, eval_clips
from p14_codecs.scoring import THREADS_PER_WORKER, interval, load_results, save_result, separated, summarize


@lru_cache(maxsize=1)
def our_quantizer():
    from p14_codecs.rvq import load_rvq

    return load_rvq()


@torch.inference_mode()
def rebuild(samples: np.ndarray, stages: int) -> np.ndarray:
    from p14_codecs.codecs import _speech, _wave, load_model, skip_mimi_quantizer

    model, rvq = load_model("mimi"), our_quantizer()
    latents = skip_mimi_quantizer(model.encoder(_wave(samples)).latents[0].T)
    rebuilt = rvq.decode(rvq.encode(latents, stages))
    return _speech(model.decoder(rebuilt.T[None]).audio_values, len(samples))


def score_one(job: tuple[Clip, int]) -> dict:
    from p14_codecs import metrics

    clip, stages = job
    original = clip.samples()
    heard = rebuild(original, stages)
    text = metrics.transcribe(heard)
    return {"clip": clip.clip_id, "lost": 0.0, **metrics.word_errors(clip.text, text),
            "sim": float(metrics.reference_print(clip.clip_id, original) @ metrics.voice_print(heard)),
            "mos": metrics.predicted_mos(heard)}


def run_rvq_listen(args) -> None:
    import multiprocessing as mp

    clips = eval_clips(args.clips, args.seed)
    mimi, rows = load_results("bench.json"), []
    workers, threads = pool_shape(args.workers, THREADS_PER_WORKER)
    with mp.get_context("spawn").Pool(workers, cap_threads, (threads,)) as pool:
        for stages in args.stages:
            ours = summarize(pool.map(score_one, [(c, stages) for c in clips], chunksize=2))
            save_result("rvq_listen.json", str(stages), ours)
            theirs = mimi[f"mimi x{stages}"]
            rows += [(stages, who, interval(r["wer"], 1, 100), 100 * r["wer_uncapped"][0], interval(r["sim"]), interval(r["mos"]))
                     for who, r in (("ours", ours), ("Mimi's", theirs))]
    heading("Speech rebuilt through each quantizer, mean [95% interval]")
    print_table(["stages", "quantizer", "WER %", "uncapped", "speaker similarity", "predicted MOS"], rows)
    last = max(args.stages)
    ours, theirs = load_results("rvq_listen.json")[str(last)], mimi[f"mimi x{last}"]
    print(f"MOS gap at {last} stages: {theirs['mos'][0] - ours['mos'][0]:.2f}"
          f" ({'intervals separate' if separated(ours['mos'], theirs['mos']) else 'intervals overlap'})")
