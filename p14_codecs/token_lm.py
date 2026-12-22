"""The P9 GPT, reading and writing speech tokens instead of text.

What it is: Mimi codes from LibriSpeech become one long row of ids. The same
GPT class that learned support text learns to continue it. Then 3 seconds of
a real voice go in, new tokens come out, and Mimi turns them into sound.

Why it exists in a voice agent: this is the core of a speech language model,
at a tiny scale. It has 5.4 hours of data, so expect babble with a voice, not words.

Tour stops: S12, S14.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from p09_gpt.model import GPT, GPTConfig
from p09_gpt.sampling import Sampler, SamplingConfig
from p09_gpt.train import TrainConfig, make_optimizer, train_step
from p14_codecs import cap_threads, CHECKPOINT_DIR, DEFAULT_SEED, SPEECH_RATE_HZ, codecs
from p14_codecs.audio import write_wav
from p14_codecs.console import heading, kv, print_table
from p14_codecs.patterns import CODEBOOK_SIZE, FRAME_RATE_HZ, flatten, unflatten
from p14_codecs.tokens import load_utterances

EVAL_TOKENS_QUICK, EVAL_BATCH = 40_000, 16
PATIENCE = 3                      # stop after this many checks with no better score
SMOOTHING = 0.5                   # for the unigram baseline
SAMPLES = 8


def model_name(books: int) -> str:
    return "tokens-cb0" if books == 1 else f"tokens-flat{books}"


def vocabulary(books: int) -> int:
    return books * CODEBOOK_SIZE + 1          # the last id marks the start of a recording


def token_row(split: str, books: int) -> np.ndarray:
    """[S12] Every recording in a split as one row: start mark, then its flattened codes."""
    start = np.array([books * CODEBOOK_SIZE])
    return np.concatenate([part for codes in load_utterances(split) for part in (start, flatten(codes[:books]))])


@torch.inference_mode()
def loss_per_codebook(model: GPT, ids: np.ndarray, books: int) -> np.ndarray:
    """Average surprise in nats for each codebook, over windows that do not overlap."""
    context = model.cfg.context
    count = (len(ids) - 1) // context
    x = torch.from_numpy(ids[:count * context]).view(count, context)
    y = torch.from_numpy(ids[1:count * context + 1]).view(count, context)
    total, seen = torch.zeros(books + 1), torch.zeros(books + 1)
    for bx, by in zip(x.split(EVAL_BATCH), y.split(EVAL_BATCH)):
        nll = torch.nn.functional.cross_entropy(model(bx).flatten(0, 1), by.flatten(), reduction="none")
        book = by.flatten() // CODEBOOK_SIZE
        total.index_add_(0, book, nll)
        seen.index_add_(0, book, torch.ones_like(nll))
    return (total / seen.clamp(min=1))[:books].numpy()


def unigram_loss(train: np.ndarray, held: np.ndarray, books: int) -> np.ndarray:
    """The baseline that only knows how common each code is."""
    out = []
    for k in range(books):
        counts = np.bincount(train[train // CODEBOOK_SIZE == k] - k * CODEBOOK_SIZE, minlength=CODEBOOK_SIZE)
        log_p = np.log((counts + SMOOTHING) / (counts.sum() + SMOOTHING * CODEBOOK_SIZE))
        out.append(-log_p[held[held // CODEBOOK_SIZE == k] - k * CODEBOOK_SIZE].mean())
    return np.array(out)


def run_train_lm(args) -> None:
    books = args.codebooks or 4
    cap_threads(args.threads)
    torch.manual_seed(args.seed)
    train_ids, held = token_row("train", books), token_row("val", books)
    cfg = GPTConfig(vocab_size=vocabulary(books), context=args.context, layers=args.layers, heads=args.heads,
                    d_model=args.d_model)
    plan = TrainConfig(steps=args.steps, batch=args.batch, lr=args.lr, seed=args.seed, max_minutes=args.max_minutes)
    model = GPT(cfg)
    kv("training tokens", f"{len(train_ids):,}")
    kv("held-out tokens", f"{len(held):,} from speakers never trained on")
    kv("model", f"{model.parameter_count() / 1e6:.2f} M parameters, {cfg.context / books / FRAME_RATE_HZ:.1f} s of context")
    best, curve, minutes = fit(model, torch.from_numpy(train_ids), held, books, plan, args.eval_every)
    model.load_state_dict(best)
    ours, baseline = loss_per_codebook(model, held, books), unigram_loss(train_ids, held, books)
    record = {"codebooks": books, "minutes": minutes, "curve": curve, "parameters": model.parameter_count(),
              "perplexity": np.exp(ours).tolist(), "unigram_perplexity": np.exp(baseline).tolist(),
              "train_tokens": len(train_ids)}
    save(model, books, record)
    heading("Perplexity on held-out speakers (2048 = pure guessing, lower is better)")
    print_table(["codebook", "our GPT", "unigram baseline"],
                [(k, float(np.exp(a)), float(np.exp(b))) for k, (a, b) in enumerate(zip(ours, baseline))])
    kv("training time", minutes, "min on 8 logical CPUs that share physical cores with other work")


def fit(model: GPT, ids: torch.Tensor, held: np.ndarray, books: int, plan: TrainConfig, eval_every: int):
    """Trains until the held-out score stops improving, and returns the best weights seen."""
    optimizer, rng = make_optimizer(model, plan), torch.Generator().manual_seed(plan.seed)
    began, curve, best, best_loss, stale = time.perf_counter(), [], None, math.inf, 0
    for step in range(plan.steps):
        loss, _ = train_step(model, optimizer, ids, model.cfg.context, step, plan, rng)
        minutes = (time.perf_counter() - began) / 60
        last = step + 1 == plan.steps or minutes > plan.max_minutes
        if (step + 1) % eval_every and not last:
            continue
        score = float(loss_per_codebook(model, held[:EVAL_TOKENS_QUICK], books).mean())
        curve.append([step + 1, loss, score])
        print(f"step {step + 1:5d}  training loss {loss:.3f}  held-out loss {score:.3f}  {minutes:.1f} min", flush=True)
        if score < best_loss:
            best, best_loss, stale = {k: v.clone() for k, v in model.state_dict().items()}, score, 0
        else:
            stale += 1
        if last or stale >= PATIENCE:
            break
    return best, curve, minutes


def save(model: GPT, books: int, record: dict) -> None:
    from p14_codecs.scoring import save_result

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    torch.save({"config": model.cfg.__dict__, "weights": model.state_dict()}, CHECKPOINT_DIR / f"{model_name(books)}.pt")
    save_result("token_lm.json", model_name(books), record)


def load(books: int) -> GPT:
    path = CHECKPOINT_DIR / f"{model_name(books)}.pt"
    if not path.exists():
        raise SystemExit(f"{path.name} is missing. Run: ./vl -m p14_codecs train-lm --codebooks {books}")
    stored = torch.load(path)
    model = GPT(GPTConfig(**stored["config"]))
    model.load_state_dict(stored["weights"])
    return model.eval()


@torch.inference_mode()
def continue_codes(model: GPT, prompt: np.ndarray, frames: int, sampling: SamplingConfig) -> np.ndarray:
    """[S14] (K, T) prompt codes in, `frames` new frames out. Only the codebook whose turn it is may be picked."""
    books = prompt.shape[0]
    ids = np.concatenate([[books * CODEBOOK_SIZE], flatten(prompt)])
    wanted = min(frames * books, model.cfg.context - len(ids))
    sampler, cache, made = Sampler(sampling), model.new_cache(), []
    logits = model(torch.from_numpy(ids)[None], cache, last_only=True)[0, -1]
    for i in range(wanted):
        low = (i % books) * CODEBOOK_SIZE
        token = low + sampler.pick(logits[low:low + CODEBOOK_SIZE])
        made.append(token)
        if i + 1 < wanted:
            logits = model(torch.tensor([[token]]), cache, last_only=True)[0, -1]
    return unflatten(np.array(made), books)


def unigram_codes(books: int, frames: int, rng: np.random.Generator) -> np.ndarray:
    """Codes drawn by how common they are, with no memory: the floor for 'speech-like'."""
    pool = np.concatenate([u[:books] for u in load_utterances("val")], axis=1)
    return np.stack([rng.choice(pool[k], frames) for k in range(books)])


def to_speech(codes: np.ndarray) -> np.ndarray:
    return codecs.decode("mimi", list(codes), round(codes.shape[1] / FRAME_RATE_HZ * SPEECH_RATE_HZ))


def run_sample_lm(args) -> None:
    from p14_codecs import CACHE_DIR
    from p14_codecs.metrics import bootstrap, predicted_mos, transcribe, voice_print
    from p14_codecs.scoring import interval, save_result

    books = args.codebooks or 4
    model, rng = load(books), np.random.default_rng(args.seed)
    prompt_frames, frames = (round(s * FRAME_RATE_HZ) for s in (args.prompt_seconds, args.seconds))
    pool = [u for u in load_utterances("val") if u.shape[1] >= prompt_frames + frames]
    chosen = [pool[i][:books] for i in rng.choice(len(pool), args.samples, replace=False)]
    scores: dict[str, list] = {"real speech through Mimi": [], "our token LM": [], "unigram codes": []}
    for n, codes in enumerate(chosen):
        prompt = codes[:, :prompt_frames]
        sampling = SamplingConfig(args.temperature, top_p=args.top_p, seed=args.seed + n)
        made = {"real speech through Mimi": codes[:, prompt_frames:prompt_frames + frames],
                "our token LM": continue_codes(model, prompt, frames, sampling),
                "unigram codes": unigram_codes(books, frames, rng)}
        voice = voice_print(to_speech(prompt))
        for name, new in made.items():
            if args.inject == "flat-offset" and name == "our token LM":
                new = np.roll(new, 1, axis=0)             # every code lands in its neighbour's codebook
            joined = to_speech(np.concatenate([prompt, new], axis=1))
            tail = joined[round(args.prompt_seconds * SPEECH_RATE_HZ):]
            scores[name].append((predicted_mos(tail), float(voice @ voice_print(tail)), len(transcribe(tail).split())))
            write_wav(CACHE_DIR / "samples" / f"{model_name(books)}-{n}-{name.split()[0]}.wav", joined)
    heading(f"{args.samples} continuations of a {args.prompt_seconds:g} s prompt, {books} codebook(s), mean [95% interval]")
    rows = {name: [bootstrap(column) for column in zip(*values)] for name, values in scores.items()}
    print_table(["source", "predicted MOS", "similarity to the prompt voice", "words Whisper hears"],
                [(name, interval(m), interval(s), interval(w, 1)) for name, (m, s, w) in rows.items()])
    if args.inject == "none":
        save_result("samples.json", model_name(books), {name: {"mos": m, "sim": s} for name, (m, s, _) in rows.items()})
