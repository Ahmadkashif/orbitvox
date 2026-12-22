"""Residual vector quantization from scratch, trained on Mimi's latents.

What it is: a stack of codebooks. The first picks the nearest entry to a
latent, the next picks the nearest entry to what is left, and so on. Each
codebook starts with k-means, then learns by moving averages (EMA), and
entries nobody uses are moved to real data.

Why it exists in a voice agent: this is how every codec here turns sound into
tokens. It explains why dropping the last codebooks lowers quality gently.

Difference from Mimi: Mimi runs one semantic codebook beside a separate
acoustic chain and adds the two. Ours is one plain chain on the same latents.

Tour stops: S10, S11.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from p14_codecs import cap_threads, CHECKPOINT_DIR, DEFAULT_SEED
from p14_codecs.console import heading, kv, print_table

CHUNK = 16_384                # rows per distance table, to bound memory
KMEANS_SAMPLE = 40_000
KMEANS_ITERS = 8


@dataclass
class RVQConfig:
    stages: int = 8
    codebook_size: int = 2048
    iters: int = 60                 # EMA steps per stage
    batch: int = 16_384
    decay: float = 0.9              # how much of the old average each EMA step keeps
    init: str = "kmeans"            # or "random"
    dead_code_reset: bool = True
    seed: int = DEFAULT_SEED


def nearest(x: torch.Tensor, book: torch.Tensor) -> torch.Tensor:
    """[S10] Index of the closest codebook entry for each row, by squared distance."""
    book_sq = (book ** 2).sum(1)
    # |x-c|^2 = |x|^2 - 2xc + |c|^2, and |x|^2 is the same for every entry, so skip it.
    return torch.cat([(book_sq - 2 * part @ book.T).argmin(1) for part in x.split(CHUNK)])


def cluster_sums(x: torch.Tensor, ids: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    sums = torch.zeros(size, x.shape[1]).index_add_(0, ids, x)
    return sums, torch.bincount(ids, minlength=size).float()


def pick_rows(x: torch.Tensor, count: int, rng: torch.Generator) -> torch.Tensor:
    return x[torch.randint(0, len(x), (count,), generator=rng)]


def kmeans(x: torch.Tensor, size: int, rng: torch.Generator, iters: int = KMEANS_ITERS) -> torch.Tensor:
    """[S10] Plain k-means: assign every row, move each entry to the mean of its rows, repeat."""
    sample = x[torch.randperm(len(x), generator=rng)[:KMEANS_SAMPLE]]
    book = sample[torch.randperm(len(sample), generator=rng)[:size]].clone()
    if len(book) < size:
        book = torch.cat([book, pick_rows(sample, size - len(book), rng)])
    for _ in range(iters):
        sums, counts = cluster_sums(sample, nearest(sample, book), size)
        used = counts > 0
        book[used] = sums[used] / counts[used, None]
        book[~used] = pick_rows(sample, int((~used).sum()), rng)
    return book


@torch.inference_mode()
def fit_stage(residual: torch.Tensor, cfg: RVQConfig, rng: torch.Generator) -> torch.Tensor:
    if cfg.init == "kmeans":
        book = kmeans(residual, cfg.codebook_size, rng)
    else:
        book = torch.randn(cfg.codebook_size, residual.shape[1], generator=rng) * residual.std()
    counts = torch.ones(cfg.codebook_size)
    sums = book.clone()
    for _ in range(cfg.iters):
        batch = pick_rows(residual, cfg.batch, rng)
        new_sums, new_counts = cluster_sums(batch, nearest(batch, book), cfg.codebook_size)
        # [S11] EMA: each entry drifts toward the average of the rows that chose it.
        sums = cfg.decay * sums + (1 - cfg.decay) * new_sums
        counts = cfg.decay * counts + (1 - cfg.decay) * new_counts
        if cfg.dead_code_reset:
            dead = counts < 0.1
            sums[dead], counts[dead] = pick_rows(batch, int(dead.sum()), rng), 1.0
        book = sums / counts.clamp(min=1e-5)[:, None]
    return book


@dataclass
class RVQ:
    books: list[torch.Tensor] = field(default_factory=list)

    @torch.inference_mode()
    def encode(self, x: torch.Tensor, stages: int | None = None) -> torch.Tensor:
        """[S11] (N, D) latents to (stages, N) codes. Each stage works on what the last one left."""
        residual, codes = x.clone(), []
        for book in self.books[:stages]:
            ids = nearest(residual, book)
            residual -= book[ids]
            codes.append(ids)
        return torch.stack(codes)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        return sum(book[ids] for book, ids in zip(self.books, codes))


@torch.inference_mode()
def fit(x: torch.Tensor, cfg: RVQConfig, log=lambda *_: None) -> RVQ:
    rng = torch.Generator().manual_seed(cfg.seed)
    residual, model = x.clone(), RVQ()
    for stage in range(cfg.stages):
        book = fit_stage(residual, cfg, rng)
        ids = nearest(residual, book)
        residual -= book[ids]
        model.books.append(book)
        log(stage + 1, float((residual ** 2).mean()), len(ids.unique()))
    return model


def relative_error(x: torch.Tensor, rebuilt: torch.Tensor) -> float:
    """Squared error as a share of the variance: 1.0 means no better than the average latent."""
    return float(((x - rebuilt) ** 2).mean() / ((x - x.mean(0)) ** 2).mean())


def toy_latents(rows: int, seed: int, dims: int = 16, true_dims: int = 3) -> torch.Tensor:
    """Fast stand-in for real latents: off-centre, and spread along a few directions only."""
    rng = torch.Generator().manual_seed(seed)
    directions = torch.randn(true_dims, dims, generator=rng)
    return 2.0 + torch.randn(rows, true_dims, generator=rng) @ directions + 0.05 * torch.randn(rows, dims, generator=rng)


def checkpoint_name(cfg: RVQConfig) -> str:
    flags = f"{cfg.init}{'' if cfg.dead_code_reset else '-nodead'}"
    return f"rvq-{cfg.stages}x{cfg.codebook_size}-{flags}-s{cfg.seed}.pt"


def load_rvq(cfg: RVQConfig = RVQConfig()) -> RVQ:
    path = CHECKPOINT_DIR / checkpoint_name(cfg)
    if not path.exists():
        raise SystemExit("Our quantizer is not trained. Run: ./vl -m p14_codecs rvq")
    return RVQ(list(torch.load(path)))


@torch.inference_mode()
def mimi_rebuild(x: torch.Tensor, stages: int) -> torch.Tensor:
    """Encoder latents in, the decoder's input out."""
    from p14_codecs.codecs import load_model

    quantizer = load_model("mimi").quantizer
    return quantizer.decode(quantizer.encode(x.T[None], stages).transpose(0, 1))[0].T


def run_rvq(args) -> None:
    from p14_codecs.codecs import skip_mimi_quantizer
    from p14_codecs.scoring import save_result
    from p14_codecs.tokens import load_latents

    cfg = RVQConfig(args.stages, args.codebook_size, args.iters, init=args.init,
                    dead_code_reset=not args.no_dead_code_reset, seed=args.seed)
    cap_threads(args.threads)
    encoded = [torch.from_numpy(load_latents(split)).float() for split in ("train", "val")]
    train, held = (skip_mimi_quantizer(z) for z in encoded)
    kv("training latents", f"{len(train):,} of {train.shape[1]} numbers each")
    kv("held-out latents", f"{len(held):,} from speakers never trained on")
    used = []
    model = fit(train, cfg, lambda stage, mse, codes: used.append(codes))
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    torch.save(torch.stack(model.books), CHECKPOINT_DIR / checkpoint_name(cfg))
    codes, rows = model.encode(held), []
    for k in range(1, cfg.stages + 1):
        ours = relative_error(held, model.decode(codes[:k]))
        theirs = relative_error(held, mimi_rebuild(encoded[1], k))
        rows.append((k, k * 12.5 * np.log2(cfg.codebook_size) / 1000, ours, theirs, used[k - 1]))
    heading("Error left on held-out latents (1.00 = nothing explained)")
    print_table(["stages", "kbps", "ours", "Mimi's quantizer", "our codes in use"], rows)
    print("Mimi's quantizer was trained for how speech sounds, not for this error, so a lower number is not a win.")
    save_result("rvq.json", f"{cfg.init}{' no-reset' if args.no_dead_code_reset else ''} {cfg.codebook_size}",
                {"ours": [r[2] for r in rows], "mimi": [r[3] for r in rows], "used": used})
