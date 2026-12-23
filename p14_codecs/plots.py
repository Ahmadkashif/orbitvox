"""Every figure in the deck, drawn from the saved results.

Why it exists: a plot is only as honest as its data, so nothing here computes
a score. It reads the JSON files the other commands wrote.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from p14_codecs import OUTPUT_DIR
from p14_codecs.console import kv, short_path
from p14_codecs.scoring import load_results

BLUE, ORANGE, GREEN, PURPLE, GREY = "#2563eb", "#ea580c", "#059669", "#7c3aed", "#6b7280"
CODEC_COLORS = {"opus": BLUE, "mimi": ORANGE, "encodec": GREEN, "dac": PURPLE, "snac": "#db2777"}
METRIC_NAMES = {"wer": "WER, %", "sim": "speaker similarity", "mos": "predicted MOS (UTMOS v1)"}


def new_figure(cols: int, width: float = 11.0, height: float = 3.6):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e5e7eb", "grid.linewidth": 0.6, "axes.axisbelow": True})
    return plt.subplots(1, cols, figsize=(width, height), layout="constrained")


def save(fig, name: str) -> Path:
    path = OUTPUT_DIR / name
    fig.savefig(path, dpi=140)
    plt.close(fig)
    kv("plot", short_path(path))
    return path


def line_with_bars(axis, xs, stats, metric: str, color: str, label: str) -> None:
    scale = 100 if metric == "wer" else 1
    mean, low, high = (([s[i] * scale for s in stats]) for i in range(3))
    axis.errorbar(xs, mean, yerr=[[m - l for m, l in zip(mean, low)], [h - m for m, h in zip(mean, high)]],
                  fmt="o-", color=color, label=label, markersize=4, capsize=2, linewidth=1.4)


def plot_rate_quality() -> None:
    results = load_results("bench.json")
    fig, axes = new_figure(3)
    for axis, metric in zip(axes, METRIC_NAMES):
        for codec, color in CODEC_COLORS.items():
            rows = sorted((r for r in results.values() if r["codec"] == codec), key=lambda r: r["kbps"])
            if rows:
                line_with_bars(axis, [r["kbps"] for r in rows], [r[metric] for r in rows], metric, color, codec)
        original = results["original"][metric][0] * (100 if metric == "wer" else 1)
        axis.axhline(original, color=GREY, linestyle="--", linewidth=1, label="original")
        axis.set(xscale="log", xlabel="codec rate, kbps (log scale)", ylabel=METRIC_NAMES[metric])
        axis.set_xticks([0.15, 0.5, 1, 3, 6, 12, 24], ["0.15", "0.5", "1", "3", "6", "12", "24"])
        axis.minorticks_off()
    axes[0].legend(frameon=False)
    save(fig, "rate_quality.png")


def plot_semantic() -> None:
    results = load_results("bench.json")
    rows = sorted((r for r in results.values() if r["codec"] == "mimi"), key=lambda r: r["codebooks"])
    fig, axes = new_figure(3, height=3.2)
    for axis, metric in zip(axes, METRIC_NAMES):
        line_with_bars(axis, range(len(rows)), [r[metric] for r in rows], metric, ORANGE, "mimi")
        axis.set_xticks(range(len(rows)), [r["codebooks"] for r in rows])
        axis.set(xlabel="codebooks kept", ylabel=METRIC_NAMES[metric])
    save(fig, "semantic.png")


def plot_sweep() -> None:
    results = load_results("sweep.json")
    fig, axes = new_figure(2, 10.0)
    for axis, kind in zip(axes, ("loss", "outage")):
        for label, color, shift, side in (("opus 6 kbps", BLUE, (6, -14), "left"), ("mimi x8", ORANGE, (-6, 6), "right")):
            r = results[f"{kind} | {label}"]
            line_with_bars(axis, r["x"], [p["wer"] for p in r["points"]], "wer", color, label)
            if r["cross"] is not None:
                axis.plot(r["cross"], 100 * r["limit"], "D", color=color, markersize=7, markeredgecolor="white")
                axis.annotate(f"{r['cross']:.0f} {r['unit'].split()[0]}", (r["cross"], 100 * r["limit"]),
                              xytext=shift, ha=side, textcoords="offset points", color=color)
        axis.axhline(100 * r["limit"], color=GREY, linestyle="--", linewidth=1, label="usable limit (our choice)")
        axis.set(xlabel={"loss": "random packet loss, %", "outage": "one outage per clip, ms"}[kind], ylabel="WER, %")
        axis.legend(frameon=False, loc="upper left")
    save(fig, "sweep.png")


def plot_rvq() -> None:
    results = load_results("rvq.json")
    fig, (left, right) = new_figure(2, 9.5)
    ours, broken = results["kmeans 2048"], results["random no-reset 2048"]
    stages = range(1, len(ours["ours"]) + 1)
    left.plot(stages, ours["ours"], "o-", color=ORANGE, label="ours")
    left.plot(stages, ours["mimi"], "o-", color=BLUE, label="Mimi's quantizer")
    left.plot(stages, broken["ours"], "o--", color=GREY, label="ours, random start, no resets")
    left.set(xlabel="stages", ylabel="error left (1 = nothing explained)", ylim=(0, None))
    right.plot(stages, ours["used"], "o-", color=ORANGE, label="k-means start + resets")
    right.plot(stages, broken["used"], "o--", color=GREY, label="random start, no resets")
    right.set(xlabel="stage", ylabel="codes in use, of 2048", ylim=(0, 2150))
    left.legend(frameon=False)
    right.legend(frameon=False)
    save(fig, "rvq.png")


def plot_token_lm() -> None:
    results = load_results("token_lm.json")
    fig, (left, right) = new_figure(2, 9.5)
    names = {"tokens-cb0": ("codebook 0 only", BLUE), "tokens-flat4": ("4 codebooks, flattened", ORANGE),
             "tokens-flat8": ("8 codebooks, flattened", GREEN)}
    for name, (label, color) in names.items():
        if name not in results:
            continue
        r = results[name]
        left.plot([c[0] for c in r["curve"]], [c[2] for c in r["curve"]], "o-", color=color, label=label, markersize=3)
        right.plot(range(r["codebooks"]), r["perplexity"], "o-", color=color, label=label)
        right.plot(range(r["codebooks"]), r["unigram_perplexity"], "x:", color=color, alpha=0.6)
    left.set(xlabel="training step", ylabel="held-out loss, nats per token")
    right.set(xlabel="codebook", ylabel="held-out perplexity (x = unigram)", ylim=(0, None))
    left.legend(frameon=False)
    save(fig, "token_lm.png")


def run_plots(args) -> None:
    for draw in (plot_rate_quality, plot_semantic, plot_sweep, plot_rvq, plot_token_lm):
        draw()
