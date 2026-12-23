"""The customer table: Opus 6 kbps against Mimi 1.1 kbps over GEO and LEO links.

What it is: scores clips after a simulated link, then sweeps loss and outage
length until each codec breaks.

Why it exists in a voice agent: a satellite operator wants to know which codec
to carry on a thin or flaky link, and where each one stops being usable.

Tour stops: S6, S7, S8, S10.
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np

from p14_codecs.console import heading, kv, print_table
from p14_codecs.evalset import eval_clips
from p14_codecs.link import LINKS, Link
from p14_codecs.scoring import cap_note, interval, load_results, save_result, score, summarize
from p14_codecs.transport import Setup

RESULTS, SWEEP_RESULTS = "link.json", "sweep.json"
USABLE_WER = 0.15          # chosen before any link was scored: about one word in seven wrong
SWEEP_LOSS_PCT = (0, 1, 2, 5, 10, 20)
SWEEP_OUTAGE_MS = (100, 300, 600, 1000)
CUSTOMER_PAIR = (Setup("opus", kbps=6.0), Setup("mimi", codebooks=8))


def link_from_args(args) -> Link:
    return LINKS[args.orbit].with_changes(rtt_ms=args.rtt_ms, jitter_ms=args.jitter_ms, loss_pct=args.loss_pct,
                                          loss_model=args.loss_model, outage_ms=args.outage_ms,
                                          outage_period_s=args.outage_period_s, playout_ms=args.playout_ms)


def setup_from_args(args) -> Setup:
    return Setup(args.codec, args.kbps, args.codebooks, args.frames_per_packet, args.conceal, args.fec,
                 args.header_bytes)


def describe(link: Link) -> str:
    parts = [f"{link.rtt_ms:g} ms round trip", f"{link.loss_pct:g}% {link.loss_model} loss",
             f"{link.jitter_ms:g} ms jitter"]
    if link.outage_ms:
        every = f"every {link.outage_period_s:g} s" if link.outage_period_s else "once per clip"
        parts.append(f"{link.outage_ms:g} ms outage {every}")
    return ", ".join(parts)


def variant(setup: Setup) -> str:
    extras = [f"{setup.frames_per_packet} frames/packet"] if setup.frames_per_packet > 1 else []
    if setup.codec != "opus" and setup.conceal != "repeat":
        extras.append(f"conceal {setup.conceal}")
    if setup.fec:
        extras.append("FEC")
    return ", ".join([setup.label, *extras])


def run_link(args) -> None:
    if args.report:
        report()
        return
    link = link_from_args(args)
    setups = list(CUSTOMER_PAIR) if args.codec == "both" else [setup_from_args(args)]
    heading(f"{link.name}: {describe(link)} (estimates)")
    clips = eval_clips(args.clips, args.seed)
    for setup, rows in zip(setups, score(clips, [(s, link) for s in setups], args.seed, args.workers)):
        result = summarize(rows) | {"link": asdict(link), "setup": asdict(setup), "variant": variant(setup),
                                    "codec_kbps": setup.codec_bps / 1000, "wire_kbps": setup.on_wire_bps / 1000,
                                    "mouth_to_ear_ms": setup.packet_ms + link.rtt_ms / 2 + link.playout_ms}
        save_result(RESULTS, f"{describe(link)} | {variant(setup)}", result)
        kv(variant(setup), f"lost {100 * result['lost']:.1f}%  WER {interval(result['wer'], 1, 100)} %  "
                           f"similarity {interval(result['sim'])}  MOS {interval(result['mos'])}{cap_note(result)}")


def link_name(link: dict) -> str:
    if link["outage_ms"]:
        return f"{link['name']}, {link['outage_ms']:g} ms outage"
    return f"{link['name']}, {link['loss_pct']:g}% loss" + (" in bursts" if link["loss_model"] == "burst" else "")


def report() -> None:
    results = list(load_results(RESULTS).values())
    results.sort(key=lambda r: (r["link"]["name"], r["link"]["loss_pct"], r["link"]["loss_model"],
                                r["setup"]["codec"], r["variant"]))
    heading("The customer table, mean [95% interval]")
    print_table(["link", "codec", "codec kbps", "wire kbps", "lost %", "WER %", "uncapped", "speaker similarity",
                 "MOS", "one-way delay ms"],
                [(link_name(r["link"]), r["variant"], r["codec_kbps"], r["wire_kbps"], 100 * r["lost"],
                  interval(r["wer"], 1, 100), 100 * r["wer_uncapped"][0], interval(r["sim"]), interval(r["mos"]), round(r["mouth_to_ear_ms"]))
                 for r in results])
    print("Loss, jitter, outage and playout values are estimates, not measurements of any operator's network.")
    print("Wire kbps adds 40 bytes of IPv4, UDP and RTP headers to every packet.")


# --- where does each codec break? --------------------------------------------------------------

def sweep_links(kind: str) -> list[tuple[float, Link]]:
    clean = LINKS["clean"]
    if kind == "loss":
        return [(pct, clean.with_changes(name="sweep", loss_pct=pct)) for pct in SWEEP_LOSS_PCT]
    return [(0, clean)] + [(ms, clean.with_changes(name="sweep", outage_ms=ms)) for ms in SWEEP_OUTAGE_MS]


def crossing(xs: list[float], wers: list[float], limit: float) -> float | None:
    """[S10] First impairment where the WER line passes the limit, by straight-line interpolation."""
    for (x0, y0), (x1, y1) in zip(zip(xs, wers), zip(xs[1:], wers[1:])):
        if y0 <= limit < y1:
            return float(x0 + (limit - y0) * (x1 - x0) / (y1 - y0))
    return None


def run_sweep(args) -> None:
    clips = eval_clips(args.clips, args.seed)
    unit = {"loss": "% loss", "outage": "ms outage"}[args.kind]
    points = sweep_links(args.kind)
    setups = [s for s in CUSTOMER_PAIR if args.codec in ("both", s.codec)]
    scored = score(clips, [(s, link) for s in setups for _, link in points], args.seed, args.workers)
    heading(f"Break point: WER against {unit}, {len(clips)} clips, mean [95% interval]")
    kv("usable means WER at or below", 100 * USABLE_WER, "% (our choice, set before scoring)")
    for i, setup in enumerate(setups):
        results = [summarize(rows) for rows in scored[i * len(points):(i + 1) * len(points)]]
        print_table([unit, "lost %", f"{setup.label} WER %", "uncapped", "speaker similarity", "MOS"],
                    [(x, 100 * r["lost"], interval(r["wer"], 1, 100), 100 * r["wer_uncapped"][0], interval(r["sim"]), interval(r["mos"]))
                     for (x, _), r in zip(points, results)])
        cross = crossing([x for x, _ in points], [r["wer"][0] for r in results], USABLE_WER)
        # The interval's upper edge crosses first: past that point we can no longer promise "usable".
        safe = crossing([x for x, _ in points], [r["wer"][2] for r in results], USABLE_WER)
        kv(f"{setup.label}: average passes the limit at", "not reached" if cross is None else f"{cross:.1f} {unit}")
        kv(f"{setup.label}: interval first touches the limit at", "not reached" if safe is None else f"{safe:.1f} {unit}")
        save_result(SWEEP_RESULTS, f"{args.kind} | {setup.label}", {
            "x": [x for x, _ in points], "unit": unit, "cross": cross, "safe": safe, "limit": USABLE_WER,
            "clips": len(clips), "points": results})


def timeline(link: Link, setup: Setup, seconds: float, seed: int) -> str:
    """A strip of packets: '#' arrived, '.' lost."""
    from p14_codecs.link import deliver

    send_ms = np.arange(int(seconds * 1000 / setup.packet_ms)) * setup.packet_ms
    arrived, _ = deliver(send_ms, link, seconds * 1000, seed)
    return "".join("#" if ok else "." for ok in arrived)
