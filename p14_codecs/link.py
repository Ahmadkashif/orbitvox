"""A satellite link: which packets arrive, and when.

What it is: a seeded simulator with fixed delay, random jitter, random or
bursty loss, and handover outages. A playout buffer turns "too late" into "lost".

Why it exists in a voice agent: the customer sells links, not codecs. A GEO
link is slow but steady. A LEO link is quick but drops out when it hands over
from one satellite to the next. Those hurt a call in different ways.

Every default here is an estimate for a bench, not a measurement of any
operator's network. Tour stops: S6, S7.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

MEAN_BURST_PACKETS = 4.0      # for the burst model: the average length of a run of losses


@dataclass(frozen=True)
class Link:
    name: str = "clean"
    rtt_ms: float = 0.0
    jitter_ms: float = 0.0              # standard deviation, one way
    loss_pct: float = 0.0
    loss_model: str = "random"          # or "burst"
    outage_ms: float = 0.0
    outage_period_s: float = 0.0        # 0 means a single outage placed inside the clip
    playout_ms: float = 100.0           # how long the receiver waits for a late packet

    def with_changes(self, **changes) -> "Link":
        return replace(self, **{k: v for k, v in changes.items() if v is not None})


# Estimates. The 600 ms GEO round trip comes from the project brief.
LINKS = {
    "clean": Link(),
    "geo": Link("geo", rtt_ms=600, jitter_ms=5, loss_pct=1),
    "leo": Link("leo", rtt_ms=50, jitter_ms=10, outage_ms=300),
}


def loss_mask(count: int, pct: float, model: str, rng: np.random.Generator) -> np.ndarray:
    """[S6] True where a packet is lost. Both models lose the same share on average."""
    rate = pct / 100
    draws = rng.random(count)
    if model == "random" or rate in (0.0, 1.0):
        return draws < rate
    leave_bad = 1 / MEAN_BURST_PACKETS                  # two states: good and bad
    enter_bad = rate * leave_bad / (1 - rate)
    lost, bad = np.zeros(count, dtype=bool), rng.random() < rate
    for i in range(count):
        lost[i] = bad
        bad = draws[i] >= leave_bad if bad else draws[i] < enter_bad
    return lost


def outage_windows(link: Link, total_ms: float, rng: np.random.Generator) -> list[tuple[float, float]]:
    """[S7] Start and end of each handover, in ms of sending time."""
    if link.outage_ms <= 0:
        return []
    if link.outage_period_s <= 0:
        # One outage per clip, kept off the edges, so the table shows the damage of one handover.
        slack = max(0.0, total_ms - link.outage_ms)
        start = slack * rng.uniform(0.2, 0.8)
        return [(start, start + link.outage_ms)]
    period_ms = link.outage_period_s * 1000
    starts = np.arange(rng.uniform(0, period_ms), total_ms, period_ms)
    return [(s, s + link.outage_ms) for s in starts]


def deliver(send_ms: np.ndarray, link: Link, total_ms: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """[S6] For each packet: did it make it in time, and when did it arrive.

    Loss, outage and jitter use separate random streams, so turning one knob
    does not move the others.
    """
    loss_rng, outage_rng, jitter_rng = (np.random.default_rng([seed, k]) for k in range(3))
    lost = loss_mask(len(send_ms), link.loss_pct, link.loss_model, loss_rng)
    for start, end in outage_windows(link, total_ms, outage_rng):
        lost |= (send_ms >= start) & (send_ms < end)
    jitter = np.abs(jitter_rng.normal(0, link.jitter_ms, len(send_ms))) if link.jitter_ms else np.zeros(len(send_ms))
    arrive_ms = send_ms + link.rtt_ms / 2 + jitter
    late = jitter > link.playout_ms
    return ~(lost | late), arrive_ms


def mouth_to_ear_ms(link: Link, packet_ms: float) -> float:
    """[S6] One-way delay: fill a packet, cross the link, wait in the playout buffer."""
    return packet_ms + link.rtt_ms / 2 + link.playout_ms
