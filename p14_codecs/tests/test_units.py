"""Fast checks that need no download: arithmetic, link, packets, patterns, RVQ and Opus."""
import numpy as np
import pytest
import torch

from p14_codecs import opus
from p14_codecs.bitrate import SPECS, codec_bps, wire_bps
from p14_codecs.link import LINKS, Link, deliver, loss_mask, mouth_to_ear_ms
from p14_codecs.link_bench import crossing
from p14_codecs.patterns import delay, flatten, step_costs, undelay, unflatten
from p14_codecs.rvq import RVQConfig, fit, nearest, toy_latents
from p14_codecs.scoring import clip_seed, job_key, separated, summarize
from p14_codecs.transport import Setup, conceal_codes, frame_flags, send

RATE = 16_000


def tone_speech(seconds: float = 2.0) -> np.ndarray:
    """A buzzy, wobbling tone. Enough for Opus to treat as voice."""
    t = np.arange(int(seconds * RATE)) / RATE
    buzz = sum(np.sin(2 * np.pi * 120 * h * t) / h for h in range(1, 12))
    return (0.1 * buzz * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


# --- [S] hand-computed bitrates within 5% of published ---

@pytest.mark.parametrize("name", list(SPECS))
def test_bitrate_matches_published(name):
    assert SPECS[name].bps() == pytest.approx(SPECS[name].published_bps, rel=0.05)


def test_mimi_and_snac_by_hand():
    assert codec_bps(12.5, 8, 11) == 1100
    rates = SPECS["snac"].frame_rates_hz
    assert [round(r) for r in rates] == [12, 23, 47]
    assert sum(r / rates[0] for r in rates) == 7        # the 1 + 2 + 4 tokens Orpheus uses per frame


def test_headers_dominate_at_low_rates():
    assert wire_bps(1100, 80) == 5100
    assert wire_bps(6000, 20) == 22_000
    assert wire_bps(6000, 60) < wire_bps(6000, 20)
    assert wire_bps(1100, 80, header_bytes=0) == 1100


# --- link ---

def test_delay_and_jitter_inside_the_buffer_lose_nothing():
    times = np.arange(400) * 20.0
    ok, arrive = deliver(times, Link(rtt_ms=600, jitter_ms=5), 8000, seed=1)
    assert ok.all()
    assert (arrive >= times + 300).all()


def test_late_packets_count_as_lost():
    ok, _ = deliver(np.arange(400) * 20.0, Link(jitter_ms=80, playout_ms=60), 8000, seed=1)
    assert not ok.all()


def test_outage_hits_one_block_of_the_right_length():
    times = np.arange(400) * 20.0
    ok, _ = deliver(times, Link(outage_ms=300), 8000, seed=3)
    lost = np.flatnonzero(~ok)
    assert len(lost) == 15 and (np.diff(lost) == 1).all()


def test_both_codecs_meet_the_same_outage():
    link = Link(outage_ms=400)
    spans = []
    for packet_ms in (20.0, 80.0):
        times = np.arange(int(8000 / packet_ms)) * packet_ms
        lost = times[~deliver(times, link, 8000, seed=5)[0]]
        spans.append((lost[0], lost[-1] + packet_ms))
    assert abs(spans[0][0] - spans[1][0]) <= 80 and abs(spans[0][1] - spans[1][1]) <= 80


@pytest.mark.parametrize("model", ["random", "burst"])
def test_loss_rate_is_what_was_asked(model):
    mask = loss_mask(200_000, 5, model, np.random.default_rng(0))
    assert mask.mean() == pytest.approx(0.05, abs=0.005)


def test_burst_losses_come_in_runs():
    def mean_run(model):
        mask = loss_mask(200_000, 5, model, np.random.default_rng(0)).astype(int)
        return mask.sum() / (np.diff(mask) == 1).sum()
    assert mean_run("burst") > 3 > 1.2 > mean_run("random")


def test_same_seed_same_losses():
    link, times = Link(loss_pct=10), np.arange(300) * 20.0
    assert (deliver(times, link, 6000, 7)[0] == deliver(times, link, 6000, 7)[0]).all()
    assert (deliver(times, link, 6000, 7)[0] != deliver(times, link, 6000, 8)[0]).any()


def test_mouth_to_ear_adds_up():
    assert mouth_to_ear_ms(LINKS["geo"], 80) == 80 + 300 + 100


# --- packets and concealment ---

def test_bundled_packet_takes_all_its_frames():
    assert frame_flags(np.array([True, False, True]), 8, 3).tolist() == [1, 1, 1, 0, 0, 0, 1, 1]


def test_conceal_modes():
    codes, ok = [np.array([5, 6, 7, 8])], np.array([False, True, False, True])
    assert conceal_codes(codes, ok, "repeat")[0].tolist() == [6, 6, 6, 8]
    assert conceal_codes(codes, ok, "drop")[0].tolist() == [6, 8]


# --- Opus ---

def test_opus_packets_have_the_exact_size():
    packets, _ = opus.encode(tone_speech(), 6)
    assert {len(p) for p in packets} == {15}
    assert opus.packets_bps(packets) == 6000


def test_opus_round_trip_is_aligned_and_right_length():
    x = tone_speech()
    packets, lookahead = opus.encode(x, 24)
    y = opus.decode(packets, lookahead, len(x))
    assert len(y) == len(x)
    # Opus's voice mode filters out low rumble, which bends the waveform, so check timing, not exact shape.
    lags = range(-60, 61)                       # under half a period of the 120 Hz buzz
    match = [float(x[4000:28_000] @ y[4000 + lag:28_000 + lag]) for lag in lags]
    assert abs(lags[int(np.argmax(match))]) <= 16          # within 1 ms


def test_delay_alone_leaves_the_audio_unchanged():
    x, setup = tone_speech(), Setup("opus")
    clean = send(x, setup, LINKS["clean"], 1).samples
    far = send(x, setup, Link(rtt_ms=600), 1).samples
    assert (clean == far).all()


def test_opus_conceals_a_lost_packet():
    x, setup = tone_speech(), Setup("opus", kbps=24)
    got = send(x, setup, Link(outage_ms=60), 1)
    assert (~got.arrived).sum() == 3
    assert np.abs(got.samples).max() < 1.5 and np.isfinite(got.samples).all()


# --- token patterns ---

def test_patterns_round_trip():
    codes = np.random.default_rng(0).integers(0, 2048, (4, 30))
    assert (unflatten(flatten(codes), 4) == codes).all()
    assert (undelay(delay(codes)) == codes).all()
    assert delay(codes).shape == (4, 33)


def test_flatten_gives_each_codebook_its_own_ids():
    assert flatten(np.array([[1, 2], [3, 4]])).tolist() == [1, 2051, 2, 2052]


def test_step_costs():
    costs = {name: rest for name, *rest in step_costs(4)}
    assert costs["flatten"][0] == 50 and costs["delay pattern"] == [12.5, 0.0, 3]


# --- RVQ on toy data ---

def test_nearest_matches_brute_force():
    x, book = torch.randn(200, 8), torch.randn(32, 8)
    assert (nearest(x, book) == torch.cdist(x, book).argmin(1)).all()


def test_rvq_error_falls_at_every_stage_and_round_trips():
    x, errors = toy_latents(6000, 0), []
    model = fit(x[:5000], RVQConfig(4, 64, 20, 2048))
    held = x[5000:]
    codes = model.encode(held)
    for k in range(1, 5):
        errors.append(float(((held - model.decode(codes[:k])) ** 2).mean()))
    assert errors == sorted(errors, reverse=True) and len(set(errors)) == 4
    assert (model.encode(held, 2) == codes[:2]).all()


def test_dead_codes_fault_shows():
    log = {}
    for init, reset in (("kmeans", True), ("random", False)):
        rows = []
        fit(toy_latents(6000, 0), RVQConfig(2, 128, 30, 2048, init=init, dead_code_reset=reset), lambda *r: rows.append(r))
        log[init] = rows
    assert log["random"][0][2] < log["kmeans"][0][2] and log["random"][-1][1] > log["kmeans"][-1][1]


# --- scoring helpers ---

def test_crossing_interpolates():
    assert crossing([0, 10], [0.05, 0.25], 0.15) == pytest.approx(5)
    assert crossing([0, 10], [0.05, 0.10], 0.15) is None


def test_summary_pools_words_and_intervals_hold_the_mean():
    rows = [{"words": 10, "errors": e, "insertions": 0, "sim": 0.9, "mos": 3.0, "lost": 0.0} for e in (0, 1, 2, 5)]
    wer, low, high = summarize(rows)["wer"]
    assert wer == pytest.approx(0.2) and low < wer < high
    assert separated((1, 0.9, 1.1), (2, 1.9, 2.1)) and not separated((1, 0, 2), (2, 1, 3))


def test_looping_clip_is_capped_and_reported():
    rows = [{"errors": 184, "insertions": 180, "words": 20, "sim": 1.0, "mos": 4.0, "lost": 0.0},
            {"errors": 2, "insertions": 0, "words": 20, "sim": 1.0, "mos": 4.0, "lost": 0.0}]
    result = summarize(rows)
    assert result["wer"][0] == pytest.approx(22 / 40)
    assert result["wer_uncapped"][0] == pytest.approx(186 / 40)
    assert result["capped_clips"] == 1


def test_score_cache_key_tracks_what_changes_the_audio():
    base, geo = Setup("mimi"), LINKS["geo"]
    assert job_key(base, geo, 0) == job_key(base, geo.with_changes(rtt_ms=50), 0)
    assert job_key(base, geo, 0) != job_key(base, geo.with_changes(loss_pct=5), 0)
    assert job_key(base, geo, 0) != job_key(base, geo, 1)
    assert clip_seed("a", 0) != clip_seed("b", 0)


def test_packet_strip_shows_a_loss_late_in_the_clip():
    """The demo once printed only the first 200 packets and hid the LEO outage."""
    from p14_codecs.demo import packet_strip

    arrived = [True] * 500
    arrived[430:445] = [False] * 15
    strip, group = packet_strip(arrived)
    assert group == 4 and len(strip) == 125
    assert strip.index(".") == 107 and strip.count(".") == 5
