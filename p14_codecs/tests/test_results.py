"""The spec's acceptance criteria, checked against the numbers saved in `outputs/`.

What it is: fast tests that read the JSON files behind the deck. They run no
model, so a wrong claim fails here even after a long run was made days ago.

Why it exists: thresholds that need hours of scoring cannot be rerun on every
test run. A threshold that isn't met is an xfail with the measured reason.
"""
import json

import pytest

from p14_codecs import OUTPUT_DIR
from p14_codecs.link_bench import SWEEP_LOSS_PCT, SWEEP_OUTAGE_MS, USABLE_WER

MODEST_MOS_GAP = 0.5              # our reading of the spec's "modest gap", set before scoring
MEAN = 0


def saved(name: str) -> dict:
    path = OUTPUT_DIR / name
    if not path.exists():
        pytest.skip(f"{name} is not there yet. Run: ./vl -m p14_codecs all")
    return json.loads(path.read_text())


def test_each_rvq_stage_lowers_held_out_error():
    errors = saved("rvq.json")["kmeans 2048"]["ours"]
    assert len(errors) == 8
    assert all(later < earlier for earlier, later in zip(errors, errors[1:]))


def test_mimi_column_is_in_the_same_space():
    """Caught late once: comparing in the encoder's space gave Mimi an error of 766 that grew per stage."""
    errors = saved("rvq.json")["kmeans 2048"]["mimi"]
    assert errors[0] < 1 and all(later < earlier for earlier, later in zip(errors, errors[1:]))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "Our 8-stage RVQ scores MOS 2.98 and Mimi's own 3.66, a gap of 0.68 against our 0.5 limit, though its "
    "squared error is lower. Ours was trained for that error only, and Mimi's was trained for sound."))
def test_own_rvq_is_close_to_mimi_by_ear():
    ours, theirs = saved("rvq_listen.json")["8"]["mos"], saved("bench.json")["mimi x8"]["mos"]
    assert theirs[MEAN] - ours[MEAN] <= MODEST_MOS_GAP


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "Words and voice go together in Mimi. With 1 codebook WER is 63.6% and similarity 0.62, a stranger's level. "
    "With 2, similarity is 0.87 and WER 16.9%, just over our 15% limit. With 4, WER is usable but so is the voice."))
def test_words_stay_usable_while_the_voice_is_lost():
    """[E] Some small k where WER is usable and similarity is below what one speaker scores against themselves."""
    same_speaker_low = saved("speaker_scale.json")["same speaker, two sentences"]["sim"][1]
    rows = [saved("bench.json")[f"mimi x{k}"] for k in (1, 2, 4)]
    assert any(r["wer"][MEAN] <= USABLE_WER and r["sim"][2] < same_speaker_low for r in rows)


def test_two_codebooks_restore_words_faster_than_voice():
    """What we did find: at 2 codebooks 5 words in 6 are right, and the voice is still not the speaker's."""
    two = saved("bench.json")["mimi x2"]
    assert two["wer"][1] < USABLE_WER < two["wer"][2]
    assert two["sim"][2] < saved("speaker_scale.json")["same speaker, two sentences"]["sim"][1]


def test_token_lm_beats_counting_on_every_codebook():
    lm = saved("token_lm.json")["tokens-flat4"]
    assert all(a < b for a, b in zip(lm["perplexity"], lm["unigram_perplexity"]))


def test_token_lm_sounds_more_like_speech_than_random_codes():
    rows = saved("samples.json")["tokens-flat4"]
    assert rows["our token LM"]["mos"][1] > rows["unigram codes"]["mos"][2]


@pytest.mark.parametrize("kind,xs", [("loss", SWEEP_LOSS_PCT), ("outage", (0, *SWEEP_OUTAGE_MS))])
@pytest.mark.parametrize("codec", ["opus 6 kbps", "mimi x8"])
def test_sweep_is_complete_and_uses_the_stated_limit(kind, xs, codec):
    row = saved("sweep.json")[f"{kind} | {codec}"]
    assert list(row["x"]) == list(xs) and row["limit"] == USABLE_WER and row["clips"] == 20
    assert row["points"][-1]["wer"][MEAN] > row["points"][0]["wer"][MEAN]


def test_every_table_row_uses_the_same_40_clips():
    assert {r["clips"] for r in saved("link.json").values()} == {40}
