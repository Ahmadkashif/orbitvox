"""Checks on the real models. Each one skips with the reason when its download is missing."""
import numpy as np
import pytest

from p14_codecs.bitrate import SPECS
from p14_codecs.fetch import TEST_CLEAN_DIR
from p14_codecs.link import LINKS, Link
from p14_codecs.transport import Setup, send


def need(name: str) -> None:
    from p14_codecs.fetch import model_path

    try:
        model_path(name)
    except SystemExit as missing:
        pytest.skip(str(missing))


@pytest.fixture(scope="module")
def clip():
    if not TEST_CLEAN_DIR.exists():
        pytest.skip("LibriSpeech test-clean is not downloaded")
    from p14_codecs.evalset import eval_clips

    return eval_clips(1)[0]


@pytest.mark.parametrize("name", ["mimi", "encodec", "snac"])
def test_real_codes_match_the_arithmetic(name, clip):
    need(name)
    from p14_codecs import codecs

    codes = codecs.encode(name, clip.samples())
    # SNAC pads to a multiple of its attention window, so a short clip carries some extra codes.
    tolerance = 0.12 if name == "snac" else 0.05
    assert codecs.measured_bps(name, codes, clip.seconds) == pytest.approx(SPECS[name].bps(), rel=tolerance)
    assert max(c.max() for c in codes) < SPECS[name].codebook_size


def test_mimi_link_delay_alone_changes_nothing(clip):
    need("mimi")
    x = clip.samples()[:32_000]
    clean = send(x, Setup("mimi"), LINKS["clean"], 1).samples
    assert np.array_equal(clean, send(x, Setup("mimi"), Link(rtt_ms=600), 1).samples)


def test_fewer_codebooks_is_a_prefix_of_more(clip):
    need("mimi")
    from p14_codecs import codecs

    x = clip.samples()[:32_000]
    few, many = codecs.encode("mimi", x, 4), codecs.encode("mimi", x, 32)
    assert np.array_equal(np.stack(few), np.stack(many[:4]))


def test_stored_16_bit_codes_decode_like_the_originals(clip):
    """The training corpus saves codes as int16. Sampling from the token LM crashed on them once."""
    need("mimi")
    from p14_codecs import codecs

    x = clip.samples()[:32_000]
    codes = codecs.encode("mimi", x, 4)
    small = [c.astype(np.int16) for c in codes]
    assert np.array_equal(codecs.decode("mimi", codes, len(x)), codecs.decode("mimi", small, len(x)))


def test_skipping_the_quantizer_lands_in_the_decoder_space(clip):
    need("mimi")
    import torch
    from p14_codecs.codecs import _wave, load_model, skip_mimi_quantizer
    from p14_codecs.rvq import mimi_rebuild, relative_error

    with torch.inference_mode():
        z = load_model("mimi").encoder(_wave(clip.samples()[:48_000])).latents[0].T
    errors = [relative_error(skip_mimi_quantizer(z), mimi_rebuild(z, k)) for k in (1, 8, 32)]
    assert 1.2 > errors[0] > errors[1] > errors[2] and errors[2] < 0.5


def test_mimi_outage_changes_only_what_follows(clip):
    need("mimi")
    x = clip.samples()[:48_000]
    clean, hit = (send(x, Setup("mimi"), link, 1) for link in (LINKS["clean"], Link(outage_ms=300)))
    first = int(np.argmin(hit.arrived)) * 1280           # 80 ms at 16 kHz
    assert np.allclose(clean.samples[:first - 400], hit.samples[:first - 400], atol=1e-3)
    assert np.abs(clean.samples[first:] - hit.samples[first:]).max() > 0.01


def test_our_rebuild_path_equals_mimis_own_decode(clip):
    """The latents-in, speech-out path must match Mimi's normal decode when fed Mimi's own codes."""
    need("mimi")
    import torch

    from p14_codecs.codecs import _wave, load_model

    model = load_model("mimi")
    with torch.inference_mode():
        wave = _wave(clip.samples()[:32_000])
        codes = model.encode(wave, num_quantizers=8).audio_codes
        z = model.encoder(wave).latents
        ours = model.decoder(model.quantizer.decode(model.quantizer.encode(z, 8).transpose(0, 1))).audio_values
        assert torch.allclose(ours, model.decode(codes).audio_values, atol=1e-5)


def test_mos_falls_as_noise_rises(clip):
    need("mimi")
    from p14_codecs.metrics import predicted_mos

    try:
        clean = predicted_mos(clip.samples())
    except SystemExit as missing:
        pytest.skip(str(missing))
    noise = np.random.default_rng(0).normal(0, 0.05, len(clip.samples())).astype(np.float32)
    assert 1 <= predicted_mos(clip.samples() + noise) < clean - 0.5 <= 5


def test_thread_limit_does_not_change_scores(clip):
    """PyTorch with more threads than OMP_THREAD_LIMIT returns wrong numbers. Our cap must prevent that."""
    import os
    import subprocess
    import sys

    from p14_codecs.metrics import MODEL_DIR

    if not (MODEL_DIR / "utmos-cpu.jit").exists():
        pytest.skip("the MOS model has not been used yet")
    code = ("import p14_codecs; p14_codecs.cap_threads(2)\nfrom p14_codecs.evalset import eval_clips\n"
            "from p14_codecs.metrics import predicted_mos\nprint(predicted_mos(eval_clips(1)[0].samples()))")
    env = {k: v for k, v in os.environ.items() if k != "OMP_THREAD_LIMIT"}
    free, limited = (float(subprocess.run([sys.executable, "-W", "ignore", "-c", code], env=e, check=True,
                                          capture_output=True, text=True).stdout.split()[-1])
                     for e in (env, env | {"OMP_THREAD_LIMIT": "1"}))
    assert free == pytest.approx(limited, abs=0.01)


def test_word_errors_on_known_text():
    from p14_codecs.metrics import word_errors

    assert word_errors("the cat sat down", "The cat sat.") == {"errors": 1, "insertions": 0, "words": 4}
    assert word_errors("hello there", "")["errors"] == 2


def test_eval_set_is_fixed_and_one_per_speaker(clip):
    from p14_codecs.evalset import eval_clips

    clips = eval_clips()
    assert len(clips) == 40 == len({c.speaker for c in clips})
    assert eval_clips(20) == clips[:20]
    assert all(4 <= c.seconds <= 10 for c in clips)
