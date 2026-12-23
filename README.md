# Orbitvox

Measures which voice codecs hold up over GEO and LEO satellite links.

P14 of a 20-build voice AI portfolio: **Codec and Token Lab**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Managed-services product managers at multi-orbit satellite operators.

**The problem, in their words** (paraphrased from research notes): "Voice should ride the low-latency orbit, but SD-WAN reads a handover as a link failure."

**Status:** built. 55 tests pass and 2 are expected failures, each with its measured reason.

## What it measured

Clean link, 40 clips. WER is the word error rate of Whisper on the decoded audio, similarity is the speaker score, MOS is a predicted quality score.

| Codec | kbps | WER % | Similarity | MOS |
|---|---|---|---|---|
| Original audio | | 3.5 | 1.00 | 4.14 |
| Mimi, 8 codebooks | 1.1 | 7.3 | 0.98 | 3.66 |
| Mimi, 2 codebooks | 0.28 | 16.9 | 0.87 | 2.41 |
| Opus | 6 | 9.0 | 0.96 | 1.91 |
| Opus | 24 | 3.8 | 1.00 | 4.05 |

After a simulated link, WER % with its 95% interval:

| Link (my estimates) | Opus 6 kbps | Mimi 1.1 kbps |
|---|---|---|
| GEO, 5% loss | 9.3 [6.6, 12.1] | 16.0 [12.4, 20.5] |
| LEO, 300 ms outage | 15.7 [12.7, 18.7] | 25.4 [19.0, 33.2] |

- **Loss breaks Mimi first.** I set 15% WER as the limit for usable speech. Mimi crosses it at 4.7% loss and Opus at 18.2% (20 clips).
- **Outages are less clear.** Mimi crosses at 188 ms and Opus at 276 ms, but the intervals overlap at every length I tried.
- **They fail differently.** Opus sounds poor before any loss and then fades. Mimi keeps sounding clean (MOS above 3.2) while it gets words wrong.
- **Fill the gap with silence, not a repeat, and Mimi looks better on LEO:** 18.7 [13.6, 25.3]. That interval overlaps both rows above, so I don't call it a win.

Two of the spec's targets were missed, and both are expected failures in the tests:

- **My own quantizer** scores a MOS of 2.98 at 8 stages, against 3.66 for Mimi's. My limit was a gap of 0.5, and it is 0.68. Its squared error is lower than Mimi's, which shows that squared error is not sound quality.
- **Words without the voice.** I expected Mimi's first codebook to keep the words. It loses both: 63.6% WER and a similarity of 0.62.

The small language model trained on Mimi codes beats random codes on MOS (1.42 against 1.28). Real speech through the same codes scores 3.30, so it babbles.

How to read it:

- Every number is an average over clips, with a 95% interval from resampling clips. I claim a difference only when two intervals don't touch.
- The spec asked for 100 clips. This run uses 40, one per speaker, and 20 for the break-point sweeps.
- Loss, outage, jitter and delay values are my estimates. They are not measurements of any operator's network.
- After a gap, Whisper sometimes loops ("Okay. Okay. Okay."). A clip's errors are capped at its word count, for every codec. I added that rule after the first LEO run showed the problem. The uncapped WER is printed beside it.
- Whisper may have seen LibriSpeech in training. Compare rows, and don't read the WER as an absolute.

## Run it

From this folder:

```
./vl -m p14_codecs fetch           # about 2.2 GB, prints size and licence first
./vl -m p14_codecs demo            # the same sentence after each link, then the table
./vl -m pytest p14_codecs -q
```

More things to try:

```
./vl -m p14_codecs link --orbit leo --outage-ms 800 --clips 5
./vl -m p14_codecs sweep --kind loss --codec both
./vl -m p14_codecs break --inject shuffle-codebooks
./vl -m p14_codecs all --only link_geo_5     # rebuild one saved output
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`. The token language model imports its GPT from P9 ([firsttoken](https://github.com/Ahmadkashif/firsttoken)), so put that repo's `p09_gpt` folder on the Python path. Opus runs through the system's `libopus`.

Don't set `OMP_THREAD_LIMIT` below PyTorch's thread count. The scorers then return wrong numbers without an error. The package lowers its own thread count when it sees the variable.

## What it does not show

- No satellite link and no operator network was tested. The link is a simulator.
- SNAC runs on the clean link only.
- It does not time the codecs. The one timing it prints is training time, measured on 8 logical CPUs that share physical cores with other work.
- The token language model trained on a CPU with a few hours of speech. It shows the mechanism, not what the method can reach.
- One edited download: the device string in the UTMOS TorchScript file was changed from cuda to cpu; the weights are unchanged.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p14.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

## Git

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.
