# Orbitvox

Measures which voice codecs hold up over GEO and LEO satellite links.

P14 of a 20-build voice AI portfolio: **Codec and Token Lab**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Managed-services product managers at multi-orbit satellite operators.

**The problem, in their words** (paraphrased from research notes): "Voice should ride the low-latency orbit, but SD-WAN reads a handover as a link failure."

**Status:** @@STATUS@@

## What it measured

@@RESULTS@@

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
