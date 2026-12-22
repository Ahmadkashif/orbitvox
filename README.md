# Orbitvox

Measures which voice codecs hold up over GEO and LEO satellite links.

P14 of a 20-build voice AI portfolio: **Codec and Token Lab**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Managed-services product managers at multi-orbit satellite operators.

**The problem, in their words** (paraphrased from research notes): "Voice should ride the low-latency orbit, but SD-WAN reads a handover as a link failure."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p14_codecs demo
./vl -m pytest p14_codecs -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p14.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.
