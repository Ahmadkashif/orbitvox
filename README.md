# Orbitvox

Measures which voice codecs hold up over GEO and LEO satellite links.

P14 of the voice AI study track: **Codec and Token Lab**. Private repo.

**Customer:** Managed-services product managers at multi-orbit satellite operators.

**Their pain:** "Voice should ride the low-latency orbit, but SD-WAN reads a handover as a link failure."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p14_codecs demo
./vl -m pytest p14_codecs -q
```

`./vl` runs the shared voicelab environment on 8 of the 16 cores at low priority.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p14.html`
- `CLAUDE.md`: the rules the building agent follows.
