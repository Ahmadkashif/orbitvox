# Customer brief: P14 Codec and Token Lab (Orbitvox)

Written 22 Dec 2026. The customer problem was picked from a research vault of real-world problems; this brief aims the build at it.

**Scope:** Small add-on

**Customer:** Managed-services product managers at multi-orbit satellite operators

**The problem, as the customer would put it** (a paraphrase from research notes, not a quote from a real person): "Voice should ride the low-latency orbit, but SD-WAN reads a handover as a link failure."

**Evidence:** Line backed by a URL · fit inferred. Research vault entry `niches/satellite-operators/enterprise-backhaul-capacity/buy.md`.

## What changes in the build

- Add a link-impairment run to the codec bench.
- Run each codec through a simulated GEO link (about 600 ms round trip, an estimate) and a LEO link with brief handover outages (length and period are flags, and the values are estimates).
- Compare Opus at 6 kbps (ffmpeg has libopus here) with Mimi at 1.1 kbps.

## The demo you show

Play the same sentence after each link, then show a table of bitrate, loss, WER and speaker similarity.

## The number that answers the pain

WER and speaker similarity against bitrate under each impairment.

## Interview line

> On a thin or flaky link, a 1.1 kbps neural codec and a 6 kbps Opus stream fail in different ways, and I measured where each one breaks.

## Limits and guardrails

- The vault's problem is traffic steering on SD-WAN, not codecs, so this build proves only the codec half.
- Treat this as a weak pick. P17's network chaos tests would be a better home for it.
