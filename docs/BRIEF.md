# Customer brief: P14 Codec and Token Lab (Orbitvox)

From `learning/research_notes/project-customer-briefs.md`, written 22 Dec 2026 around the user's pick. Page: https://claude.ai/artifact/QxpTtjo35z6ZncwyL9KsLu

**Scope:** Small add-on

**Customer:** Managed-services product managers at multi-orbit satellite operators

**Their pain:** "Voice should ride the low-latency orbit, but SD-WAN reads a handover as a link failure."

**Evidence:** Line backed by a URL · fit inferred. Vault entry `niches/satellite-operators/enterprise-backhaul-capacity/buy.md` in `~/Desktop/code/problem-discovery-index/problem-index/`.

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

## Before saying it in public

- The vault's problem is traffic steering on SD-WAN, not codecs, so this build proves only the codec half.
- Treat this as a weak pick. P17's network chaos tests would be a better home for it.
