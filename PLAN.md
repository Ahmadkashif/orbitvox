# Plan: P14 Codec and Token Lab (Orbitvox)

Status: waiting for approval. No build code is written and nothing is downloaded or installed.

"Probe" marks a number from a throwaway timing script on this machine on 22 Dec 2026, run on one thread with random weights. "Estimate" marks arithmetic or a guess. None of these go in the deck.

## a. Scope

Built from scratch:

1. **Bitrate arithmetic** for each codec: frame rate x codebooks x bits per code, checked against published figures.
2. **RVQ** (`rvq.py`): k-means start, EMA updates, dead-code replacement. Trained on Mimi's latents before quantization and decoded with Mimi's own decoder.
3. **A link simulator**: packets, random loss, outages, delay and jitter, and a playout buffer. It uses a seeded clock, no real network.
4. **A tiny speech-token LM**: the P9 GPT class on Mimi tokens.
5. **The metrics harness**: WER, speaker similarity and MOS, with bootstrap confidence intervals.

Used as libraries: Mimi, EnCodec, DAC and SNAC (pretrained), Opus, Whisper, a speaker model and a MOS model.

The customer add-on compares **Opus at 6 kbps** with **Mimi at 1.1 kbps** over a GEO and a LEO link.

### What the comparison must be honest about

- **Constant delay does not change WER.** A 600 ms round trip makes conversation slow, and the audio itself is untouched. So the GEO table has a delay column, and its WER changes only because of packet loss, which is a separate flag. The LEO link's outages do damage the audio.
- **Headers dominate at these rates.** IPv4, UDP and RTP add 40 bytes per packet. Mimi sends 11 bytes every 80 ms: 1.1 kbps of codec data, but 5.1 kbps on the wire. Opus at 6 kbps with 20 ms packets sends 15 bytes each: 22 kbps on the wire. The results show both rates. `--frames-per-packet` and `--header-bytes` are flags, because bundling saves bits and makes each lost packet hurt more.
- **Mimi has no loss concealment.** Opus does. The bench tries `--conceal repeat|silence` for Mimi and names the one used.
- **This proves the codec half only.** The customer's problem is SD-WAN reading a handover as a link failure. The deck says so on its first customer slide, and calls this a weak pick, as the brief does.

### Not built

The Gradio viewer (static HTML instead), a notebook (a CLI command and a deck slide instead), a depth transformer, text conditioning, and full UTMOSv2 (4.1 GB for five folds). P11 and P13 are not built, so WER uses Whisper and `jiwer`, and similarity uses a pretrained speaker model. The deck names the project that covers each.

## b. Files

All in `p14_codecs/`.

| File | What it holds |
|---|---|
| `__init__.py`, `console.py` | Constants, paths, tables |
| `__main__.py` | The CLI and `all` |
| `bitrate.py` | Bitrate and wire-rate arithmetic |
| `audio.py` | Load, resample, loudness match, write WAV |
| `evalset.py` | Picks the fixed evaluation clips |
| `codecs.py` | One interface over Mimi, EnCodec, DAC and SNAC: encode, decode, rate |
| `opus.py` | Opus through the system `libopus` with `ctypes`: per-packet encode, decode, built-in concealment |
| `link.py` | GEO and LEO links: delay, jitter, loss, outages, playout buffer |
| `transport.py` | Codec frames to packets and back, concealment for Mimi |
| `metrics.py` | WER, speaker similarity, MOS, bootstrap intervals, result cache |
| `codec_bench.py` | Quality against bitrate |
| `link_bench.py` | The customer table |
| `rvq.py` | RVQ from scratch |
| `semantic.py` | Mimi decoded from 1, 2, 4, 8, 16 and 32 codebooks |
| `tokens.py` | Encodes speech to a token cache, resumable |
| `token_lm.py` | Flattened and codebook-0 token streams, training, sampling, perplexity per codebook |
| `viewer.py` | Static HTML: waveform, spectrogram, token rows, playback |
| `faults.py`, `plots.py`, `demo.py` | Faults, figures, demo |
| `tests/` | See section f |

`token_lm.py` imports `GPT`, `GPTConfig`, `language_loss` and the KV cache from `p09_gpt` and changes nothing there. `p09_gpt` takes one id per position, so four codebooks are **flattened**, with a separate id range for each codebook. The delay pattern needs summed embeddings and several output heads. The build implements and tests the pattern itself, and the deck compares its latency arithmetic, but no delay-pattern model is trained.

## c. CLI and faults

Run as `./vl -m p14_codecs <subcommand>`. Every random step takes `--seed` (default 0).

| Subcommand | Flags |
|---|---|
| `demo` | `--no-pause`, `--no-play`, `--clip` |
| `fetch` | `--what`, prints size and licence first |
| `bitrate` | `--codec`, `--codebooks`, `--frame-rate`, `--bits`, `--header-bytes`, `--frames-per-packet` |
| `bench` | `--codec`, `--codebooks`, `--kbps` (Opus), `--clips 40`, `--report` |
| `link` | `--orbit geo\|leo\|clean`, `--codec`, `--rtt-ms` (600 GEO, 50 LEO), `--loss-pct`, `--jitter-ms`, `--outage-ms 300`, `--outage-period-s 15`, `--conceal`, `--fec`, `--frames-per-packet`, `--clips`, `--report` |
| `rvq` | `--stages 8`, `--codebook-size`, `--iters`, `--init kmeans\|random`, `--no-dead-code-reset` |
| `semantic` | `--codebooks 1 2 4 8 16 32` |
| `encode-corpus` | `--hours`, `--max-seconds 150` (resumes) |
| `train-lm` | `--streams flat4\|cb0`, `--steps`, `--max-minutes 20`, model size flags |
| `sample-lm` | `--prompt-seconds 3`, `--seconds`, `--temperature`, `--top-p` |
| `viewer`, `delay-pattern`, `all` | `--clip`, `--codebooks`, `--only` |

All link defaults are **estimates** and are printed as such. The 600 ms comes from the brief.

Faults, through `--inject`:

| Fault | Symptom to look for |
|---|---|
| `shuffle-codebooks` | Codebooks decoded in the wrong order: speech turns to noise |
| `sample-rate` | 16 kHz audio fed to a 24 kHz codec: fast, high voice |
| `drop-frames` | Lost Mimi frames removed instead of concealed: the audio gets shorter and drifts |
| `flat-offset` | Token LM output off by one codebook: noise, though the loss looks normal |
| `dead-codes` | RVQ without code resets: few codes used, error stops falling |

## d. Data and downloads

| Item | Size | Licence | Use |
|---|---|---|---|
| LibriSpeech test-clean | 347 MB | CC BY 4.0 | Evaluation |
| LibriSpeech dev-clean | already here, 5.4 h, 40 speakers | CC BY 4.0 | RVQ and token LM |
| `kyutai/mimi` | 385 MB | CC BY 4.0 | Main codec |
| `facebook/encodec_24khz` | 93 MB | **Weight licence not stated on the model card**; the code repo is MIT. Treated as non-commercial | Bench only |
| `descript/dac_24khz` | 299 MB | MIT, per the DAC repo. The model card leaves it blank | Bench |
| `hubertsiuzdak/snac_24khz` | 79 MB | MIT | Bench |
| Whisper `base.en` | 145 MB | MIT | WER |
| `microsoft/wavlm-base-plus-sv` | 405 MB | CC BY-SA 3.0, per the repo its card links to | Speaker similarity |
| `balacoon/utmos` | 413 MB | MIT | MOS |

Total: about **2.2 GB** of the 5 GB budget. No LJSpeech (2.7 GB): the token LM uses LibriSpeech, as assigned.

**The cached ASR and speaker models can't be used.** `faster-whisper-base.en` is an interrupted download, `faster_whisper` is not installed, and the wav2vec2, HuBERT and WavLM folders hold config files only. So Whisper `base.en` is a new download for the installed `openai-whisper`.

**Committed audio:** only clips derived from LibriSpeech through Opus, Mimi, SNAC or DAC, listed in `NOTICE.md` with their source and licence. No EnCodec audio is committed or placed in the deck.

**Evaluation set:** 40 test-clean clips of 4 to 10 s, one per speaker, picked by a fixed seed. The spec asks for 100. Every table prints a 95% bootstrap interval, because 40 clips can't separate small differences.

## e. Packages

| Package | Result of the dry run |
|---|---|
| `snac==1.2.1` | Adds `snac` and `einops==0.8.2`. Changes nothing that is installed |

Nothing else. Mimi, EnCodec and DAC are in `transformers` 5.22.2. Opus uses the system `libopus` 1.4, which loads through `ctypes` (checked). `ffmpeg` alone can't drop packets and run Opus's own concealment, so it is only a cross-check.

**UTMOS:** `balacoon/utmos` is the original UTMOS as one TorchScript file. It needs only PyTorch, and is not UTMOSv2, so scores can't be compared with v2 figures. If it fails to load on this CPU, the build reports WER and similarity and says MOS was not run.

**Speaker similarity:** `WavLMForXVector` is in `transformers`, so `speechbrain` is not needed. It is not ECAPA. The bench also prints same-speaker and different-speaker similarity on original clips, so a score has a scale.

## f. Tests against the acceptance criteria

| Criterion | Test |
|---|---|
| [S] Bitrates within 5% of published | Mimi 8 x 11 x 12.5 = 1,100 bps; SNAC near 0.98 kbps. Also checked against the token counts the real models return |
| [V] Each RVQ stage lowers MSE | Held-out latents, stages 1 to 8, strictly falling |
| [E] Our RVQ near Mimi's own at 8 stages | MOS gap printed. `xfail` with a reason if it is large |
| [E] Low codebook counts keep WER, lose similarity | Reads the saved result. If the opposite happens, the test says so and the deck explains it |
| [E] Token LM is speech-like | Beats a unigram model per codebook; perplexity and MOS reported |
| Link (brief) | Zero loss is bit-identical to no link; delay alone leaves the audio unchanged; outages hit exactly the expected packets; same seed, same losses |
| Units | RVQ encode and decode round trip, flatten and delay-pattern round trips, Opus packet sizes, WER on known strings, each fault shows its symptom |

Tests that need a download or a checkpoint skip with a clear message when it is missing.

## g. Demo, minute by minute

About 6 minutes with pauses. One LibriSpeech sentence throughout.

| Time | What happens |
|---|---|
| 0:00 | The original plays. Bitrate table: codec rate and wire rate |
| 0:45 | The same sentence through Opus 6 kbps and Mimi 1.1 kbps, clean link |
| 1:45 | GEO: both codecs with loss. The delay is printed as a timeline, since a recording can't show it |
| 2:45 | LEO: a handover outage lands mid-sentence. Both play |
| 3:45 | The customer table: bitrate, loss, WER, similarity |
| 4:30 | Mimi from 1, 2 and 8 codebooks |
| 5:15 | The token LM continues a 3 s prompt |
| 5:45 | Summary, including what this does not prove |

A single clip gives a noisy WER, so the table comes from the saved 40-clip run and says so.

## h. Deck outline

About 24 slides.

1. Title and four measured numbers
2. Watch it run, with audio
3. The customer, and what this build does not prove
4. Bitrate arithmetic (**live**: codebooks, bits, frame rate)
5. The wire rate and its headers (**live**: frames per packet)
6. Encoder, quantizer, decoder
7. RVQ (**live**: a 2-D example, stage by stage)
8. RVQ code and measured error per stage
9. Quality against bitrate for all codecs
10. Semantic and acoustic codebooks, with audio
11. Token viewer (**live**)
12. GEO: what delay does and does not do
13. LEO: outages (**live**: period, length, which packets are lost)
14. Concealment: Opus against Mimi
15. The customer table, with audio
16. Flatten, delay pattern, depth transformer (**live** latency)
17. The token LM: perplexity per codebook, samples
18. SNAC's 7 tokens per frame, and how Orpheus uses them
19. Break it
20. Code map, numbers to know, defend it, quiz, your day

## i. Compute

Probe, one thread, 6 s of audio, random weights: Mimi encode 1.1 s with all 32 codebooks and decode 1.6 s; EnCodec encode 0.6 s and decode 1.1 s. Worker 1's training was on the same cores during at least part of this.

| Command | Expected (estimates) |
|---|---|
| `bench`, one codec setting, 40 clips (about 5 min of audio) | 1 to 2.5 min, mostly Whisper and the two scorers |
| Full codec bench, about 14 settings, one command each | 20 to 30 min in total |
| `link`, one codec on one link | 1 to 2 min; about 10 commands |
| `encode-corpus`, 5.4 h at 8 codebooks | 20 to 60 min in resumable steps under 3 min |
| `rvq`, about 240,000 latents, 8 stages | 3 to 8 min; split by stage if over 3 min |
| `train-lm`, one run | under 20 min |

**Token LM size.** Mimi gives 12.5 frames/s. Four codebooks flattened is 50 tokens/s, so 5.4 h is about 970,000 tokens. P9 trained a 3.7M-parameter model at about 8,100 tokens/s here, so this data is about 2 minutes per pass. **Data is the limit, not compute**: the model will overfit, so it stays small, uses early stopping, and holds out whole speakers. It should sound like babble with a voice, not words. The deck says that, and cites published full-scale results as not reproduced here.

Results are cached per clip and setting, so a stopped run resumes. Encoding, training and scoring follow the quiet-window rules. Latency is not a headline number here, so I expect to need a window only for LM training and RVQ.

## j. Risks and questions

Risks:

1. **Whisper may invent or repair words** in damaged audio. Decoding is fixed (temperature 0, no conditioning on earlier text), and insertions are reported separately.
2. **40 clips give wide intervals.** The deck claims a difference only where intervals support it.
3. **Mimi's codec state.** Mimi is causal, so a lost frame can disturb later ones. That is a real effect, and the bench measures it.
4. **Our RVQ quantizes the 512-dimension latent in one chain**, while Mimi splits it into one semantic and one acoustic branch. The comparison states this.
5. **The MOS model may fail to load on CPU.** The fallback is in section e.

Questions:

1. May I install `snac==1.2.1` (with `einops`) into the shared environment?
2. Are the 2.2 GB of downloads approved, including Whisper `base.en` to replace the broken cache?
3. Are 40 clips acceptable instead of 100?
4. The GEO link has no loss figure in the brief. I plan 0, 1 and 5% random loss, labelled as estimates. LEO defaults to a 300 ms outage every 15 s, also an estimate. For short clips, one outage is placed inside each clip, so the table shows damage per handover, not average damage per hour. Is that right?
5. Is flattening enough, with the delay pattern implemented and tested but not trained?
6. EnCodec's weight licence is unclear. Keep it in the bench as numbers only, or drop it?

## k. Build order

1. **M1.** Skeleton, `fetch`, bitrate arithmetic, evaluation set.
2. **M2.** Codec interface, Opus, metrics, `bench`.
3. **M3.** Link simulator, packets, concealment, the customer table. This comes early because the brief wins.
4. **M4.** RVQ.
5. **M5.** Semantic and acoustic split, token viewer.
6. **M6.** Token cache, token LM, samples.
7. **M7.** Faults, demo, saved outputs, full tests.
8. **M8.** Deck, README, `NOTICE.md`, push, PR.
