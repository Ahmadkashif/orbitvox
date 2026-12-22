<!-- P14 spec, copied verbatim from learning/reports/Voice AI project based learning roadmap.md on 22 Dec 2026. docs/BRIEF.md overrides it where they differ. -->

### P14 · Codec and Token Lab, with a tiny speech-token LM

*Phase 3 · 14-18 h (est.) · CPU + T4 (~3-5 GPU-h), $0 · source: speech notes Project 4*

**Goal.** Make neural audio codecs concrete: measure bitrate vs quality across EnCodec, DAC, SNAC and Mimi; implement RVQ yourself; show the semantic vs acoustic split in Mimi; and train your P9 GPT on codec tokens. This is the bridge to LLM-TTS (P15) and speech-to-speech models (P19).

**Concepts, explicit.** Encoder → quantizer → decoder codecs trained with adversarial and reconstruction losses ([EnCodec](https://arxiv.org/abs/2210.13438), [DAC](https://arxiv.org/abs/2306.06546)); residual vector quantization, codebook size, frame rate and bitrate arithmetic; multi-scale tokens ([SNAC](https://github.com/hubertsiuzdak/snac)); semantic distillation into codebook 0 ([Moshi/Mimi](https://arxiv.org/abs/2410.00037)); flattening vs delay pattern ([MusicGen](https://arxiv.org/abs/2306.05284)) vs depth transformer ([RQ-Transformer](https://arxiv.org/abs/2203.01941); CSM's backbone/decoder split, [Sesame](https://www.sesame.com/research/crossing_the_uncanny_valley_of_voice)); causal/streaming codecs.

**Concepts, implicit.** Tokens per second set the LM context budget (12.5 Hz × 8 codebooks = 100 tokens/s flattened); codebook collapse and dead codes; why speaker identity lives in later codebooks; evaluating reconstructions with the same metrics you'll use for TTS (UTMOS, ASR-WER, SIM).

**Prerequisites.** P11 (SSL intuition), P13 (ECAPA SIM and the ASR-WER harness), P9 (your GPT).

**Deliverables.** (1) `codec_bench.py`: per codec and setting, compute bitrate, then on 100 LibriSpeech test-clean clips measure UTMOSv2, ASR-WER (Parakeet or Whisper) and ECAPA SIM vs the original; plot Pareto curves. (2) `rvq.py`: RVQ with k-means init and EMA updates trained on Mimi's continuous pre-quantization latents (or EnCodec's), decoded with the pretrained decoder; reconstruction error vs number of stages. (3) `semantic_vs_acoustic.ipynb`: decode Mimi with n_q = 1, 2, 4, 8, 16/32 and record what survives at each level (content vs voice), with WER and SIM curves. (4) `token_viewer` (Gradio or static HTML): waveform, spectrogram and token rows per codebook, synced with playback. (5) `tiny_token_lm/`: your GPT trained on Mimi tokens of LJSpeech (codebooks 0-3 with the delay pattern, or codebook 0 only), sampled from a 3 s prompt and decoded to audio.

**Milestones.** M1 (2 h) bitrate math by hand for each codec, checked against cited figures (Mimi about 1.1 kbps, SNAC-24k 0.98 kbps). M2 (4 h) `codec_bench`. M3 (3 h) RVQ from scratch. M4 (2 h) semantic vs acoustic. M5 (4-5 h) token LM. M6 (1 h) write-up.

**Stack.** `transformers` (`EncodecModel`, `MimiModel`: [docs](https://huggingface.co/docs/transformers/model_doc/mimi)), `descript-audio-codec`, `snac`, UTMOSv2, speechbrain, your GPT code, Gradio.

**Datasets.** LibriSpeech test-clean (eval); LJSpeech (token LM; a single speaker keeps it learnable).

**Acceptance criteria.** [S] Hand-computed bitrates match published figures within 5%: Mimi runs 24 kHz → 12.5 Hz at about 1.1 kbps with 8 codebooks of size 2048 in Moshi (one WavLM-distilled semantic VQ plus a 7-level acoustic RVQ, fully causal), and `snac_24khz` runs at 0.98 kbps with 19.8M params and coarse tokens at about 10 Hz ([Moshi summary](https://anilkeshwani.github.io/garden/Papers/Moshi-a-speech-text-foundation-model-for-real-time-dialogue); [SNAC repo](https://github.com/hubertsiuzdak/snac)). The researchers' check: 12.5 × 8 × 11 bits = 1,100 bps for Mimi, and SNAC-24k at about 12 + 23 + 47 tokens/s × 12 bits ≈ 0.98 kbps, consistent with Orpheus's 1 + 2 + 4 = 7 tokens per frame (the per-level rates and 4096-entry codebook are their reconstruction). [V/E] Each RVQ stage reduces reconstruction MSE monotonically, and your RVQ at 8 stages lands within a modest gap of Mimi's own quantizer on UTMOS. [E] The semantic vs acoustic notebook shows ASR-WER staying usable at low n_q while SIM drops (or documents the opposite with an explanation). [E] The token LM produces speech-like audio (UTMOS and per-codebook perplexity reported), and you can explain why codebook 0 is easier or harder to model than codebook 7. Note the source conflict on Mimi's codebook count (8 in Moshi, 16 in the HF prose, `num_quantizers=32` as the `MimiConfig` default; `encode(..., num_quantizers=k)` lets you choose).

**Compute and cost.** CPU for codec inference on short clips; a T4 for encoding LJSpeech and training the token LM (about 3-5 GPU-h). $0.

**Resources.** [Moshi paper](https://arxiv.org/abs/2410.00037); [Sesame CSM post](https://www.sesame.com/research/crossing_the_uncanny_valley_of_voice) (backbone predicts codebook 0 of a Mimi split-RVQ at 12.5 Hz; a smaller audio decoder predicts codebooks 1..N−1 so first audio doesn't wait for N backbone steps; the decoder trains on a random 1/16 of frames); [SNAC repo](https://github.com/hubertsiuzdak/snac); [HF Mimi docs](https://huggingface.co/docs/transformers/model_doc/mimi); [EnCodec](https://arxiv.org/abs/2210.13438) and [DAC](https://arxiv.org/abs/2306.06546) papers.

**Stretch goals.** Streaming encode/decode with Mimi's `use_streaming` and padding caches, measuring algorithmic latency (80 ms frame). A 2-level depth transformer (CSM-style) compared with the delay pattern. Text conditioning on the token LM (a micro-TTS on LJSpeech).

**Interview questions it prepares you for.** What is RVQ, and why residual rather than one big codebook? Compute Mimi's bitrate. Semantic vs acoustic tokens: why distill WavLM into codebook 0? How do you generate N codebooks per frame autoregressively (flatten, delay, depth transformer), and what does each do to latency? Why do low frame-rate codecs matter for speech LLMs? How does Orpheus produce 7 tokens per frame, and how is it streamed without clicks?
