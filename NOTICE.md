# Third-party material

The code and docs in this repo are MIT-licensed (see `LICENSE`). Models and datasets are downloaded at build time and are never committed.

## Committed files that contain third-party material

| File | What it is | Source and licence |
|---|---|---|
| `p14_codecs/outputs/token_viewer.html` | One LibriSpeech test-clean sentence, as recorded and as decoded by Mimi, with its text, spectrogram and codes | LibriSpeech (Panayotov et al., openslr.org/12), CC BY 4.0. Mimi (Kyutai), CC BY 4.0. Changed: cut to 16 kHz mono WAV and re-coded |
| `p14_codecs/outputs/*.txt` | Short transcripts of LibriSpeech sentences | LibriSpeech, CC BY 4.0 |

No EnCodec audio is committed. EnCodec's code is MIT, but the licence of its weights is not stated on the model card, so this project treats them as non-commercial and publishes only the scores.

## Used but not committed

| Item | Licence |
|---|---|
| LibriSpeech dev-clean and test-clean | CC BY 4.0 |
| `kyutai/mimi` | CC BY 4.0 |
| `facebook/encodec_24khz` | weights: not stated, treated as non-commercial |
| `descript/dac_24khz` | MIT, from the DAC repo; the model card leaves it blank |
| `hubertsiuzdak/snac_24khz` | MIT |
| Whisper `base.en` | MIT |
| `microsoft/wavlm-base-plus-sv` | CC BY-SA 3.0, from the UniSpeech repo its card links to |
| `balacoon/utmos` (UTMOS version 1) | MIT. The device string in the TorchScript file was changed from cuda to cpu; the weights are unchanged |
| libopus 1.4 (system library) | BSD-3-Clause |
