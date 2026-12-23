"""The token viewer: one self-contained web page for one sentence.

What it is: waveform, spectrogram and one row of token cells per Mimi
codebook, all following the playhead. Buttons switch between the original and
Mimi decoded from 1, 2 or all of the codebooks shown.

Why it exists in a voice agent: tokens are abstract until you watch them go
past while you listen. Each column is 80 ms, the rhythm of a speech model.

Tour stop: S9.
"""
from __future__ import annotations

import base64
import io
import json

import numpy as np

from p14_codecs import OUTPUT_DIR, SPEECH_RATE_HZ
from p14_codecs.audio import PEAK_LIMIT
from p14_codecs.console import kv, short_path

SPECTROGRAM_BANDS, WAVE_POINTS = 48, 900
STFT_HOP_S, STFT_WINDOW_S = 0.02, 0.032
FLOOR_DB = -70


def wav_uri(samples: np.ndarray) -> str:
    import wave

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SPEECH_RATE_HZ)
        out.writeframes((np.clip(samples, -PEAK_LIMIT, PEAK_LIMIT) * 32767).astype("<i2").tobytes())
    return "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode()


def spectrogram(samples: np.ndarray) -> list[list[int]]:
    """Mel bands by time, 0 to 255. P1 builds the from-scratch version; this uses librosa."""
    import librosa

    mel = librosa.feature.melspectrogram(y=samples, sr=SPEECH_RATE_HZ, n_mels=SPECTROGRAM_BANDS,
                                         n_fft=round(STFT_WINDOW_S * SPEECH_RATE_HZ),
                                         hop_length=round(STFT_HOP_S * SPEECH_RATE_HZ))
    level = librosa.power_to_db(mel, ref=np.max, top_db=-FLOOR_DB)
    return ((level - FLOOR_DB) / -FLOOR_DB * 255).astype(int).tolist()


def envelope(samples: np.ndarray) -> list[float]:
    return [round(float(np.abs(part).max()), 3) for part in np.array_split(samples, WAVE_POINTS)]


def viewer_data(clip, codebooks: int) -> dict:
    from p14_codecs import codecs

    samples = clip.samples()
    codes = codecs.encode("mimi", samples, codebooks)
    versions = {"original": samples}
    for k in sorted({1, 2, codebooks}):
        versions[f"{k} codebook{'s' if k > 1 else ''}"] = codecs.decode("mimi", codes[:k], len(samples))
    return {"clip": clip.clip_id, "text": clip.text, "seconds": len(samples) / SPEECH_RATE_HZ, "frame_s": 0.08,
            "codes": [c.tolist() for c in codes], "wave": envelope(samples), "mel": spectrogram(samples),
            "audio": {name: wav_uri(audio) for name, audio in versions.items()}}


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Mimi token viewer</title>
<style>body{font:15px system-ui;margin:24px auto;max-width:1100px;padding:0 16px;background:#0f172a;color:#e2e8f0}
canvas{width:100%;display:block;margin:6px 0;border-radius:6px;background:#1e293b;cursor:pointer}
button{font:inherit;margin:4px 6px 4px 0;padding:6px 12px;border-radius:6px;border:1px solid #475569;background:#1e293b;color:inherit}
button[aria-pressed=true]{background:#ea580c;border-color:#ea580c;color:#fff}small{color:#94a3b8}</style>
<h1>Mimi tokens, 80 ms at a time</h1><p id="text"></p><div id="buttons"></div><audio id="player" controls></audio>
<canvas id="wave" height="80" aria-label="waveform"></canvas><canvas id="mel" height="150" aria-label="spectrogram"></canvas>
<canvas id="codes" height="240" aria-label="token rows"></canvas><p id="now" aria-live="off"></p>
<small>Colour is only the code number, so two similar colours do not mean two similar sounds.
Audio from LibriSpeech (CC BY 4.0), coded with Mimi (CC BY 4.0).</small>
<script>const D=__DATA__;const $=id=>document.getElementById(id),player=$('player');$('text').textContent=D.text;
for(const c of ['wave','mel','codes'])$(c).width=1100;
function pick(name){const at=player.currentTime,on=!player.paused;player.src=D.audio[name];player.currentTime=at;if(on)player.play();
document.querySelectorAll('#buttons button').forEach(b=>b.setAttribute('aria-pressed',b.textContent===name))}
for(const name in D.audio){const b=document.createElement('button');b.textContent=name;b.onclick=()=>pick(name);$('buttons').append(b)}
function head(x,h,t){x.fillStyle='#fff';x.fillRect(t/D.seconds*1100,0,2,h)}
const melImage=document.createElement('canvas');melImage.width=D.mel[0].length;melImage.height=D.mel.length;
{const x=melImage.getContext('2d');D.mel.forEach((row,b)=>row.forEach((v,i)=>{x.fillStyle=`hsl(${260-v*.85},80%,${8+v*.22}%)`;x.fillRect(i,D.mel.length-1-b,1,1)}))}
function draw(){const t=player.currentTime,frame=Math.floor(t/D.frame_s);
let x=$('wave').getContext('2d');x.clearRect(0,0,1100,80);x.fillStyle='#38bdf8';const top=Math.max(...D.wave);
D.wave.forEach((v,i)=>x.fillRect(i*1100/D.wave.length,40-v/top*38,1,v/top*76));head(x,80,t);
x=$('mel').getContext('2d');x.drawImage(melImage,0,0,1100,150);head(x,150,t);
x=$('codes').getContext('2d');x.clearRect(0,0,1100,240);const h=240/D.codes.length,w=D.frame_s/D.seconds*1100;
D.codes.forEach((row,k)=>row.forEach((c,i)=>{x.fillStyle=`hsl(${c*137.5%360},65%,${i===frame?75:42}%)`;x.fillRect(i*w,k*h,w-1,h-2)}));head(x,240,t);
$('now').textContent=`frame ${frame}: `+D.codes.map(r=>r[frame]??'-').join('  ');requestAnimationFrame(draw)}
for(const id of ['wave','mel','codes'])$(id).onclick=e=>{const r=e.target.getBoundingClientRect();player.currentTime=(e.clientX-r.left)/r.width*D.seconds};
pick('original');draw()</script></html>"""


def run_viewer(args) -> None:
    from p14_codecs.evalset import eval_clips

    clip = eval_clips(args.clip + 1, args.seed)[args.clip]
    data = viewer_data(clip, args.codebooks)
    path = OUTPUT_DIR / "token_viewer.html"
    path.write_text(PAGE.replace("__DATA__", json.dumps(data)))
    kv("sentence", clip.text)
    kv("token grid", f"{len(data['codes'])} codebooks x {len(data['codes'][0])} frames of 80 ms")
    for k, row in enumerate(data["codes"][:3]):
        kv(f"codebook {k}, first 12 frames", " ".join(map(str, row[:12])))
    kv("page", short_path(path))
