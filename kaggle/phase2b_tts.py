"""Optional operator-started rendering of the kit's fictional prompts with stock voices."""

import base64
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen
import wave
from xml.sax.saxutils import escape

import phase2b as ev
from phase2b_custom import csv_index
from phase2b_kit import plan
import sada_runtime as rt

VOICES = {"validation-engine-A": ("Azure Speech", "ar-EG-SalmaNeural"),
          "test-engine-A": ("Azure Speech", "ar-EG-ShakirNeural"),
          "validation-engine-B": ("Google Cloud Standard", "ar-XA-Standard-B"),
          "test-engine-B": ("Google Cloud Standard", "ar-XA-Standard-D")}


def synthesize(engine, voice, text, secret):
    if engine == "Azure Speech":
        region = secret("SADA_AZURE_REGION")
        if not re.fullmatch("[a-z0-9]+", region):
            raise ValueError("Invalid Azure Speech resource region.")
        url = f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1"
        data = (f'<speak version="1.0" xml:lang="ar-EG"><voice name="{voice}">{escape(text)}</voice></speak>').encode()
        headers = {"Ocp-Apim-Subscription-Key": secret("SADA_AZURE_SPEECH_KEY"), "Content-Type":"application/ssml+xml",
                   "X-Microsoft-OutputFormat":"riff-16khz-16bit-mono-pcm", "User-Agent":"SADA-Shield"}
    else:
        url = "https://texttospeech.googleapis.com/v1/text:synthesize"
        data = json.dumps(dict(input=dict(text=text), voice=dict(languageCode="ar-XA", name=voice),
                               audioConfig=dict(audioEncoding="LINEAR16", sampleRateHertz=16000))).encode()
        headers = {"Authorization":"Bearer "+secret("SADA_GOOGLE_ACCESS_TOKEN"), "Content-Type":"application/json",
                   "x-goog-user-project":secret("SADA_GOOGLE_PROJECT")}
    with urlopen(Request(url, data=data, headers=headers), timeout=60) as response:
        raw = response.read(3_000_001)
    if len(raw) > 3_000_000:
        raise ValueError("Oversized speech response.")
    if engine == "Google Cloud Standard":
        raw = base64.b64decode(json.loads(raw)["audioContent"], validate=True)
    with wave.open(io.BytesIO(raw)) as wav:
        if ((wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) != (16000, 2, 1)
                or not 0 < wav.getnframes() <= 960000 or len(wav.readframes(wav.getnframes())) != 2*wav.getnframes()):
            raise ValueError("Unexpected synthesized WAV.")
    return raw


def render(packet, source_hash, previous=None):
    rt.require_kaggle()
    from kaggle_secrets import UserSecretsClient
    root = Path(packet).resolve()
    if not root.is_relative_to(rt.INPUT.resolve()) or not root.is_dir():
        raise ValueError("Mount the scripts and approved stock-voice ledger under Input.")
    rows = [r for r in plan(root/"scenarios.tsv") if r["rendition"] == "tts"]
    ledger = csv_index(root/"rights.csv", "slot")
    for slot, (engine, voice) in VOICES.items():
        row = ledger[slot]
        if (row["speaker"] != voice or row["generator"] != engine or
                not all(row[k].strip() for k in ("rights_ref", "source", "license", "attribution")) or
                not all(row[k] == "yes" for k in ("release_ok", "public_cloud_ok", "derivatives_ok"))):
            raise ValueError(f"Review the actual provider grant and voice for {slot} before synthesis.")
    key = ev.fingerprint([source_hash, ev.digest(root/"scenarios.tsv"), {s:ledger[s] for s in VOICES}])
    folder = rt.WORK/"sada-results/acquisition/tts"/key
    history = Path(previous).resolve() if previous else None
    if history and (not history.is_relative_to(rt.INPUT.resolve()) or history.name != key or not history.is_dir()):
        raise ValueError("Choose the matching saved TTS directory under Input.")
    secret = UserSecretsClient().get_secret
    log = []
    for p in rows:
        uid = p["id"]
        stage = ev.fingerprint([key, uid, p["prompt"]])
        dest = folder/"clean"/(uid+".wav")
        for base in (folder, history):
            if base is None:
                continue
            saved = ev.read_stage(base/"receipts", None, uid, stage)
            if saved:
                clip = base/"clean"/dest.name
                if not clip.is_file() or clip.stat().st_size > 2_000_000 or ev.digest(clip) != saved["data"]["sha256"]:
                    raise ValueError("Damaged saved speech. Review the take before retrying.")
                record = saved["data"]
                if base != folder:
                    ev.atomic_write(dest, clip.read_bytes())
                break
        else:
            engine, voice = VOICES[p["slot"]]
            ev.atomic_write(dest, synthesize(engine, voice, p["prompt"], secret))
            record = dict(id=uid, engine=engine, voice=voice, generated_utc=datetime.now(timezone.utc).isoformat(),
                          sha256=ev.digest(dest), rights_ref=ledger[p["slot"]]["rights_ref"])
        ev.save_stage(folder/"receipts"/(uid+".json"), stage, record)
        log.append(record)
    ev.export_table(folder/"tts-receipts.csv", log)
    print("Review the 100 rendered turns before release:", folder)
