"""Adaptive ASR and independently scheduled detector and text lanes."""
import asyncio
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter

from fastapi import Header, HTTPException, Request, Response
from pydantic import BaseModel

from sada.modules.fraud_nlp.context import evidence
from .live import (LiveWindow, clip, input_levels, RATE, SAMPLES, LIMIT, TTL, WAV,
                   repeated_output, InsufficientSpeech, Unavailable)


def voice_window(live, state, raw, size):
    then = perf_counter()
    item = LiveWindow(index=len(state.windows), start_s=state.samples/RATE, end_s=(state.samples+size)/RATE,
                      input_levels=input_levels(raw), activity="insufficient")
    if not item.input_levels.nonzero:
        item.activity = "no_speech"
        item.notes.append("Digital silence received. Check microphone mute and input device.")
    elif size < SAMPLES:
        item.notes.append("Voice abstained. A full 4.0375-second window is required.")
    else:
        with TemporaryDirectory(prefix="sada-voice-") as tmp:
            path = Path(tmp)/"detector.wav"
            path.write_bytes(raw)
            try:
                item.voice, item.speech_s = live.engines["voice"].invoke(path)
                item.activity = "speech"
            except InsufficientSpeech:
                item.activity = "no_speech"
                item.notes.append("No sustained speech detected in this detector window.")
            except Unavailable:
                item.activity = "unknown"
                item.notes.append("Voice detector unavailable.")
    item.processing_s = perf_counter()-then
    return item


class Caption(BaseModel):
    turn: LiveWindow
    finalized: bool


def decode(live, raw, index, start, cutoff, size, hint):
    then = perf_counter()
    item = LiveWindow(index=index, start_s=(start+cutoff)/RATE, end_s=(start+size)/RATE, activity="unknown")
    if size-cutoff < RATE//4 or not any(raw[44+2*cutoff:]):
        item.activity = "insufficient"
        item.notes.append("Insufficient new audio for transcription.")
    else:
        with TemporaryDirectory(prefix="sada-asr-") as tmp:
            path = Path(tmp)/"speech.wav"
            path.write_bytes(raw)
            try:
                result, item.speech_s = live.engines["asr"].invoke(path, context=hint, cutoff=cutoff)
                item.activity = "speech"
                if result.text.strip() and not repeated_output(result.text):
                    item.asr = result
                else:
                    item.notes.append("ASR abstained on an empty or looping decode.")
            except InsufficientSpeech:
                item.activity = "no_speech"
                item.notes.append("No sustained new speech detected.")
            except Unavailable:
                item.notes.append("Whisper unavailable. Check engine status.")
    item.processing_s = perf_counter()-then
    return item


def register_streaming(router, live):
    text_slot = asyncio.Lock()

    @router.post("/sessions/{key}/captions", openapi_extra=WAV)
    async def captions(key:str, index:int, start:int, cutoff:int, finalize:bool,
                       request:Request, response:Response, authorization:str | None=Header(None)) -> Caption:
        response.headers["Cache-Control"]="no-store"
        s=live.access(key,authorization,parallel=True)
        turns=s.state.utterances
        if s.state.final or s.adaptive is False or index<0 or index>len(turns) or index>=300:
            raise HTTPException(409,"Invalid speech revision.")
        if s.decoding:
            raise HTTPException(409,"Speech still being processed.")
        s.decoding=True
        s.adaptive=True
        try:
            raw,size=await clip(request,9*RATE)
            if start<0 or not 0<=cutoff<=RATE or cutoff>=size or start+size>LIMIT*SAMPLES:
                raise HTTPException(422,"Invalid speech boundaries.")
            digest=sha256(f"{start}:{cutoff}:".encode()+raw).digest()
            if index<len(turns):
                if finalize and s.captions[index]==digest:
                    return Caption(turn=turns[index],finalized=True)
                raise HTTPException(409,"Stale caption.")
            last=round(turns[-1].end_s*RATE) if turns else 0
            if start+cutoff<last or cutoff!=max(0,last-start):
                raise HTTPException(409,"Overlapping or out-of-order speech.")
            hint=None
            if live.prompt and turns and turns[-1].asr and start<=last+RATE and not cutoff:
                hint=turns[-1].asr.text[-120:]
            if live.slot.locked() and not finalize:
                raise HTTPException(429,"Skip this preview.")
            async with live.slot:
                item=await asyncio.to_thread(decode,live,raw,index,start,cutoff,size,hint)
            if finalize:
                s.captions.append(digest)
                turns.append(item)
                if item.asr:
                    s.state.transcript=(s.state.transcript+" "+item.asr.text).strip()
            s.expires=monotonic()+TTL
            return Caption(turn=item,finalized=finalize)
        finally:
            s.decoding=False

    @router.post("/sessions/{key}/context")
    async def context(key:str, index:int, response:Response,
                      authorization:str | None=Header(None)) -> LiveWindow:
        response.headers["Cache-Control"]="no-store"
        s=live.access(key,authorization,parallel=True)
        turns=s.state.utterances
        if s.state.final or not 0<=index<len(turns) or not turns[index].asr:
            raise HTTPException(409,"No finalized speech at this revision.")
        if turns[index].context:
            return turns[index]
        if s.scoring:
            raise HTTPException(409,"Context still being processed.")
        s.scoring=True
        try:
            item=turns[index].model_copy(deep=True)
            text=" ".join(w.asr.text for w in turns[:index+1] if w.asr)
            async with text_slot:
                await asyncio.to_thread(live.score,item,text)
            # Classifiers read all recognized speech. Rules cite current evidence
            # only. Permit a single unfinished clause across adjacent turns.
            current=item.asr.text
            rule=evidence(current)
            prior=turns[index-1] if index else None
            if prior and prior.asr and item.start_s-prior.end_s<2:
                recent=prior.asr.text[-150:]
                previous=evidence(recent)
                if previous.category in {"discussion","warning"} and not recent.endswith((".", "؟", "!")) and rule.alert:
                    rule=evidence(recent+" "+current)
                elif rule.category=="uncertain" and previous.category=="uncertain" and rule.cues:
                    rule=evidence(recent+" "+current)
            item.context=rule
            turns[index]=item
            return item
        finally:
            s.scoring=False
