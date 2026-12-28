from __future__ import annotations

import io
import os
import re
import wave
from threading import Lock
from urllib.parse import quote

import numpy as np
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict
from serifu_voice import Voice


MODEL_ID = os.environ.get("OPENAI_MODEL_ID", "Serifu-TTS")
DEFAULT_VOICE = os.environ["SERIFU_TTS_DEFAULT_VOICE"]
SEED = int(os.environ["SERIFU_TTS_SEED"])
tts = Voice(threads=4)
inference_lock = Lock()
PUNCTUATION = "、。，．,.!?！？…"

app = FastAPI(title="Serifu-TTS OpenAI Compatible TTS")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["x-openai-model", "x-openai-voice"],
)


class AudioSpeechRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = MODEL_ID
    input: str
    voice: str | None = None
    speed: float = 1.0
    response_format: str = "wav"


@app.get("/")
def root():
    return {"ok": True, "engine": "Serifu-TTS", "model": MODEL_ID, "language": "ja",
            "default_voice": DEFAULT_VOICE, "seed": SEED}


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]}


@app.get("/v1/voices")
def list_voices():
    return {"object": "list", "data": [{"id": name, "object": "voice"} for name in tts.voices]}


@app.post("/v1/audio/speech")
def audio_speech(payload: AudioSpeechRequest):
    if payload.model_extra:
        raise HTTPException(400, "Unsupported fields. Serifu-TTS has no voice cloning or emotion control.")
    if payload.response_format.lower() != "wav" or not 0.5 <= payload.speed <= 2.0:
        raise HTTPException(400, "Use WAV output and speed between 0.5 and 2.0.")
    # The upstream front end rejects whitespace inside a sentence. Read it as a pause.
    text = re.sub(rf"(?<=[{PUNCTUATION}])\s+|\s+(?=[{PUNCTUATION}])", "", payload.input.strip())
    text = re.sub(r"\s+", "、", text)
    if not text:
        raise HTTPException(400, "Input text is required.")
    voice = "default" if payload.voice is None else payload.voice.strip()
    if voice == "default":
        voice = DEFAULT_VOICE
    if voice == "clone":
        raise HTTPException(400, "Serifu-TTS does not support voice cloning.")
    if voice not in tts.voices:
        raise HTTPException(400, "Unknown voice. See /v1/voices.")
    try:
        with inference_lock:
            phrases = tts.sentence(text)
            if not phrases:
                raise HTTPException(400, "No pronounceable Japanese text found.")
            audio = tts.say(phrases, voice=voice, seed=SEED, speed=payload.speed)
    except ValueError as exc:
        # Upstream names the unreadable word or symbol, for example a Latin word missing from its dictionary.
        raise HTTPException(400, f"Serifu-TTS could not read this text: {exc}. Try writing the word in kana.") from exc
    if not audio.size or not np.isfinite(audio).all():
        raise HTTPException(502, "Serifu-TTS returned empty or invalid audio.")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, tts.c["sample_rate"], 0, "NONE", "not compressed"))
        wav.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return Response(
        content=buffer.getvalue(), media_type="audio/wav",
        headers={"x-openai-model": quote(MODEL_ID, safe="/:"), "x-openai-voice": voice},
    )
