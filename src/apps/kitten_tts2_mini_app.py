from __future__ import annotations

import io
import os
from threading import Lock
from urllib.parse import quote

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from kittenml import KittenTTS2Tiny
from pydantic import BaseModel, ConfigDict


MODEL_ID = os.environ.get("OPENAI_MODEL_ID", "KittenTTS-2-Mini")
WEIGHTS = os.environ["KITTEN_TTS2_MINI_WEIGHTS"]
DEFAULT_VOICE = os.environ["KITTEN_TTS2_MINI_DEFAULT_VOICE"]
tts = KittenTTS2Tiny(os.environ["KITTEN_TTS2_MINI_MODEL_DIR"], backend="cpu", weights=WEIGHTS)
inference_lock = Lock()

# Several English voice names also appear in five other language packs.
VOICE_LANGUAGES: dict[str, list[str]] = {}
for lang, names in tts.available_voices.items():
    for name in names:
        VOICE_LANGUAGES.setdefault(name, []).append(lang)
VOICE_NAMES = {name.casefold(): name for name in VOICE_LANGUAGES}
if DEFAULT_VOICE not in VOICE_LANGUAGES:
    raise ValueError("Unsupported KITTEN_TTS2_MINI_DEFAULT_VOICE.")

app = FastAPI(title="KittenTTS-2-Mini OpenAI Compatible TTS")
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
    language: str | None = None
    speed: float = 1.0
    response_format: str = "wav"


@app.get("/")
def root():
    return {"ok": True, "engine": "KittenTTS-2-Mini", "model": MODEL_ID, "weights": WEIGHTS,
            "default_voice": DEFAULT_VOICE, "languages": list(tts.available_voices)}


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]}


@app.get("/v1/voices")
def list_voices():
    return {"object": "list", "data": [
        {"id": name, "object": "voice", "languages": languages}
        for name, languages in VOICE_LANGUAGES.items()
    ]}


@app.post("/v1/audio/speech")
def audio_speech(payload: AudioSpeechRequest):
    if payload.model_extra:
        raise HTTPException(400, "Unsupported fields. KittenTTS-2-Mini only supports built-in voices.")
    if payload.response_format.lower() != "wav" or not 0.5 <= payload.speed <= 2.0:
        raise HTTPException(400, "Use WAV output and speed between 0.5 and 2.0.")
    if not payload.input.strip():
        raise HTTPException(400, "Input text is required.")
    requested = "default" if payload.voice is None else payload.voice.strip().casefold()
    if requested == "clone":
        raise HTTPException(400, "KittenTTS-2-Mini does not support voice cloning.")
    voice = DEFAULT_VOICE if requested == "default" else VOICE_NAMES.get(requested)
    if not voice:
        raise HTTPException(400, "Unknown voice. See /v1/voices.")
    language = payload.language.strip().lower() if payload.language is not None else None
    if language is not None and language not in VOICE_LANGUAGES[voice]:
        raise HTTPException(400, "Unsupported language for this voice. See /v1/voices.")
    try:
        with inference_lock:
            audio = tts.generate(payload.input.strip(), voice=voice, language=language, speed=payload.speed)
    except ValueError as exc:
        raise HTTPException(400, "Check the input text, voice and language.") from exc
    if not audio.size or not np.isfinite(audio).all():
        raise HTTPException(502, "KittenTTS-2-Mini returned empty or invalid audio.")
    buffer = io.BytesIO()
    sf.write(buffer, audio, tts.sample_rate, format="WAV", subtype="PCM_16")
    return Response(
        content=buffer.getvalue(), media_type="audio/wav",
        headers={"x-openai-model": quote(MODEL_ID, safe="/:"), "x-openai-voice": voice},
    )
