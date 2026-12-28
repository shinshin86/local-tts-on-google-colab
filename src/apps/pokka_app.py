from __future__ import annotations

import io
import json
import os
from pathlib import Path
from threading import Lock
from urllib.parse import quote

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pokka import PokkaTTS
from pydantic import BaseModel, ConfigDict


MODEL_ID = os.environ.get("OPENAI_MODEL_ID", "Pokka")
MODEL_DIR = Path(os.environ["POKKA_MODEL_DIR"])
VARIANT = os.environ["POKKA_VARIANT"]
LANGUAGE = os.environ["POKKA_LANGUAGE"]
DEFAULT_VOICE = os.environ["POKKA_DEFAULT_VOICE"]
PROMPT_WAV = os.environ["POKKA_PROMPT_WAV"]

# The two Q8 bundles have different language and preset inventories.
registry = json.loads((MODEL_DIR / "voices" / "voices.json").read_text(encoding="utf-8"))
DEFAULTS = registry["default_by_lang"]
PRESETS = {v["id"]: v for v in registry["voices"]}
VOICES = ["default", *PRESETS]
if PROMPT_WAV:
    VOICES.append("clone")
if LANGUAGE not in DEFAULTS or DEFAULT_VOICE not in VOICES:
    raise ValueError(f"Unsupported language or voice for {VARIANT}. Check POKKA_LANGUAGE and POKKA_DEFAULT_VOICE.")

tts = PokkaTTS.from_pretrained(MODEL_DIR, variant=VARIANT, backend="cpu")
clone = tts.encode_voice(PROMPT_WAV) if PROMPT_WAV else None
inference_lock = Lock()

app = FastAPI(title="Pokka OpenAI Compatible TTS")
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
    language: str = LANGUAGE
    speed: float = 1.0
    response_format: str = "wav"


@app.get("/")
def root():
    return {"ok": True, "engine": "Pokka", "model": MODEL_ID, "variant": VARIANT,
            "default_voice": DEFAULT_VOICE, "language": LANGUAGE, "languages": list(DEFAULTS)}


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]}


@app.get("/v1/voices")
def list_voices():
    voices = []
    for voice in VOICES:
        entry = {"id": voice, "object": "voice"}
        if voice in PRESETS:
            preset = PRESETS[voice]
            entry.update(language=preset["lang"], license=preset["license"], source=preset["source"])
        voices.append(entry)
    return {"object": "list", "data": voices}


@app.post("/v1/audio/speech")
def audio_speech(payload: AudioSpeechRequest):
    if payload.model_extra:
        raise HTTPException(400, "Unsupported fields. Configure reference audio only at startup.")
    if payload.response_format.lower() != "wav" or payload.speed != 1.0:
        raise HTTPException(400, "Pokka requires WAV output and speed=1.0.")
    if not payload.input.strip():
        raise HTTPException(400, "Input text is required.")
    language = payload.language.strip().lower()
    if language not in DEFAULTS:
        raise HTTPException(400, f"Supported languages for {VARIANT}: {', '.join(DEFAULTS)}.")
    voice = "default" if payload.voice is None else payload.voice.strip()
    if voice == "default":
        voice = DEFAULT_VOICE if DEFAULT_VOICE != "default" else DEFAULTS[language]
    if voice == "clone" and clone is None:
        raise HTTPException(400, "Set POKKA_PROMPT_WAV at startup for clone.")
    # Upstream accepts file paths as voices. Only pass registered IDs or the in-memory clone.
    if voice not in VOICES:
        raise HTTPException(400, "Unknown voice for this variant. See /v1/voices.")
    try:
        with inference_lock:
            audio, _ = tts.generate(payload.input.strip(), lang=language, voice=clone if voice == "clone" else voice)
    except ValueError as exc:
        raise HTTPException(400, "Check the text, language and voice.") from exc
    if not audio.size or not np.isfinite(audio).all():
        raise HTTPException(502, "Pokka returned empty or invalid audio.")
    buffer = io.BytesIO()
    sf.write(buffer, audio, tts.SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return Response(
        content=buffer.getvalue(), media_type="audio/wav",
        headers={"x-openai-model": quote(MODEL_ID, safe="/:"), "x-openai-voice": voice},
    )
