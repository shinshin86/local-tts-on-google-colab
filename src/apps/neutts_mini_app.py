from __future__ import annotations

import io
import os
from threading import Lock
from urllib.parse import quote

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from neutts import NeuTTSMini
from pydantic import BaseModel, ConfigDict


MODEL_ID = os.environ.get("OPENAI_MODEL_ID", "NeuTTS-Mini-1")
LANGUAGE = os.environ["NEUTTS_MINI_LANGUAGE"]
DEFAULT_VOICE = os.environ["NEUTTS_MINI_DEFAULT_VOICE"]
PROMPT_WAV = os.environ["NEUTTS_MINI_PROMPT_WAV"]
PROMPT_TEXT = os.environ["NEUTTS_MINI_PROMPT_TEXT"]
LANGUAGES = ["ja", "en", "fr", "de", "es", "pt", "it", "ko", "zh"]

tts = NeuTTSMini(
    backbone_repo=os.environ["NEUTTS_MINI_MODEL_DIR"], language=LANGUAGE,
    neural_engine="off", watermark=True, telemetry=False,
)
VOICES = ["default", *tts.SPEAKERS]
if PROMPT_WAV and PROMPT_TEXT:
    tts.add_voice("clone", PROMPT_WAV, PROMPT_TEXT, language=LANGUAGE)
    VOICES.append("clone")
inference_lock = Lock()

app = FastAPI(title="NeuTTS-Mini-1 OpenAI Compatible TTS")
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
    return {"ok": True, "engine": "NeuTTS-Mini-1", "model": MODEL_ID, "default_voice": DEFAULT_VOICE,
            "language": LANGUAGE, "languages": LANGUAGES}


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]}


@app.get("/v1/voices")
def list_voices():
    return {"object": "list", "data": [{"id": voice, "object": "voice"} for voice in VOICES]}


@app.post("/v1/audio/speech")
def audio_speech(payload: AudioSpeechRequest):
    if payload.model_extra:
        raise HTTPException(400, "Unsupported fields. Configure reference audio only at startup.")
    if payload.response_format.lower() != "wav" or payload.speed != 1.0:
        raise HTTPException(400, "NeuTTS-Mini-1 requires WAV output and speed=1.0.")
    if not payload.input.strip():
        raise HTTPException(400, "Input text is required.")
    language = payload.language.strip().lower()
    if language not in LANGUAGES:
        raise HTTPException(400, f"language must be one of {', '.join(LANGUAGES)}.")
    voice = DEFAULT_VOICE if payload.voice is None or payload.voice.strip() == "default" else payload.voice.strip()
    if voice == "clone" and voice not in VOICES:
        raise HTTPException(400, "Set NEUTTS_MINI_PROMPT_WAV and NEUTTS_MINI_PROMPT_TEXT at startup for clone.")
    if voice not in VOICES:
        raise HTTPException(400, "Unknown voice. See /v1/voices.")
    try:
        with inference_lock:
            audio = tts.infer(payload.input.strip(), speaker=None if voice == "default" else voice, language=language)
    except ValueError as exc:
        raise HTTPException(400, "Check the text, language and voice, or try a shorter sentence.") from exc
    if not audio.size or not np.isfinite(audio).all():
        raise HTTPException(502, "NeuTTS-Mini-1 returned empty or invalid audio.")
    buffer = io.BytesIO()
    sf.write(buffer, audio, tts.sample_rate, format="WAV", subtype="PCM_16")
    return Response(
        content=buffer.getvalue(), media_type="audio/wav",
        headers={"x-openai-model": quote(MODEL_ID, safe="/:"), "x-openai-voice": voice},
    )
