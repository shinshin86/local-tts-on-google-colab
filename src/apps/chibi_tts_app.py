from __future__ import annotations

import io
import os
from pathlib import Path
from threading import Lock
from urllib.parse import quote

import soundfile as sf
import torch
from chibi_tts.infer import NothingToSay, load, speak
from chibi_tts.text import reader
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


OPENAI_MODEL_ID = os.environ.get("OPENAI_MODEL_ID", "chibi-tts")

torch.set_num_threads(min(torch.get_num_threads(), 4))
tts = load(os.environ["CHIBI_TTS_MODEL_DIR"], device="cpu")
_yomi_dir = Path(os.environ["CHIBI_YOMI_DIR"])
yomi = reader(_yomi_dir, _yomi_dir / "words.tsv", device="cpu")
inference_lock = Lock()

VOICES = list(tts.config.voices)
# "default" means the checkpoint's own added voice, which add-voice appends last; yamato for the base model.
_configured = os.environ.get("CHIBI_TTS_DEFAULT_VOICE", "default").strip() or "default"
if _configured == "default":
    DEFAULT_VOICE = "yamato" if VOICES == ["yamato", "mio"] else VOICES[-1]
elif _configured in VOICES:
    DEFAULT_VOICE = _configured
else:
    raise RuntimeError(f"--chibi-tts-default-voice {_configured!r} is not in this model; it has {VOICES}.")

app = FastAPI(title="chibi-tts OpenAI Compatible TTS")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["x-openai-model", "x-openai-voice"],
)


class AudioSpeechRequest(BaseModel):
    model: str = OPENAI_MODEL_ID
    input: str
    voice: str | None = None
    response_format: str = "wav"
    speed: float = 1.0


@app.get("/")
def root():
    return {
        "ok": True,
        "engine": "chibi-tts",
        "model": OPENAI_MODEL_ID,
        "language": "ja",
        "default_voice": DEFAULT_VOICE,
    }


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": OPENAI_MODEL_ID, "object": "model", "owned_by": "local"}],
    }


@app.get("/v1/voices")
def list_voices():
    return {
        "object": "list",
        "data": [{"id": voice, "object": "voice", "language": "ja"} for voice in VOICES],
    }


@app.post("/v1/audio/speech")
def audio_speech(payload: AudioSpeechRequest):
    if payload.response_format.lower() != "wav":
        raise HTTPException(status_code=400, detail="chibi-tts supports only WAV output.")
    if not 0.25 <= payload.speed <= 4.0:
        raise HTTPException(status_code=400, detail="speed must be between 0.25 and 4.0.")
    if not payload.input.strip():
        raise HTTPException(status_code=400, detail="Input text is required.")

    voice = "default" if payload.voice is None else payload.voice.strip()
    if voice == "default":
        voice = DEFAULT_VOICE
    if voice not in VOICES:
        raise HTTPException(
            status_code=400, detail=f"Unsupported voice '{voice}'. Available voices: {', '.join(VOICES)}."
        )

    try:
        with inference_lock:
            waveform, _ = speak(tts, yomi, payload.input, voice, speed=payload.speed)
    except NothingToSay as exc:
        raise HTTPException(status_code=400, detail="The input has no Japanese text to read.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    buffer = io.BytesIO()
    sf.write(buffer, waveform.numpy(), tts.config.sample_rate, format="WAV", subtype="PCM_16")
    return Response(
        content=buffer.getvalue(),
        media_type="audio/wav",
        # HTTP headers are latin-1, and voice names can be Japanese.
        headers={"x-openai-model": quote(OPENAI_MODEL_ID, safe="/:"), "x-openai-voice": quote(voice)},
    )
