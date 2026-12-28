from __future__ import annotations

import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path
from threading import Lock
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict


MODEL_ID = os.environ.get("OPENAI_MODEL_ID", "awa-tts")
REPO = Path(os.environ["AWA_TTS_DIR"])
VOICE_MODEL = os.environ["AWA_TTS_VOICE_MODEL"]
G2P_MODEL = os.environ["AWA_TTS_G2P_MODEL"]
TIMEOUT = 30
inference_lock = Lock()

app = FastAPI(title="awa-tts OpenAI Compatible TTS")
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
    return {"ok": True, "engine": "awa-tts", "model": MODEL_ID, "default_voice": "default",
            "voice_model": Path(VOICE_MODEL).stem, "g2p_model": Path(G2P_MODEL).stem}


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]}


@app.get("/v1/voices")
def list_voices():
    return {"object": "list", "data": [{"id": "default", "object": "voice"}]}


def validate_wav(data: bytes) -> None:
    # Upstream write_wav emits a fixed 44-byte PCM header and T * HOP samples (HOP=256).
    size = len(data) - 44
    if size < 256 * 2 or size % (256 * 2):
        raise HTTPException(502, "awa-tts returned a short or incomplete WAV.")
    header = struct.pack(
        "<4sI8sIHHIIHH4sI", b"RIFF", 36 + size, b"WAVEfmt ", 16, 1, 1, 24000, 48000, 2, 16, b"data", size,
    )
    if data[:44] != header:
        raise HTTPException(502, "awa-tts returned an invalid WAV.")


def synthesize(text: str) -> bytes:
    # Avoid the upstream shell-based chaining mode. The G2P model is always argv[1].
    result = subprocess.run(
        [str(REPO / "awa-g2p"), G2P_MODEL, text], stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=TIMEOUT, check=True,
    )
    if not result.stdout:
        raise HTTPException(502, "awa-g2p returned no output.")
    reading = result.stdout.decode("utf-8").strip()
    # A successful G2P call prints a newline even when it found no readable characters.
    if not re.search(r"[ァ-ヺ]", reading):
        raise HTTPException(400, "No readable characters. Try Japanese kana.")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "output.wav"
        subprocess.run(
            [str(REPO / "awa-tts"), VOICE_MODEL, "-", str(path)], input=reading.encode("utf-8"),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=TIMEOUT, check=True,
        )
        data = path.read_bytes()
    validate_wav(data)
    return data


@app.post("/v1/audio/speech")
def audio_speech(payload: AudioSpeechRequest):
    if payload.model_extra:
        raise HTTPException(400, "awa-tts does not support additional fields or reference audio.")
    if payload.voice is not None and payload.voice.strip() != "default":
        raise HTTPException(400, "Only voice=default is supported. awa-tts cannot clone voices.")
    if payload.speed != 1.0 or payload.response_format.lower() != "wav":
        raise HTTPException(400, "awa-tts requires WAV output and speed=1.0.")
    text = payload.input
    if not text.strip() or "\x00" in text:
        raise HTTPException(400, "Provide non-empty input without NUL characters.")
    # Limit per-request frame buffers and avoid silent truncation in norm_text's char buf[128].
    if len(text) > 500 or re.search(r"[A-Za-zＡ-Ｚａ-ｚ]{128}", text):
        raise HTTPException(400, "Use at most 500 characters and at most 127 consecutive Latin letters.")
    try:
        with inference_lock:
            data = synthesize(text)
    except subprocess.TimeoutExpired:
        raise HTTPException(502, "awa-tts or awa-g2p timed out.") from None
    except (OSError, subprocess.CalledProcessError, UnicodeError):
        raise HTTPException(502, "awa-tts or awa-g2p failed.") from None
    return Response(content=data, media_type="audio/wav",
                    headers={"x-openai-model": quote(MODEL_ID, safe="/:"), "x-openai-voice": "default"})
