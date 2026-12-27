from __future__ import annotations

import os
import re
from threading import Lock
from urllib.parse import quote

import requests
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict


ENGINE = "Drama-3-Japanese-v2"
MODEL = os.environ.get("OPENAI_MODEL_ID", ENGINE)
BACKEND = os.environ["BACKEND_URL"]
DEFAULT_VOICE = os.environ["DEFAULT_VOICE"]
CLONE_ENABLED = os.environ["CLONE_ENABLED"] == "1"
MAX_SECONDS = int(os.environ["MAX_SECONDS"])
# At ~300 UTF-8 bytes per chunk, 500 typical Japanese characters span roughly five chunks.
MAX_CHARS = 500
CAPTION_START = re.compile(r"\[\s*(voice|style)\s*:", re.IGNORECASE)
CAPTION = re.compile(r"\[(voice|style):([^\[\]\r\n]+)\]")
lock = Lock()

app = FastAPI(title=f"{ENGINE} — Built with Fish Audio")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["x-openai-model", "x-openai-voice", "x-speech-stop"],
)


class AudioSpeechRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = MODEL
    input: str
    voice: str | None = None
    response_format: str = "wav"
    speed: float = 1.0
    voice_caption: str | None = None
    style_caption: str | None = None


def build_input(payload: AudioSpeechRequest, voice: str) -> str:
    text = payload.input.strip()
    captions = {"voice": payload.voice_caption, "style": payload.style_caption}
    # Parse the native prefix too, so it cannot bypass validation or the clone restriction.
    while CAPTION_START.match(text):
        match = CAPTION.match(text)
        if not match or not match[2].strip() or captions[match[1]] is not None:
            raise HTTPException(400, "Use each caption once as [voice: ...][style: ...] before the text.")
        captions[match[1]] = match[2]
        text = text[match.end():].lstrip()
    if not text or CAPTION_START.search(text):
        raise HTTPException(400, "Provide text after the captions and put captions only at the start.")
    prefix = ""
    for key, value in captions.items():
        if value is None:
            value = os.environ[f"{key.upper()}_CAPTION"]
        if re.search(r"[\[\]\r\n]", value):
            raise HTTPException(400, f"{key}_caption must not contain brackets or line breaks.")
        if value.strip():
            if key == "voice" and voice == "clone":
                raise HTTPException(400, "clone cannot be combined with a voice caption.")
            prefix += f"[{key}: {value.strip()}]"
    result = prefix + text
    if max(len(payload.input), len(result)) > MAX_CHARS:
        raise HTTPException(400, f"Maximum {MAX_CHARS} characters including captions. Split the text into requests.")
    return result


@app.get("/")
def root():
    return {"ok": True, "engine": ENGINE, "model": MODEL, "default_voice": DEFAULT_VOICE,
            "attribution": "Built with Fish Audio"}


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "local"}]}


@app.get("/v1/voices")
def list_voices():
    names = ["default", "clone"] if CLONE_ENABLED else ["default"]
    return {"object": "list", "data": [{"id": name, "object": "voice"} for name in names]}


@app.post("/v1/audio/speech")
def audio_speech(payload: AudioSpeechRequest):
    if payload.model_extra:
        raise HTTPException(400, "Unsupported fields. Inline references and paths are not accepted. Configure clone at startup.")
    if payload.response_format.lower() != "wav" or payload.speed != 1.0:
        raise HTTPException(400, "Drama-3-Japanese-v2 requires response_format=wav and speed=1.0.")
    voice = DEFAULT_VOICE if payload.voice is None else payload.voice.strip()
    if voice not in ("default", "clone"):
        raise HTTPException(400, "Use voice=default or clone.")
    if voice == "clone" and not CLONE_ENABLED:
        raise HTTPException(400, "clone requires DRAMA3_V2_PROMPT_WAV and DRAMA3_V2_PROMPT_TEXT at startup.")
    data = {
        "input": build_input(payload, voice),
        "voice": "none" if voice == "default" else "clone",
        "response_format": "wav",
        "temperature": float(os.environ["TEMPERATURE"]),
        "top_p": float(os.environ["TOP_P"]),
        "top_k": int(os.environ["TOP_K"]),
        "max_seconds": MAX_SECONDS,
    }
    try:
        with lock:
            result = requests.post(f"{BACKEND}/v1/audio/speech", json=data, timeout=(10, 900))
    except requests.RequestException as exc:
        raise HTTPException(502, "speech serve is unreachable.") from exc
    if result.status_code == 400:
        raise HTTPException(400, "speech serve rejected the text or synthesis options.")
    if result.status_code != 200 or not result.content.startswith(b"RIFF") or result.content[8:12] != b"WAVE":
        raise HTTPException(502, "Expected a WAV response from speech serve.")
    headers = {"x-openai-model": quote(MODEL, safe="/:"), "x-openai-voice": voice}
    if "x-speech-stop" in result.headers:
        headers["x-speech-stop"] = result.headers["x-speech-stop"]
    return Response(content=result.content, media_type="audio/wav", headers=headers)
