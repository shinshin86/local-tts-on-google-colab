from __future__ import annotations

import logging
import os
import re
import time

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

logger = logging.getLogger("uvicorn.error")

# The upstream `acemusic` service (loopback only) owns the models, queue and song library.
BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:23765")
OPENAI_MODEL_ID = os.environ.get("OPENAI_MODEL_ID", "ACE-Music-V1-Flash")
DEFAULT_DURATION = float(os.environ.get("ACE_MUSIC_DURATION", "30"))
MAX_DURATION = float(os.environ.get("ACE_MUSIC_MAX_DURATION", "60"))
DEFAULT_LYRICS = os.environ.get("ACE_MUSIC_LYRICS", "")
DEFAULT_ABC = os.environ.get("ACE_MUSIC_ABC", "1") == "1"
REQUEST_TIMEOUT = float(os.environ.get("ACE_MUSIC_REQUEST_TIMEOUT", "900"))

# The service encodes these itself. Songs are large (a 60 s WAV is 17 MB) and quick tunnels can be slow.
MEDIA_TYPES = {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg"}
SONG_ID_RE = re.compile(r"^[0-9a-f]{32}$")

app = FastAPI(title="ACE Music v1 Flash OpenAI Compatible API (ACE Music: https://acemusic.ai)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["x-openai-model", "x-openai-voice", "x-ace-music-song-id", "x-ace-music-seed"],
)


class AudioSpeechRequest(BaseModel):
    model: str = OPENAI_MODEL_ID
    # A description of the song (style, instruments, mood, voice, tempo), not text to read aloud.
    input: str
    voice: str | None = None
    response_format: str = "wav"
    speed: float = 1.0
    # ACE Music extensions (all optional).
    lyrics: str | None = None  # with section tags such as [Verse]; empty = instrumental
    duration: float | None = Field(default=None, ge=1)  # seconds
    seed: int | None = None
    abc: bool | None = None  # write an ABC score before the music (upstream default: on)
    score: str | None = None  # an (edited) ABC score to follow
    bpm: float | None = None
    keyscale: str | None = None
    timesignature: int | None = None


def backend(method: str, path: str, **kwargs) -> requests.Response:
    try:
        response = requests.request(method, f"{BACKEND_URL}{path}", timeout=(10, 120), **kwargs)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"ACE Music service is unreachable: {exc}")
    if response.status_code >= 400:
        try:
            detail = response.json().get("error", response.text)
        except ValueError:
            detail = response.text
        raise HTTPException(status_code=response.status_code, detail=detail)
    return response


def last_error(song_id: str) -> str:
    """Return the message of the song's last `error` event."""
    message, since = "", 0
    while True:
        events = backend("GET", f"/api/sessions/{song_id}/events", params={"since": since}).json()["events"]
        if not events:
            return message or "no error message"
        for event in events:
            since = event["seq"]
            if event["event"] == "error":
                message = event.get("message", "")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception while serving request")
    return JSONResponse(
        status_code=500,
        content={"error": type(exc).__name__, "detail": str(exc)},
    )


@app.get("/")
def root():
    return {
        "ok": True,
        "engine": "ACE-Music-V1-Flash",
        "model": OPENAI_MODEL_ID,
        "default_voice": "default",
        "default_duration": DEFAULT_DURATION,
        "max_duration": MAX_DURATION,
        "attribution": "ACE Music (https://acemusic.ai)",
    }


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": OPENAI_MODEL_ID, "object": "model", "owned_by": "ACE-Music"}],
    }


@app.get("/v1/voices")
def list_voices():
    return {"object": "list", "data": [{"id": "default", "object": "voice"}]}


@app.post("/v1/audio/speech")
def audio_speech(payload: AudioSpeechRequest):
    fmt = payload.response_format.lower()
    if fmt not in MEDIA_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported response_format. Use one of {list(MEDIA_TYPES)}.")
    if abs(payload.speed - 1.0) > 1e-6:
        raise HTTPException(status_code=400, detail="ACE-Music-V1-Flash does not support speed; use 1.0 and `bpm`.")
    if (payload.voice or "default") != "default":
        raise HTTPException(
            status_code=400,
            detail="ACE-Music-V1-Flash has only voice='default'. Describe the singer in `input` instead.",
        )
    if not payload.input.strip():
        raise HTTPException(status_code=400, detail="`input` must describe the song.")
    duration = payload.duration if payload.duration is not None else min(DEFAULT_DURATION, MAX_DURATION)
    if duration > MAX_DURATION:
        raise HTTPException(
            status_code=400,
            detail=f"duration is limited to {MAX_DURATION:g} seconds (--ace-music-max-duration).",
        )

    body = {
        "caption": payload.input,
        "lyrics": payload.lyrics if payload.lyrics is not None else DEFAULT_LYRICS,
        "duration": duration,
        "max_duration": MAX_DURATION,
        "abc": payload.abc if payload.abc is not None else DEFAULT_ABC,
        "streaming": False,
    }
    for name in ("seed", "score", "bpm", "keyscale", "timesignature"):
        value = getattr(payload, name)
        if value is not None:
            body[name] = value

    song = backend("POST", "/api/sessions", json=body).json()
    song_id = song["id"]
    deadline = time.monotonic() + REQUEST_TIMEOUT
    while True:
        status = backend("GET", f"/api/sessions/{song_id}").json()["status"]
        if status == "complete":
            break
        if status == "failed":
            raise HTTPException(status_code=500, detail=f"Generation failed: {last_error(song_id)}")
        if status in ("stopped", "paused"):
            raise HTTPException(status_code=500, detail=f"Generation ended early (status: {status}).")
        if time.monotonic() > deadline:
            backend("POST", f"/api/sessions/{song_id}/stop", json={})
            raise HTTPException(status_code=504, detail=f"Generation exceeded {REQUEST_TIMEOUT:g} seconds.")
        time.sleep(0.3)

    audio = backend("GET", f"/api/sessions/{song_id}/{fmt}")
    return Response(
        content=audio.content,
        media_type=MEDIA_TYPES[fmt],
        headers={
            "x-openai-model": OPENAI_MODEL_ID,
            "x-openai-voice": "default",
            "x-ace-music-song-id": song_id,
            "x-ace-music-seed": str(song.get("options", {}).get("seed", "")),
        },
    )


@app.get("/v1/audio/scores/{song_id}")
def get_score(song_id: str):
    """Return the ABC score of a song generated with `abc` or `score`, ready to edit and send back as `score`."""
    if not SONG_ID_RE.match(song_id):
        raise HTTPException(status_code=400, detail="Invalid song id.")
    return PlainTextResponse(backend("POST", f"/api/sessions/{song_id}/score", json={}).json()["abc"])
