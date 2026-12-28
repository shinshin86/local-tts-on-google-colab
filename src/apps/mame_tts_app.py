from __future__ import annotations

import json
import os
import subprocess
from threading import Lock
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


OPENAI_MODEL_ID = os.environ.get("OPENAI_MODEL_ID", "mame-tts")
DEFAULT_VOICE = os.environ.get("MAME_TTS_DEFAULT_VOICE", "yamato")
VOICES = ["yamato", "mio", "heart", "michael"]
WORKER_COMMAND = ["node", os.environ["MAME_TTS_WORKER"], os.environ["MAME_TTS_UPSTREAM_DIR"]]


class NodeWorker:
    """One Node.js process that keeps the model loaded.

    A request is one JSON line on stdin. The answer is one JSON line on stdout, followed by `bytes` bytes of WAV.
    The worker exits when stdin closes, so it never outlives this server.
    """

    def __init__(self) -> None:
        self.lock = Lock()
        self.process = self.start()

    @staticmethod
    def start() -> subprocess.Popen:
        proc = subprocess.Popen(WORKER_COMMAND, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            if json.loads(proc.stdout.readline()) != {"ready": True}:
                raise ValueError("Missing mame-tts worker handshake.")
        except (OSError, ValueError) as exc:
            proc.kill()
            proc.wait()
            raise RuntimeError("The mame-tts Node.js worker did not start; see the log above.") from exc
        return proc

    def synthesize(self, request: dict) -> bytes:
        with self.lock:
            try:
                if self.process.poll() is not None:
                    self.process = self.start()
                proc = self.process
                proc.stdin.write(json.dumps(request).encode("utf-8") + b"\n")
                proc.stdin.flush()
                header = json.loads(proc.stdout.readline())
                if not isinstance(header, dict):
                    raise ValueError("Invalid worker response.")
                if header.get("ok") is False and isinstance(header.get("error"), str):
                    raise HTTPException(status_code=400, detail=header["error"])
                size = header.get("bytes")
                if header.get("ok") is not True or not isinstance(size, int) or size <= 44:
                    raise ValueError("Invalid WAV length.")
                audio = proc.stdout.read(size)
                if len(audio) != size:
                    raise ValueError("Truncated WAV response.")
                return audio
            except (OSError, ValueError, RuntimeError) as exc:
                # Discard a broken stream. The next request starts a fresh worker.
                self.process.kill()
                self.process.wait()
                raise HTTPException(status_code=502, detail="mame-tts worker failed.") from exc


worker = NodeWorker()

app = FastAPI(title="mame-tts OpenAI Compatible TTS")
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
    return {"ok": True, "engine": "mame-tts", "model": OPENAI_MODEL_ID, "default_voice": DEFAULT_VOICE}


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": OPENAI_MODEL_ID, "object": "model", "owned_by": "local"}],
    }


@app.get("/v1/voices")
def list_voices():
    return {"object": "list", "data": [{"id": voice, "object": "voice"} for voice in VOICES]}


@app.post("/v1/audio/speech")
def audio_speech(payload: AudioSpeechRequest):
    if payload.response_format.lower() != "wav":
        raise HTTPException(status_code=400, detail="mame-tts supports only WAV output.")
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

    audio = worker.synthesize({"text": payload.input, "voice": voice, "speed": payload.speed})
    return Response(
        content=audio,
        media_type="audio/wav",
        headers={"x-openai-model": quote(OPENAI_MODEL_ID, safe="/:"), "x-openai-voice": voice},
    )
