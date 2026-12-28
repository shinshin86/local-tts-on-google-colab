from __future__ import annotations

import asyncio
import io
import json
import os
import wave
from contextlib import asynccontextmanager, suppress
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict


MODEL_ID = os.environ.get("OPENAI_MODEL_ID", "tsubu-tts")
PITCH = float(os.environ["TSUBU_TTS_PITCH"])
COMMAND = [os.environ["TSUBU_TTS_NODE"], os.environ["TSUBU_TTS_WORKER"], os.environ["TSUBU_TTS_DIR"]]


class NodeWorker:
    def __init__(self):
        self.proc: asyncio.subprocess.Process | None = None
        self.lock = asyncio.Lock()

    async def start(self):
        self.proc = await asyncio.create_subprocess_exec(
            *COMMAND, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        )
        if json.loads(await self.proc.stdout.readline()) != {"ready": True}:
            raise RuntimeError("Invalid tsubu-tts worker handshake.")

    async def stop(self):
        proc, self.proc = self.proc, None
        if proc is not None:
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.kill()
            await proc.communicate()

    async def exchange(self, text: str, speed: float) -> bytes:
        if self.proc is None or self.proc.returncode is not None:
            await self.start()
        proc = self.proc
        request = json.dumps({"text": text, "speed": speed}) + "\n"
        proc.stdin.write(request.encode())
        await proc.stdin.drain()
        header = json.loads(await proc.stdout.readline())
        if not isinstance(header, dict):
            raise ValueError("Invalid worker response.")
        if isinstance(header.get("error"), str):
            raise HTTPException(400, header["error"])
        size = header.get("bytes")
        if not isinstance(size, int) or size <= 0 or size % 2:
            raise ValueError("Invalid PCM size.")
        return await proc.stdout.readexactly(size)

    async def synthesize(self, text: str, speed: float) -> bytes:
        async with self.lock:
            try:
                return await asyncio.wait_for(self.exchange(text, speed), timeout=60)
            except asyncio.CancelledError:
                await self.stop()
                raise
            except (OSError, ValueError, RuntimeError, asyncio.IncompleteReadError, asyncio.TimeoutError):
                # A partial response cannot be reused for the next request.
                await self.stop()
                raise HTTPException(502, "tsubu-tts worker failed or timed out.") from None


worker = NodeWorker()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await asyncio.wait_for(worker.start(), timeout=30)
        yield
    finally:
        await worker.stop()


app = FastAPI(title="tsubu-tts OpenAI Compatible TTS", lifespan=lifespan)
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
    return {"ok": True, "engine": "tsubu-tts", "model": MODEL_ID, "default_voice": "default", "pitch": PITCH}


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]}


@app.get("/v1/voices")
def list_voices():
    return {"object": "list", "data": [{"id": "default", "object": "voice"}]}


@app.post("/v1/audio/speech")
async def audio_speech(payload: AudioSpeechRequest):
    if payload.model_extra:
        raise HTTPException(400, "Unsupported fields. Set TSUBU_TTS_PITCH at startup.")
    if payload.voice is not None and payload.voice.strip() != "default":
        raise HTTPException(400, "Only voice=default is available. Voice cloning is unsupported.")
    if payload.response_format.lower() != "wav" or not 0.6 <= payload.speed <= 1.6:
        raise HTTPException(400, "Use WAV output and speed between 0.6 and 1.6.")
    if not payload.input.strip() or "\x00" in payload.input:
        raise HTTPException(400, "Provide non-empty text without NUL characters.")
    if len(payload.input) > 500:
        raise HTTPException(400, "Use at most 500 characters per request.")

    pcm = await worker.synthesize(payload.input, payload.speed)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return Response(
        content=buffer.getvalue(), media_type="audio/wav",
        headers={"x-openai-model": quote(MODEL_ID, safe="/:"), "x-openai-voice": "default"},
    )
