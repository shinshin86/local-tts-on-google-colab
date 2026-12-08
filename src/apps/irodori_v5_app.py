from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    default_runtime_device,
    download_hf_checkpoint,
    save_wav,
)

logger = logging.getLogger("uvicorn.error")

# Irodori-TTS v5 (upstream runtime pinned to the v5 release). Unlike v4.1, the
# caption is split into a Voice caption (who speaks) and a Style caption (how
# the utterance is delivered), and delivery is steered by tags written inside
# the text ("[calm, measured narration]...", "<whisper>...</whisper>").
HF_CHECKPOINT = os.environ.get("IRODORI_HF_CHECKPOINT", "Aratako/Irodori-TTS-v5-Small")
MODEL_DEVICE = os.environ.get("IRODORI_MODEL_DEVICE", default_runtime_device())
CODEC_DEVICE = os.environ.get("IRODORI_CODEC_DEVICE", default_runtime_device())
MODEL_PRECISION = os.environ.get("IRODORI_MODEL_PRECISION", "fp32")
CODEC_PRECISION = os.environ.get("IRODORI_CODEC_PRECISION", "fp32")
CODEC_REPO = os.environ.get("IRODORI_CODEC_REPO", "Aratako/Semantic-DACVAE-Japanese-32dim")
OPENAI_MODEL_ID = os.environ.get("OPENAI_MODEL_ID", HF_CHECKPOINT)
ENGINE_NAME = os.environ.get("IRODORI_ENGINE_NAME", "Irodori-TTS-v5")
PROMPT_WAV = os.environ.get("IRODORI_PROMPT_WAV", "")
DEFAULT_VOICE = os.environ.get("IRODORI_DEFAULT_VOICE", "default")
# OpenAI `instructions` map to the Style caption.
DEFAULT_STYLE_CAPTION = os.environ.get("IRODORI_DEFAULT_INSTRUCTIONS", "")
# Voice caption (Voice Design) used for voice="default" when the request has none.
DEFAULT_VOICE_CAPTION = os.environ.get("IRODORI_V5_DEFAULT_VOICE_CAPTION", "")
PROMPT_FLAG = os.environ.get("IRODORI_PROMPT_FLAG", "--irodori-v5-prompt-wav")
_num_steps = os.environ.get("IRODORI_NUM_STEPS", "40").strip()
NUM_STEPS = int(_num_steps) if _num_steps else None

# The upstream runtime applies the SilentCipher watermark to every output when the
# package is available (it is a pinned dependency). This wrapper never disables it.

app = FastAPI(title=f"{ENGINE_NAME} OpenAI Compatible TTS")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["x-openai-model", "x-openai-voice", "x-irodori-mode"],
)


class AudioSpeechRequest(BaseModel):
    model: str = OPENAI_MODEL_ID
    input: str
    voice: str | None = None
    # Style caption: how the whole utterance is delivered.
    instructions: str | None = None
    # Non-OpenAI extension: Voice caption (who speaks). voice="default" only.
    voice_caption: str | None = None
    seed: int | None = None
    response_format: str = "wav"
    speed: float = Field(default=1.0, ge=0.25, le=4.0)


_runtime = None


def clone_is_configured() -> bool:
    return bool(PROMPT_WAV)


def pick(value: str | None, default: str) -> str:
    # An explicit empty string suppresses a configured startup default.
    return default.strip() if value is None else value.strip()


def get_runtime():
    global _runtime
    if _runtime is None:
        checkpoint_path = download_hf_checkpoint(HF_CHECKPOINT)
        _runtime = InferenceRuntime.from_key(
            RuntimeKey(
                checkpoint=checkpoint_path,
                model_device=MODEL_DEVICE,
                codec_repo=CODEC_REPO,
                model_precision=MODEL_PRECISION,
                codec_device=CODEC_DEVICE,
                codec_precision=CODEC_PRECISION,
            )
        )
    return _runtime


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
        "engine": ENGINE_NAME,
        "model": OPENAI_MODEL_ID,
        "default_voice": DEFAULT_VOICE,
        "default_style_caption_configured": bool(DEFAULT_STYLE_CAPTION),
        "default_voice_caption_configured": bool(DEFAULT_VOICE_CAPTION),
    }


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": OPENAI_MODEL_ID, "object": "model", "owned_by": "local"}],
    }


@app.get("/v1/voices")
def list_voices():
    data = [
        {
            "id": "default",
            "object": "voice",
            "description": (
                "No reference audio. Voice Design when a Voice caption is given "
                "(request field voice_caption or the startup default)."
            ),
        }
    ]
    if clone_is_configured():
        data.append(
            {
                "id": "clone",
                "object": "voice",
                "description": "Voice cloning from the configured reference audio.",
            }
        )
    return {"object": "list", "data": data}


@app.post("/v1/audio/speech")
async def audio_speech(payload: AudioSpeechRequest):
    if payload.response_format.lower() != "wav":
        raise HTTPException(status_code=400, detail="This wrapper currently supports only wav.")
    if not payload.input.strip():
        raise HTTPException(status_code=400, detail="input must not be empty.")

    voice = payload.voice or DEFAULT_VOICE
    if voice not in {"default", "clone"}:
        raise HTTPException(status_code=400, detail="voice must be 'default' or 'clone'.")
    if voice == "clone" and not clone_is_configured():
        raise HTTPException(status_code=400, detail=f"voice='clone' requires {PROMPT_FLAG}.")

    style_caption = pick(payload.instructions, DEFAULT_STYLE_CAPTION)
    if voice == "clone":
        # Upstream takes the voice from one source: reference audio or a Voice caption.
        if (payload.voice_caption or "").strip():
            raise HTTPException(
                status_code=400,
                detail="voice_caption cannot be combined with voice='clone'; choose one.",
            )
        voice_caption = ""
    else:
        voice_caption = pick(payload.voice_caption, DEFAULT_VOICE_CAPTION)

    ref_path = Path(PROMPT_WAV).expanduser() if voice == "clone" else None
    if ref_path is not None and not ref_path.is_file():
        raise HTTPException(
            status_code=400,
            detail="The configured Irodori reference audio does not exist.",
        )

    if voice == "clone":
        mode = "clone"
    else:
        mode = "design" if voice_caption else "plain"
    if style_caption:
        mode += "+style"

    request = SamplingRequest(
        text=payload.input,
        voice_caption=voice_caption or None,
        style_caption=style_caption or None,
        ref_wav=None if ref_path is None else str(ref_path),
        duration_scale=1.0 / payload.speed,
        num_steps=NUM_STEPS,
        seed=payload.seed,
    )
    runtime = get_runtime()
    try:
        result = runtime.synthesize(request, log_fn=None)
    except ValueError as exc:
        # Caption/text token limits and contradictory inputs are reported as ValueError.
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        save_wav(tmp_path, result.audio, result.sample_rate)
        audio_bytes = Path(tmp_path).read_bytes()
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return Response(
        content=audio_bytes,
        media_type="audio/wav",
        headers={
            "Content-Length": str(len(audio_bytes)),
            "x-openai-model": payload.model,
            "x-openai-voice": voice,
            "x-irodori-mode": mode,
        },
    )
