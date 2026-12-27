from __future__ import annotations

import io
import os
from threading import Lock
from urllib.parse import quote

import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from ming_tts import MingTTS
from pydantic import BaseModel, ConfigDict
from tts_tasks import MULTILINGUAL_LANGUAGE_IDS


MODEL_ID = os.environ.get("OPENAI_MODEL_ID", "Ming-3.0-TTS")
DEFAULT_LANGUAGE = os.environ["MING3_TTS_LANGUAGE_ID"]
DEFAULT_VOICE = os.environ["MING3_TTS_DEFAULT_VOICE"]
PROMPT_WAV = os.environ["MING3_TTS_PROMPT_WAV"]
PROMPT_TEXT = os.environ["MING3_TTS_PROMPT_TEXT"]
VOICES = ["default", "clone"] if PROMPT_WAV and PROMPT_TEXT else ["default"]
LANGUAGES = [*MULTILINGUAL_LANGUAGE_IDS, "zh", "en"]

# Upstream logs decoded prompts, including the reference transcript, at info level.
logger.disable("modeling_bailingmm")
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise RuntimeError("Ming-3.0-TTS requires a CUDA GPU with bfloat16 support, such as an L4.")
tts = MingTTS(model_path=os.environ["MING3_TTS_MODEL_DIR"], device="cuda:0", text_normalization=False)
inference_lock = Lock()

app = FastAPI(title="Ming-3.0-TTS OpenAI Compatible TTS")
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
    language_id: str = DEFAULT_LANGUAGE
    speed: float = 1.0
    response_format: str = "wav"


@app.get("/")
def root():
    return {"ok": True, "engine": "Ming-3.0-TTS", "model": MODEL_ID, "default_voice": DEFAULT_VOICE,
            "language_id": DEFAULT_LANGUAGE, "languages": LANGUAGES}


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]}


@app.get("/v1/voices")
def list_voices():
    return {"object": "list", "data": [{"id": voice, "object": "voice"} for voice in VOICES]}


@app.post("/v1/audio/speech")
def audio_speech(payload: AudioSpeechRequest):
    if payload.model_extra:
        raise HTTPException(400, "Unsupported request fields. Configure reference audio only at startup.")
    if payload.response_format.lower() != "wav" or payload.speed != 1.0:
        raise HTTPException(400, "Ming-3.0-TTS requires WAV output and speed=1.0.")
    if not payload.input.strip():
        raise HTTPException(400, "Input text is required.")
    language = payload.language_id.strip().lower()
    if language not in LANGUAGES:
        raise HTTPException(400, f"language_id must be one of {', '.join(LANGUAGES)}.")
    voice = DEFAULT_VOICE if payload.voice is None else payload.voice.strip()
    reference = {}
    if voice == "clone":
        if voice not in VOICES:
            raise HTTPException(400, "clone requires MING3_TTS_PROMPT_WAV and MING3_TTS_PROMPT_TEXT at startup.")
        reference = {"prompt_wav_path": PROMPT_WAV, "prompt_text": PROMPT_TEXT, "use_spk_emb": True}
    elif voice != "default":
        raise HTTPException(400, "Use voice=default or clone.")

    try:
        with inference_lock, torch.inference_mode():
            audio = tts.synthesize(
                task="MULTILINGUAL" if language in MULTILINGUAL_LANGUAGE_IDS else "TTS",
                language_id=language,
                text=payload.input.strip(),
                **reference,
            )
    except ValueError as exc:
        raise HTTPException(400, "Ming-3.0-TTS could not process the text or reference audio.") from exc
    if not audio.numel() or not torch.isfinite(audio).all():
        raise HTTPException(502, "Ming-3.0-TTS returned empty or invalid audio.")
    buffer = io.BytesIO()
    sf.write(buffer, audio.squeeze(0).cpu().float().numpy(), tts.sample_rate, format="WAV", subtype="PCM_16")
    return Response(
        content=buffer.getvalue(), media_type="audio/wav",
        headers={"x-openai-model": quote(MODEL_ID, safe="/:"), "x-openai-voice": voice},
    )
