from __future__ import annotations

import io
import os
from threading import Lock
from urllib.parse import quote

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict
from qwen_tts import Qwen3TTSModel


MODEL_ID = os.environ.get("OPENAI_MODEL_ID", "LongTail-TTS")
SPEAKER = "ref_audio"
SEED = int(os.environ["LONGTAIL_TTS_SEED"])
MAX_NEW_TOKENS = int(os.environ["LONGTAIL_TTS_MAX_NEW_TOKENS"])
CREDIT = "AI-generated speech using LongTail-TTS by Sakana AI"
inference_lock = Lock()

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise RuntimeError("LongTail-TTS requires a CUDA GPU with BF16 support, such as an L4.")
tts = Qwen3TTSModel.from_pretrained(
    os.environ["LONGTAIL_TTS_MODEL_DIR"], device_map="cuda:0", dtype=torch.bfloat16,
)
if tts.get_supported_speakers() != [SPEAKER]:
    raise RuntimeError("Expected the LongTail-TTS CustomVoice checkpoint with its built-in ref_audio speaker.")

app = FastAPI(title="LongTail-TTS by Sakana AI (non-commercial use only)")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["x-openai-model", "x-openai-voice", "x-audio-attribution"],
)


class AudioSpeechRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = MODEL_ID
    input: str
    voice: str | None = None
    response_format: str = "wav"
    speed: float = 1.0


@app.get("/")
def root():
    return {
        "ok": True, "engine": "LongTail-TTS", "model": MODEL_ID, "default_voice": SPEAKER,
        "attribution": CREDIT, "usage": "Non-commercial only. Do not share the URL or provide third-party access.",
    }


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "Sakana AI"}]}


@app.get("/v1/voices")
def list_voices():
    return {"object": "list", "data": [{"id": SPEAKER, "object": "voice", "language": "ja"}]}


@app.post("/v1/audio/speech")
def audio_speech(payload: AudioSpeechRequest):
    if payload.model_extra:
        raise HTTPException(400, "Unsupported fields. LongTail-TTS does not accept references or voice cloning.")
    if payload.response_format.lower() != "wav" or payload.speed != 1.0:
        raise HTTPException(400, "LongTail-TTS requires WAV output and speed=1.0.")
    if not payload.input.strip():
        raise HTTPException(400, "Input text is required.")
    if payload.voice is not None and payload.voice.strip() not in ("default", SPEAKER):
        raise HTTPException(400, "Use default or ref_audio. LongTail-TTS has one voice and cannot clone voices.")

    # Preserve full-width digits as in upstream make_prompt. Their embeddings are tied to ASCII digits.
    with inference_lock, torch.inference_mode():
        torch.manual_seed(SEED)
        wavs, rate = tts.generate_custom_voice(
            text=payload.input, speaker=SPEAKER, language="Auto", instruct="", non_streaming_mode=True,
            max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=0.9, top_k=50, top_p=1.0,
            repetition_penalty=1.05,
        )
    if len(wavs) != 1 or rate != 24000:
        raise HTTPException(502, "Expected one 24 kHz waveform from LongTail-TTS.")
    audio = np.asarray(wavs[0]).squeeze()
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise HTTPException(502, "LongTail-TTS returned invalid audio.")
    buffer = io.BytesIO()
    sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
    return Response(
        content=buffer.getvalue(), media_type="audio/wav",
        headers={"x-openai-model": quote(MODEL_ID, safe="/:"), "x-openai-voice": SPEAKER,
                 "x-audio-attribution": CREDIT},
    )
