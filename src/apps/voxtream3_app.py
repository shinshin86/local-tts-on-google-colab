from __future__ import annotations

import io
import json
import os
from pathlib import Path
from threading import Lock
from urllib.parse import quote

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict
from voxtream.generator import SpeechGenerator, SpeechGeneratorConfig
from voxtream.resources import find_file


MODEL_ID = os.environ.get("OPENAI_MODEL_ID", "VoXtream3")
LANGUAGE = os.environ["VOXTREAM3_LANGUAGE"]
DEFAULT_VOICE = os.environ["VOXTREAM3_DEFAULT_VOICE"]
PROMPT_WAV = os.environ["VOXTREAM3_PROMPT_WAV"]
PROMPTS_DIR = Path(os.environ["VOXTREAM3_PROMPTS_DIR"])
PROMPTS = {"ja-female": PROMPTS_DIR / "ja/female.flac", "ja-male": PROMPTS_DIR / "ja/male.flac"}
if PROMPT_WAV:
    PROMPTS["clone"] = Path(PROMPT_WAV)
if DEFAULT_VOICE not in PROMPTS:
    raise ValueError("Set VOXTREAM3_PROMPT_WAV at startup to use clone.")

with open(find_file("configs/generator.json"), encoding="utf-8") as file:
    config = SpeechGeneratorConfig(**json.load(file))
with open(find_file("configs/speaking_rate.json"), encoding="utf-8") as file:
    rates = json.load(file)
config.model_repo = os.environ["VOXTREAM3_MODEL_DIR"]
config.spk_enc_repo = "PalabraAI/redimnet2:" + os.environ["VOXTREAM3_ENCODER_REVISION"]
config.gguf = False
config.enhance_prompt = False
config.cache_prompt = False
for name, path in PROMPTS.items():
    try:
        info = sf.info(path)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Cannot read the {name} reference. Check the local recording.") from exc
    if info.duration < config.min_prompt_sec:
        raise ValueError(f"The {name} reference is too short. Use 3–15 seconds of clear speech.")

if not torch.cuda.is_available():
    raise RuntimeError("VoXtream3 requires a Colab GPU runtime for this configuration.")
tts = SpeechGenerator(config, rates, compile=False)
LANGUAGES = list(tts.languages)
inference_lock = Lock()

app = FastAPI(title="VoXtream3 OpenAI Compatible TTS")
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
    return {"ok": True, "engine": "VoXtream3", "model": MODEL_ID, "default_voice": DEFAULT_VOICE,
            "language": LANGUAGE, "languages": LANGUAGES, "weights_license": "CC-BY-NC-4.0"}


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]}


@app.get("/v1/voices")
def list_voices():
    return {"object": "list", "data": [{"id": name, "object": "voice"} for name in PROMPTS]}


@app.post("/v1/audio/speech")
def audio_speech(payload: AudioSpeechRequest):
    if payload.model_extra:
        raise HTTPException(400, "Unsupported fields. Configure reference audio only at startup.")
    if payload.response_format.lower() != "wav" or payload.speed != 1.0:
        raise HTTPException(400, "Use WAV output and speed=1.0. VoXtream3 uses syllables per second internally.")
    if not payload.input.strip():
        raise HTTPException(400, "Input text is required.")
    language = payload.language.strip().lower()
    if language not in LANGUAGES:
        raise HTTPException(400, "Unsupported text language. See the languages list at /.")
    voice = "default" if payload.voice is None else payload.voice.strip()
    if voice == "default":
        voice = DEFAULT_VOICE
    if voice == "clone" and voice not in PROMPTS:
        raise HTTPException(400, "Set VOXTREAM3_PROMPT_WAV at startup to use clone.")
    if voice not in PROMPTS:
        raise HTTPException(400, "Unknown voice. See /v1/voices.")

    try:
        with inference_lock:
            frames = [
                frame.copy() for frame, _ in tts.generate_stream(
                    prompt_audio_path=PROMPTS[voice], text=payload.input.strip(), language=language,
                )
            ]
    except ValueError as exc:
        raise HTTPException(400, "Check the input text, language and reference recording.") from exc
    if not frames:
        raise HTTPException(502, "VoXtream3 returned no audio.")
    audio = np.concatenate(frames)
    if not audio.size or not np.isfinite(audio).all():
        raise HTTPException(502, "VoXtream3 returned empty or invalid audio.")
    buffer = io.BytesIO()
    sf.write(buffer, audio, config.mimi_sr, format="WAV", subtype="PCM_16")
    return Response(
        content=buffer.getvalue(), media_type="audio/wav",
        headers={"x-openai-model": quote(MODEL_ID, safe="/:"), "x-openai-voice": voice},
    )
