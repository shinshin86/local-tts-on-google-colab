from __future__ import annotations

from src.config import Settings

from .irodori import install_runtime


# Upstream "Release Irodori-TTS v5 Small" commit. v5 rewrote the runtime
# (separate Voice / Style captions, tags, continuation) and dropped support for
# v4.1-and-earlier checkpoints, so this engine pins its own revision.
IRODORI_V5_UPSTREAM_REF = "2cb61fbec0594815809cb59ed01487b1c7157060"


def install(settings: Settings) -> dict:
    return install_runtime(
        settings,
        engine_dir_name="Irodori-TTS-v5",
        app_source="src/apps/irodori_v5_app.py",
        checkpoint=settings.irodori_v5_hf_checkpoint,
        codec_repo=settings.irodori_v5_codec_repo,
        model_precision=settings.irodori_v5_model_precision,
        codec_precision=settings.irodori_v5_codec_precision,
        engine_name="Irodori-TTS-v5",
        log_filename="irodori-v5-uvicorn.log",
        num_steps=settings.irodori_v5_num_steps,
        prompt_wav=settings.irodori_v5_prompt_wav,
        default_voice=settings.irodori_v5_default_voice,
        default_instructions=settings.irodori_v5_default_instructions,
        prompt_flag="--irodori-v5-prompt-wav",
        upstream_ref=IRODORI_V5_UPSTREAM_REF,
        extra_env={
            "IRODORI_V5_DEFAULT_VOICE_CAPTION": settings.irodori_v5_voice_caption,
        },
    )
