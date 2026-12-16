from __future__ import annotations

from src.config import Settings

from .irodori import install_runtime


# The upstream revision the DeNA PDD model cards were tested against
# (dena-ai/Irodori-TTS-v5-Small-PDD-4step / -2step). The app monkey-patches the
# DiT class and the Euler sampler of this runtime, so it is pinned separately
# from the Irodori-TTS-v5 engine.
IRODORI_V5_PDD_UPSTREAM_REF = "671c62b078acc6477662488d12da8e5814029e45"


def install(settings: Settings) -> dict:
    return install_runtime(
        settings,
        engine_dir_name="Irodori-TTS-v5-PDD",
        app_source="src/apps/irodori_v5_pdd_app.py",
        checkpoint=settings.irodori_v5_pdd_hf_checkpoint,
        codec_repo=settings.irodori_v5_pdd_codec_repo,
        model_precision=settings.irodori_v5_pdd_model_precision,
        codec_precision=settings.irodori_v5_pdd_codec_precision,
        engine_name="Irodori-TTS-v5-PDD",
        log_filename="irodori-v5-pdd-uvicorn.log",
        # The step count comes from the checkpoint; upstream num_steps is ignored.
        num_steps=None,
        prompt_wav=settings.irodori_v5_pdd_prompt_wav,
        default_voice=settings.irodori_v5_pdd_default_voice,
        default_instructions=settings.irodori_v5_pdd_default_instructions,
        prompt_flag="--irodori-v5-pdd-prompt-wav",
        upstream_ref=IRODORI_V5_PDD_UPSTREAM_REF,
        extra_env={
            "IRODORI_V5_DEFAULT_VOICE_CAPTION": settings.irodori_v5_pdd_voice_caption,
            "IRODORI_PDD_DECODER": settings.irodori_v5_pdd_decoder,
            "IRODORI_PDD_DECODER_REPO": settings.irodori_v5_pdd_decoder_repo,
        },
        extra_files={"irodori_v5_app_shared.py": "src/apps/irodori_v5_app.py"},
    )
