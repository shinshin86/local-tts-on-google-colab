from __future__ import annotations

import os

from src.config import Settings
from src.runtime import ensure_git_clone, popen, run, uv_pip_install, write_text

# Upstream main became v5-only on 2026-12-08 ("Release Irodori-TTS v5 Small").
# The v4.1-and-earlier runtime that every v1-v4.1 checkpoint here needs lives at
# the `v4` tag, so pin it instead of tracking main.
IRODORI_V4_UPSTREAM_REF = "v4"


def install_runtime(
    settings: Settings,
    *,
    engine_dir_name: str,
    app_source: str,
    checkpoint: str,
    codec_repo: str,
    model_precision: str,
    codec_precision: str,
    engine_name: str,
    log_filename: str,
    num_steps: int | None = 40,
    prompt_wav: str = "",
    default_voice: str = "default",
    default_instructions: str = "",
    instructions_enabled: bool = True,
    prompt_flag: str = "--irodori-prompt-wav",
    upstream_ref: str = IRODORI_V4_UPSTREAM_REF,
    extra_env: dict[str, str] | None = None,
    extra_files: dict[str, str] | None = None,
) -> dict:
    repo_dir = settings.engines_dir / engine_dir_name
    ensure_git_clone("https://github.com/Aratako/Irodori-TTS", repo_dir)
    if upstream_ref:
        # Pin the upstream runtime so reused Colab workspaces do not silently
        # run an older or newer, incompatible clone (v4 tag for v1-v4.1, a
        # specific commit for v4-Large, the v5 release for v5).
        run(["git", "fetch", "--depth", "1", "origin", upstream_ref], cwd=str(repo_dir))
        run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=str(repo_dir))
    if app_source not in {
        "src/apps/irodori_app.py",
        "src/apps/irodori_v5_app.py",
        "src/apps/irodori_v5_pdd_app.py",
    }:
        write_text(
            repo_dir / "irodori_app_shared.py",
            settings.read_repo_text("src/apps/irodori_app.py"),
        )
    for dest_name, source in (extra_files or {}).items():
        write_text(repo_dir / dest_name, settings.read_repo_text(source))
    write_text(repo_dir / "app.py", settings.read_repo_text(app_source))
    # Follow upstream's supported NVIDIA environment so uv resolves CUDA wheels.
    run(["uv", "sync", "--extra", "cu128"], cwd=str(repo_dir))
    python_bin = repo_dir / ".venv" / "bin" / "python"
    uv_pip_install(
        python_bin,
        ["fastapi", "uvicorn", "huggingface_hub"],
        cwd=str(repo_dir),
    )
    uv_pip_install(
        python_bin,
        ["git+https://github.com/facebookresearch/dacvae.git"],
        cwd=str(repo_dir),
    )
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "IRODORI_HF_CHECKPOINT": checkpoint,
        "IRODORI_CODEC_REPO": codec_repo,
        "IRODORI_MODEL_PRECISION": model_precision,
        "IRODORI_CODEC_PRECISION": codec_precision,
        "IRODORI_ENGINE_NAME": engine_name,
        "IRODORI_NUM_STEPS": "" if num_steps is None else str(num_steps),
        "IRODORI_PROMPT_WAV": prompt_wav,
        "IRODORI_DEFAULT_VOICE": default_voice,
        "IRODORI_DEFAULT_INSTRUCTIONS": default_instructions,
        "IRODORI_INSTRUCTIONS_ENABLED": "1" if instructions_enabled else "0",
        "IRODORI_PROMPT_FLAG": prompt_flag,
        "OPENAI_MODEL_ID": settings.openai_model_id or checkpoint,
        **(extra_env or {}),
    }
    log_path = settings.log_dir / log_filename
    proc = popen(
        [
            str(repo_dir / ".venv" / "bin" / "uvicorn"),
            "app:app",
            "--host",
            "0.0.0.0",
            "--port",
            str(settings.app_port),
            "--log-level",
            "debug",
            "--access-log",
        ],
        cwd=str(repo_dir),
        env=env,
        log_path=log_path,
    )
    return {"proc": proc, "app_dir": repo_dir, "log_path": log_path}


def install(settings: Settings) -> dict:
    return install_runtime(
        settings,
        engine_dir_name="Irodori-TTS",
        app_source="src/apps/irodori_app.py",
        checkpoint=settings.irodori_hf_checkpoint,
        codec_repo=settings.irodori_codec_repo,
        model_precision=settings.irodori_model_precision,
        codec_precision=settings.irodori_codec_precision,
        engine_name="Irodori-TTS",
        log_filename="irodori-uvicorn.log",
        num_steps=40,
        prompt_wav=settings.irodori_prompt_wav,
        default_voice=settings.irodori_default_voice,
    )
