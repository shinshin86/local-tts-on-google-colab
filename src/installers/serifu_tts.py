from __future__ import annotations

import os

from src.config import Settings
from src.runtime import popen, run, uv_pip_install, write_text


MODEL = "erlidev/serifu-tts"
REVISION = "543ccd5c647bf3d3bd1caba38d334b9536131ab6"


def install(settings: Settings) -> dict:
    if settings.serifu_tts_seed < 0:
        raise ValueError("--serifu-tts-seed must be a non-negative integer.")
    engine_dir = (settings.engines_dir / "serifu-tts").resolve()
    engine_dir.mkdir(parents=True, exist_ok=True)
    venv = engine_dir / ".venv"
    if not venv.exists():
        run(["uv", "venv", "--python", "3.12", str(venv)])
    python = venv / "bin" / "python"
    # The reading and accent networks were trained on this exact Haqumei version.
    uv_pip_install(python, [
        "haqumei==0.12.4", "numpy==2.3.5", "onnxruntime==1.24.4",
        "huggingface-hub==1.7.2", "fastapi", "uvicorn",
    ])
    model_dir = engine_dir / REVISION
    run([
        str(python), "-c",
        "import sys; from huggingface_hub import snapshot_download; "
        "snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=sys.argv[4:])",
        MODEL, REVISION, str(model_dir), "config.json", "models/*", "reference/*.py", "LICENSE", "README.md",
    ])
    write_text(engine_dir / "app.py", settings.read_repo_text("src/apps/serifu_tts_app.py"))
    env = {
        **os.environ,
        "PYTHONPATH": str(model_dir / "reference"),
        "PYTHONUNBUFFERED": "1",
        "OPENAI_MODEL_ID": settings.openai_model_id or "Serifu-TTS",
        "SERIFU_TTS_DEFAULT_VOICE": settings.serifu_tts_default_voice,
        "SERIFU_TTS_SEED": str(settings.serifu_tts_seed),
    }
    log = settings.log_dir / "serifu-tts-uvicorn.log"
    proc = popen(
        [str(python), "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(settings.app_port)],
        cwd=str(engine_dir), env=env, log_path=log,
    )
    return {"proc": proc, "app_dir": engine_dir, "log_path": log}
