from __future__ import annotations

import os

from src.config import Settings
from src.runtime import popen, run, uv_pip_install, write_text


MODEL = "SakanaAI/longtail-tts"
REVISION = "3b3882787e4ca1bf8ee3d2768d42c7f34fcd37b2"


def install(settings: Settings) -> dict:
    if not 1 <= settings.longtail_tts_max_new_tokens <= 2048:
        raise ValueError("--longtail-tts-max-new-tokens must be between 1 and 2048.")
    if not 0 <= settings.longtail_tts_seed <= 2**32 - 1:
        raise ValueError("--longtail-tts-seed must be between 0 and 4294967295.")

    engine_dir = (settings.engines_dir / "longtail-tts").resolve()
    engine_dir.mkdir(parents=True, exist_ok=True)
    venv = engine_dir / ".venv"
    if not venv.exists():
        run(["uv", "venv", "--python", "3.12", str(venv)])
    python = venv / "bin" / "python"
    uv_pip_install(python, [
        "--index-url", "https://download.pytorch.org/whl/cu128",
        "torch==2.10.0+cu128", "torchaudio==2.10.0+cu128",
    ])
    # Use Qwen's CustomVoice API with the exported speaker and bundled speech tokenizer.
    uv_pip_install(python, [
        "qwen-tts==0.1.1", "transformers==4.57.3", "huggingface-hub==0.36.2",
        "safetensors==0.7.0", "numpy==2.2.6", "librosa==0.11.0", "soundfile==0.13.1",
        "fastapi", "uvicorn",
    ])
    model_dir = engine_dir / REVISION
    run([
        str(python), "-c",
        "import sys; from huggingface_hub import snapshot_download; "
        "snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=sys.argv[4:])",
        MODEL, REVISION, str(model_dir), "*.json", "merges.txt", "model.safetensors",
        "speech_tokenizer/*", "LICENSE", "NOTICE", "README.md",
    ])
    write_text(engine_dir / "app.py", settings.read_repo_text("src/apps/longtail_tts_app.py"))
    log = settings.log_dir / "longtail-tts-uvicorn.log"
    proc = popen(
        [str(python), "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(settings.app_port)],
        cwd=str(engine_dir),
        env={
            **os.environ,
            "PYTHONUNBUFFERED": "1",
            "OPENAI_MODEL_ID": settings.openai_model_id or "LongTail-TTS",
            "LONGTAIL_TTS_MODEL_DIR": str(model_dir),
            "LONGTAIL_TTS_MAX_NEW_TOKENS": str(settings.longtail_tts_max_new_tokens),
            "LONGTAIL_TTS_SEED": str(settings.longtail_tts_seed),
        },
        log_path=log,
    )
    return {"proc": proc, "app_dir": engine_dir, "log_path": log}
