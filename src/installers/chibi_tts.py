from __future__ import annotations

import os

from src.config import Settings
from src.runtime import ensure_venv, popen, run, uv_pip_install, write_text


CHIBI_TTS = (
    "chibi-tts @ git+https://github.com/simulacra-inc/chibi-tts.git"
    "@3434ee5d6ce0ce844a524ae7e73387c321b34867"
)
CHIBI_YOMI = (
    "chibi-yomi @ git+https://github.com/simulacra-inc/chibi-yomi.git"
    "@14a55e047fb4457ca527c20e04637280786b8268"
)
YOMI_MODEL = ("simulacra-inc/chibi-yomi", "d76d99c3c193db5bdd3086cb1723e80fb70749fd")
# Checkpoints in the chibi_tts Python format, pinned. GGUF-only voices need chibi-runtime and do not load here.
MODELS = {
    "simulacra-inc/chibi-tts": "f1d97065f3bd87586e2af41aef24e9acc8569c95",
    "tlano/chibi-tts-torano": "1e79e7cfd78126bb22f2d6375e65f4ef5cbd86d0",
    "pipolll/chibi-tts-shitora": "9a7f2e890ed236de2a832d7aa3c6ae389b14da1e",
    "AILogDev/chibi-tts-ailog": "c40de7f23ed963e0195401d69d13c51a4cd90839",
}
DOWNLOAD = (
    "import sys; from huggingface_hub import snapshot_download; "
    "snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=sys.argv[4:])"
)


def install(settings: Settings) -> dict:
    model = settings.chibi_tts_model
    if model not in MODELS:
        raise RuntimeError(f"Unsupported --chibi-tts-model: {model}. Choose one of {sorted(MODELS)}.")

    engine_dir = settings.engines_dir / "chibi-tts"
    engine_dir.mkdir(parents=True, exist_ok=True)
    python_bin = ensure_venv(engine_dir)
    uv_pip_install(
        python_bin,
        ["--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.9.1+cpu"],
    )
    # chibi-tts points uv at chibi-yomi's main branch; --no-sources keeps the pinned commit instead.
    uv_pip_install(
        python_bin,
        ["--no-sources", CHIBI_YOMI, CHIBI_TTS, "fastapi", "uvicorn", "soundfile", "huggingface-hub"],
    )

    models_dir = engine_dir / "models"
    model_dir = models_dir / model.replace("/", "--")
    yomi_dir = models_dir / "chibi-yomi"
    run(
        [
            str(python_bin), "-c", DOWNLOAD, model, MODELS[model], str(model_dir),
            "model.safetensors", "config.json", "LICENSE", "NOTICE",
        ]
    )
    run(
        [
            str(python_bin), "-c", DOWNLOAD, *YOMI_MODEL, str(yomi_dir),
            "model.safetensors", "config.json", "words.tsv",
        ]
    )

    write_text(engine_dir / "app.py", settings.read_repo_text("src/apps/chibi_tts_app.py"))
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "OPENAI_MODEL_ID": settings.openai_model_id or "chibi-tts",
        "CHIBI_TTS_MODEL_DIR": str(model_dir),
        "CHIBI_YOMI_DIR": str(yomi_dir),
        "CHIBI_TTS_DEFAULT_VOICE": settings.chibi_tts_default_voice,
    }
    log_path = settings.log_dir / "chibi-tts-uvicorn.log"
    proc = popen(
        [
            str(python_bin), "-m", "uvicorn", "app:app",
            "--host", "0.0.0.0", "--port", str(settings.app_port), "--log-level", "info",
        ],
        cwd=str(engine_dir),
        env=env,
        log_path=log_path,
    )
    return {"proc": proc, "app_dir": engine_dir, "log_path": log_path}
