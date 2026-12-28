from __future__ import annotations

import os

from src.config import Settings
from src.runtime import popen, run, uv_pip_install, write_text


# KittenML/KittenTTS@7dbd28f8d5183a2c1657675977813c91fb6d2c0c, kittenml 0.9.9
WHEEL = (
    "kittenml[ja] @ https://files.pythonhosted.org/packages/4f/3c/"
    "3f05a4ba58a723e715ba5608b87bfc6a507bb49a4648a5ca31e1d2799553/kittenml-0.9.9-py3-none-any.whl"
    "#sha256=f8afc1144971647a88d1529f19608306a2c8540b30e7d74a1fb64f3fd2dab431"
)
MODEL = "KittenML/kitten-tts-2-mini"
REVISION = "8e89ae2a718ee4bb893c67d67657e520e6112faf"
GRAPHS = {"int8": "kitten_tts_2_mini.onnx", "int4": "kitten_tts_2_mini_int4.onnx"}


def install(settings: Settings) -> dict:
    engine_dir = (settings.engines_dir / "kitten-tts-2-mini").resolve()
    engine_dir.mkdir(parents=True, exist_ok=True)
    venv = engine_dir / ".venv"
    if not venv.exists():
        run(["uv", "venv", "--python", "3.12", str(venv)])
    python = venv / "bin" / "python"
    # ONNX runs the speech model. The English BART phonemizer uses Torch.
    uv_pip_install(python, [
        "--index-url", "https://download.pytorch.org/whl/cpu",
        "torch==2.10.0+cpu", "torchaudio==2.10.0+cpu",
    ])
    uv_pip_install(python, [
        WHEEL, "onnxruntime>=1.20", "misaki==0.9.4", "spacy>=3.8,<3.9",
        "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl",
        "fastapi", "uvicorn",
    ])
    model_dir = engine_dir / REVISION
    weights = settings.kitten_tts2_mini_weights
    run([
        str(python), "-c",
        "import sys; from huggingface_hub import snapshot_download; "
        "snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=sys.argv[4:])",
        MODEL, REVISION, str(model_dir), GRAPHS[weights], "config.json", "vocab.json", "voices_*.npz", "g2p/*", "README.md",
    ])
    write_text(engine_dir / "app.py", settings.read_repo_text("src/apps/kitten_tts2_mini_app.py"))
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "OPENAI_MODEL_ID": settings.openai_model_id or "KittenTTS-2-Mini",
        "KITTEN_TTS2_MINI_MODEL_DIR": str(model_dir),
        "KITTEN_TTS2_MINI_WEIGHTS": weights,
        "KITTEN_TTS2_MINI_DEFAULT_VOICE": settings.kitten_tts2_mini_default_voice,
    }
    log = settings.log_dir / "kitten-tts-2-mini-uvicorn.log"
    proc = popen(
        [str(python), "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(settings.app_port)],
        cwd=str(engine_dir), env=env, log_path=log,
    )
    return {"proc": proc, "app_dir": engine_dir, "log_path": log}
