from __future__ import annotations

import os
import tempfile
from pathlib import Path

from src.config import Settings
from src.runtime import popen, run, uv_pip_install, write_text


CODE_REVISION = "c88c023ea6ccc08fd1e7a1d289cb6246c21deff1"
MODEL = "inclusionAI/Ming-3.0-tts-0.5B"
MODEL_REVISION = "ffd36ab5764c39c7e5565dfed66a3aeeced58ab9"


def install(settings: Settings) -> dict:
    wav = settings.ming3_tts_prompt_wav.strip()
    transcript = settings.ming3_tts_prompt_text.strip()
    if bool(wav) != bool(transcript) or (wav and not Path(wav).is_file()):
        raise ValueError("Provide both a local --ming3-tts-prompt-wav and its --ming3-tts-prompt-text.")

    engine_dir = (settings.engines_dir / "ming3-tts").resolve()
    engine_dir.mkdir(parents=True, exist_ok=True)
    repo = engine_dir / CODE_REVISION
    if not repo.exists():
        with tempfile.TemporaryDirectory(dir=engine_dir) as tmp:
            archive = Path(tmp) / "source.tar.gz"
            run(["curl", "-fsSL", "--retry", "3", "-o", str(archive),
                 f"https://codeload.github.com/inclusionAI/Ming-3.0-tts/tar.gz/{CODE_REVISION}"])
            run(["tar", "-xzf", str(archive), "-C", tmp])
            (Path(tmp) / f"Ming-3.0-tts-{CODE_REVISION}").rename(repo)

    # Match the dense model's Docker runtime. Tiny and Ming-omni use different stacks.
    venv = engine_dir / ".venv"
    if not venv.exists():
        run(["uv", "venv", "--python", "3.11", str(venv)])
    python = venv / "bin" / "python"
    uv_pip_install(python, [
        "--index-url", "https://download.pytorch.org/whl/cu124",
        "torch==2.6.0+cu124", "torchaudio==2.6.0+cu124",
    ])
    uv_pip_install(python, ["-r", str(repo / "requirements.txt"), "fastapi", "uvicorn"])

    model_dir = engine_dir / MODEL_REVISION
    run([
        str(python), "-c",
        "import sys; from huggingface_hub import snapshot_download; "
        "snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=sys.argv[4:])",
        MODEL, MODEL_REVISION, str(model_dir), "*.json", "merges.txt", "model.safetensors", "campplus.onnx", "LICENSE",
    ])
    write_text(engine_dir / "app.py", settings.read_repo_text("src/apps/ming3_tts_app.py"))
    env = {
        **os.environ,
        "PYTHONPATH": str(repo),
        "PYTHONUNBUFFERED": "1",
        "OPENAI_MODEL_ID": settings.openai_model_id or "Ming-3.0-TTS",
        "MING3_TTS_MODEL_DIR": str(model_dir),
        "MING3_TTS_LANGUAGE_ID": settings.ming3_tts_language_id,
        "MING3_TTS_DEFAULT_VOICE": settings.ming3_tts_default_voice,
        "MING3_TTS_PROMPT_WAV": str(Path(wav).resolve()) if wav else "",
        "MING3_TTS_PROMPT_TEXT": transcript,
    }
    log = settings.log_dir / "ming3-tts-uvicorn.log"
    proc = popen(
        [str(python), "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", str(settings.app_port)],
        cwd=str(engine_dir), env=env, log_path=log,
    )
    return {"proc": proc, "app_dir": engine_dir, "log_path": log}
