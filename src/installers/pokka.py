from __future__ import annotations

import os
from pathlib import Path

from src.config import Settings
from src.runtime import popen, run, uv_pip_install, write_text


# pokka-tts[cjk] 1.0.8, checked against bgub/pokka@6a4f6f812abaf599062b551a53387ab70b23e760.
WHEEL = (
    "pokka-tts[cjk] @ https://files.pythonhosted.org/packages/f7/94/"
    "dde6c667eccee28fd6206aa2a284f6a2330b9164ef525bdfe55b200967bd/"
    "pokka_tts-1.0.8-cp312-abi3-manylinux_2_28_x86_64.whl"
    "#sha256=21b5782c9789a1b02bcdea8573b8ac9063f921936f8862aa3816de1de5ffd909"
)
MODEL = "bgub/pokka"
REVISION = "b446ce463298e0b45565b8885c6ab5d74b5e141e"
BUNDLES = {"pokka": "pokka-q8", "mini": "pokka-mini-q8"}


def install(settings: Settings) -> dict:
    variant = settings.pokka_variant
    bundle = BUNDLES[variant]
    wav = settings.pokka_prompt_wav.strip()
    if (wav and not Path(wav).is_file()) or (not wav and settings.pokka_default_voice == "clone"):
        raise ValueError("For clone, provide an authorized local WAV via --pokka-prompt-wav.")

    engine_dir = (settings.engines_dir / "pokka").resolve()
    engine_dir.mkdir(parents=True, exist_ok=True)
    venv = engine_dir / ".venv"
    if not venv.exists():
        run(["uv", "venv", "--python", "3.12", str(venv)])
    python = venv / "bin" / "python"
    uv_pip_install(python, [WHEEL, "pyopenjtalk-plus==0.4.1.post11", "fastapi", "uvicorn"])

    model_dir = engine_dir / REVISION
    run([
        str(python), "-c",
        "import sys; from huggingface_hub import snapshot_download; "
        "snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=sys.argv[4:])",
        MODEL, REVISION, str(model_dir), f"{bundle}/*", "LICENSE", "docs/voice-attribution.md",
    ])
    write_text(engine_dir / "app.py", settings.read_repo_text("src/apps/pokka_app.py"))
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "OPENAI_MODEL_ID": settings.openai_model_id or "Pokka",
        "POKKA_MODEL_DIR": str(model_dir / bundle),
        "POKKA_VARIANT": variant,
        "POKKA_LANGUAGE": settings.pokka_language,
        "POKKA_DEFAULT_VOICE": settings.pokka_default_voice,
        "POKKA_PROMPT_WAV": str(Path(wav).resolve()) if wav else "",
    }
    log = settings.log_dir / "pokka-uvicorn.log"
    proc = popen(
        [str(python), "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(settings.app_port)],
        cwd=str(engine_dir), env=env, log_path=log,
    )
    return {"proc": proc, "app_dir": engine_dir, "log_path": log}
