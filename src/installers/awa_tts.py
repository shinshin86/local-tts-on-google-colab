from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from src.config import Settings
from src.runtime import popen, run, uv_pip_install, write_text


REVISION = "af1a0b2173c25994cdaa5096a0d455ed5d60714e"
VOICE_MODELS = {"awa-voice-2kb": "awa-voice-2kb.k2fn", "awa-voice-2kb-s1": "awa-voice-2kb-s1.k2fn"}
G2P_MODELS = {"5kb": "awa-g2p-5kb.ag2u", "6kb": "awa-g2p.ag2u"}


def build(repo: Path) -> None:
    # GNU Make has a built-in CXX, so the upstream CXX ?= clang++ may not take effect.
    # Build the two native targets with their actual C++20 and -Oz flags.
    targets = ["awa-tts", "awa-g2p"]
    if shutil.which("make") and shutil.which("strip"):
        for compiler in ("clang++", "g++"):
            if shutil.which(compiler):
                result = run(["make", "-B", f"CXX={compiler}", *targets], cwd=repo, check=False)
                if result.returncode == 0:
                    return
    run(["apt-get", "-qq", "update"])
    run(["apt-get", "-qq", "-y", "install", "clang", "make", "binutils"])
    run(["make", "-B", "CXX=/usr/bin/clang++", *targets], cwd=repo)


def install(settings: Settings) -> dict:
    engine_dir = (settings.engines_dir / "awa-tts").resolve()
    engine_dir.mkdir(parents=True, exist_ok=True)
    repo = engine_dir / REVISION
    # Publish a cache entry only after both binaries have built successfully.
    if not repo.exists():
        with tempfile.TemporaryDirectory(dir=engine_dir) as tmp:
            archive = Path(tmp) / "source.tar.gz"
            run(["curl", "-fsSL", "--retry", "3", "-o", str(archive),
                 f"https://codeload.github.com/sizumita/awa-tts/tar.gz/{REVISION}"])
            run(["tar", "-xzf", str(archive), "-C", tmp])
            source = Path(tmp) / f"awa-tts-{REVISION}"
            build(source)
            source.rename(repo)

    venv = engine_dir / ".venv"
    if not venv.exists():
        run(["uv", "venv", "--python", "3.12", str(venv)])
    python = venv / "bin" / "python"
    uv_pip_install(python, ["fastapi", "uvicorn"])
    write_text(engine_dir / "app.py", settings.read_repo_text("src/apps/awa_tts_app.py"))
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "OPENAI_MODEL_ID": settings.openai_model_id or "awa-tts",
        "AWA_TTS_DIR": str(repo),
        "AWA_TTS_VOICE_MODEL": str(repo / "models" / VOICE_MODELS[settings.awa_tts_voice_model]),
        "AWA_TTS_G2P_MODEL": str(repo / "models" / G2P_MODELS[settings.awa_tts_g2p_model]),
    }
    log = settings.log_dir / "awa-tts-uvicorn.log"
    proc = popen(
        [str(python), "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(settings.app_port)],
        cwd=str(engine_dir), env=env, log_path=log,
    )
    return {"proc": proc, "app_dir": engine_dir, "log_path": log}
