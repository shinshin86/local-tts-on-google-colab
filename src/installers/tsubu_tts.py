from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from src.config import Settings
from src.runtime import ensure_venv, popen, run, uv_pip_install, write_text


REVISION = "aff8c6dca8f4094919c431901ad62fe468e97e73"
FILES = (
    "src/engine.js", "src/awa/awa_g2p.wasm", "src/awa/awa-g2p-5kb.ag2u",
    "sasayaki.tsubu", "LICENSE", "NOTICE.txt", "src/awa/LICENSE",
)


def install(settings: Settings) -> dict:
    if not -6 <= settings.tsubu_tts_pitch <= 6:
        raise ValueError("--tsubu-tts-pitch must be between -6 and 6 semitones.")
    node = shutil.which("node")
    if not node:
        raise RuntimeError("tsubu-tts requires Node.js with WebAssembly support.")

    engine_dir = (settings.engines_dir / "tsubu-tts").resolve()
    engine_dir.mkdir(parents=True, exist_ok=True)
    repo = engine_dir / REVISION
    if not repo.exists():
        with tempfile.TemporaryDirectory(dir=engine_dir) as tmp:
            archive = Path(tmp) / "source.tar.gz"
            run(["curl", "-fsSL", "--retry", "3", "-o", str(archive),
                 f"https://codeload.github.com/852wa/tsubu-tts/tar.gz/{REVISION}"])
            prefix = f"tsubu-tts-{REVISION}"
            run(["tar", "-xzf", str(archive), "-C", tmp, *(f"{prefix}/{name}" for name in FILES)])
            (Path(tmp) / prefix).rename(repo)

    python = ensure_venv(engine_dir)
    uv_pip_install(python, ["fastapi", "uvicorn"])
    write_text(engine_dir / "app.py", settings.read_repo_text("src/apps/tsubu_tts_app.py"))
    worker = engine_dir / "worker.mjs"
    write_text(worker, settings.read_repo_text("src/apps/tsubu_tts_worker.mjs"))
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "OPENAI_MODEL_ID": settings.openai_model_id or "tsubu-tts",
        "TSUBU_TTS_NODE": node,
        "TSUBU_TTS_WORKER": str(worker),
        "TSUBU_TTS_DIR": str(repo),
        "TSUBU_TTS_PITCH": str(settings.tsubu_tts_pitch),
    }
    log = settings.log_dir / "tsubu-tts-uvicorn.log"
    proc = popen(
        [str(python), "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(settings.app_port)],
        cwd=str(engine_dir), env=env, log_path=log,
    )
    return {"proc": proc, "app_dir": engine_dir, "log_path": log}
