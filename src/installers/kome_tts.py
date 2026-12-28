from __future__ import annotations

import os
import re
import shutil

from src.config import Settings
from src.runtime import ensure_venv, popen, run, uv_pip_install, write_text


UPSTREAM_COMMIT = "244108d8cb5993b39b908f722d8a200032b3c92a"
TARBALL_URL = f"https://codeload.github.com/satoru-net/kome-tts/tar.gz/{UPSTREAM_COMMIT}"


def ensure_supported_node() -> None:
    node_path = shutil.which("node")
    version = run([node_path, "--version"], capture_output=True).stdout.strip() if node_path else "none"
    match = re.match(r"^v(\d+)\.(\d+)", version)
    if not match or (int(match.group(1)), int(match.group(2))) < (20, 12):
        raise RuntimeError(f"kome-tts requires Node.js 20.12+; found {version}.")
    print(f"kome-tts Node.js: {version}")


def install(settings: Settings) -> dict:
    engine_dir = settings.engines_dir / "kome-tts"
    # Code and weights both live in the repository, so the pinned commit covers everything.
    upstream_dir = engine_dir / f"upstream-{UPSTREAM_COMMIT[:12]}"
    engine_dir.mkdir(parents=True, exist_ok=True)

    ensure_supported_node()
    if not (upstream_dir / "standalone/kome.wasm").exists():
        upstream_dir.mkdir(parents=True, exist_ok=True)
        tarball = engine_dir / "upstream.tar.gz"
        run(["curl", "-fsSL", "-o", str(tarball), TARBALL_URL])
        run(["tar", "-xzf", str(tarball), "-C", str(upstream_dir), "--strip-components=1"])

    python_bin = ensure_venv(engine_dir)
    uv_pip_install(python_bin, ["fastapi", "uvicorn"])
    write_text(engine_dir / "app.py", settings.read_repo_text("src/apps/kome_tts_app.py"))
    worker_path = engine_dir / "worker.mjs"
    write_text(worker_path, settings.read_repo_text("src/apps/kome_tts_worker.mjs"))

    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "OPENAI_MODEL_ID": settings.openai_model_id or "kome-tts",
        "KOME_TTS_WORKER": str(worker_path),
        "KOME_TTS_UPSTREAM_DIR": str(upstream_dir),
        "KOME_TTS_DEFAULT_VOICE": settings.kome_tts_default_voice,
    }
    log_path = settings.log_dir / "kome-tts-uvicorn.log"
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
