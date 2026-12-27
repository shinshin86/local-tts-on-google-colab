from __future__ import annotations

import os
import subprocess
from pathlib import Path

from src.config import Settings
from src.runtime import popen, run, uv_pip_install, write_text


# Linux x86-64 wheel checked against neuphonic/neutts@508ae30ef672c0c523365d1671fbbd29851ada4d.
WHEEL = (
    "neutts[watermark] @ https://files.pythonhosted.org/packages/1a/12/"
    "829998f8c98b59d02ef16d8d37abf54298c004bf969e349a823a224c41ff/"
    "neutts-2.0.1-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
    "#sha256=fcd679b7a0c96fd3c76f417a00dfbf998758d9ea111354b85f90563f12f3c3d9"
)
MODEL = "neuphonic/neutts-mini-1"
REVISION = "0d00c58515ae2063ef41a9781a64005a0bab6ed0"
ACCESS_HELP = (
    f"Accept the terms and obtain access at https://huggingface.co/{MODEL}, then set a read token "
    "from that account in HF_TOKEN (enable notebook access in Colab Secrets or use an environment variable)."
)

# Check access even on cache hits. Never log Hub exceptions or persist credentials via login().
DOWNLOAD = """
import os
import sys
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

repo, revision, directory, *files = sys.argv[1:]
token = os.environ.pop("HF_TOKEN")
try:
    HfApi().auth_check(repo_id=repo, token=token)
    snapshot_download(repo, revision=revision, local_dir=directory, allow_patterns=files, token=token)
except HfHubHTTPError as exc:
    if isinstance(exc, GatedRepoError) or getattr(exc.response, "status_code", None) in (401, 403):
        sys.exit(10)
    raise
"""


def install(settings: Settings) -> dict:
    token = os.environ.pop("HF_TOKEN", "").strip()
    if not token:
        raise ValueError(ACCESS_HELP)
    wav = settings.neutts_mini_prompt_wav.strip()
    transcript = settings.neutts_mini_prompt_text.strip()
    if bool(wav) != bool(transcript) or (wav and not Path(wav).is_file()) or (
        settings.neutts_mini_default_voice == "clone" and not wav
    ):
        raise ValueError("For clone, provide a local --neutts-mini-prompt-wav and its --neutts-mini-prompt-text.")

    engine_dir = (settings.engines_dir / "neutts-mini-1").resolve()
    engine_dir.mkdir(parents=True, exist_ok=True)
    venv = engine_dir / ".venv"
    if not venv.exists():
        run(["uv", "venv", "--python", "3.12", str(venv)])
    python = venv / "bin" / "python"
    uv_pip_install(python, [
        "--index-url", "https://download.pytorch.org/whl/cpu",
        "torch==2.10.0+cpu", "torchaudio==2.10.0+cpu",
    ])
    uv_pip_install(python, [WHEEL, "huggingface-hub==1.7.2", "fastapi", "uvicorn"])

    model_dir = engine_dir / REVISION
    files = [
        "config.json", "neutts-backbone-q8_0.gguf", "neutts-decoder-q8_0.gguf",
        "japanese/*", "LICENSE", "THIRD_PARTY_NOTICES.md", "licenses/*",
    ]
    if wav:
        files.append("neutts-voice-encoder-q8_0.gguf")
    result = subprocess.run(
        [str(python), "-c", DOWNLOAD, MODEL, REVISION, str(model_dir), *files],
        env={**os.environ, "HF_TOKEN": token, "HF_DEBUG": "0", "HF_HUB_DISABLE_XET": "1"},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    if result.returncode == 10:
        raise RuntimeError(ACCESS_HELP)
    if result.returncode:
        raise RuntimeError("NeuTTS-Mini-1 download failed. Check connectivity and disk space. " + ACCESS_HELP)

    write_text(engine_dir / "app.py", settings.read_repo_text("src/apps/neutts_mini_app.py"))
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "OPENAI_MODEL_ID": settings.openai_model_id or "NeuTTS-Mini-1",
        "NEUTTS_MINI_MODEL_DIR": str(model_dir),
        "NEUTTS_MINI_LANGUAGE": settings.neutts_mini_language,
        "NEUTTS_MINI_DEFAULT_VOICE": settings.neutts_mini_default_voice,
        "NEUTTS_MINI_PROMPT_WAV": str(Path(wav).resolve()) if wav else "",
        "NEUTTS_MINI_PROMPT_TEXT": transcript,
    }
    log = settings.log_dir / "neutts-mini-1-uvicorn.log"
    proc = popen(
        [str(python), "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(settings.app_port)],
        cwd=str(engine_dir), env=env, log_path=log,
    )
    return {"proc": proc, "app_dir": engine_dir, "log_path": log}
