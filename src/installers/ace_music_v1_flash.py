from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

from src.config import Settings
from src.runtime import ensure_venv, popen, run, tail_log, uv_pip_install, write_text


RELEASE_URL = "https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/download/v{version}/{asset}"
ASSET = "acemusic-linux-x86_64.tar.gz"
MODEL_ID = "ACE-Music-V1-Flash"
PRECISIONS = ("auto", "bf16", "int8", "int4", "fp8")


def _install_program(settings: Settings, app_dir: Path) -> Path:
    """Download the pinned `acemusic` release program and check its published checksum."""
    version = settings.ace_music_version
    bin_dir = app_dir / f"bin-{version}"
    program = bin_dir / "acemusic"
    if program.exists():
        print(f"reuse: {program}")
        return program
    bin_dir.mkdir(parents=True, exist_ok=True)
    archive = bin_dir / ASSET
    for name in (ASSET, f"{ASSET}.sha256"):
        run(["curl", "-fsSL", "-o", str(bin_dir / name), RELEASE_URL.format(version=version, asset=name)])
    expected = (bin_dir / f"{ASSET}.sha256").read_text().split()[0]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"Checksum mismatch for {ASSET} v{version}.")
    run(["tar", "-xzf", str(archive), "-C", str(bin_dir), "acemusic"])
    archive.unlink()
    return program


def _wait_ready(settings: Settings, proc: subprocess.Popen, log_path: Path, timeout: int = 1200) -> None:
    """Wait until the models are loaded and warmed up; /api/info answers earlier than that."""
    url = f"http://127.0.0.1:{settings.ace_music_backend_port}/api/info"
    print("ACE-Music-V1-Flash: loading and warming up the models (4-5 minutes on a fresh L4 runtime)...")
    start = time.time()
    readiness = "starting"
    while time.time() - start < timeout and proc.poll() is None:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                readiness = json.load(response)["readiness"]
        except (OSError, ValueError, KeyError):
            pass
        if readiness == "ready":
            print(f"ACE-Music-V1-Flash: ready after {time.time() - start:.0f} s")
            return
        if readiness == "failed":
            break
        time.sleep(3)
    tail_log(log_path)
    raise RuntimeError(f"The ACE Music service did not become ready (readiness: {readiness}, exit code: {proc.poll()}).")


def _wait_previous_exit(timeout: int = 60) -> None:
    """A service stopped by kill_old_processes needs about 10 s to unload its models and release its lock."""
    start = time.time()
    while subprocess.run(["pgrep", "-f", "acemusic serve"], capture_output=True).returncode == 0:
        if time.time() - start > timeout:
            raise RuntimeError("A previous `acemusic serve` is still running; restart the Colab runtime.")
        time.sleep(1)


def install(settings: Settings) -> dict:
    if settings.ace_music_precision not in PRECISIONS:
        raise RuntimeError(f"Unsupported --ace-music-precision: {settings.ace_music_precision}. Choose one of {PRECISIONS}.")

    app_dir = settings.engines_dir / "ace-music-v1-flash"
    app_dir.mkdir(parents=True, exist_ok=True)
    program = _install_program(settings, app_dir)

    # Keep the upstream environment, models and settings inside the engine directory.
    env = {
        **os.environ,
        "XDG_DATA_HOME": str(app_dir / "data"),
        "XDG_CONFIG_HOME": str(app_dir / "config"),
    }
    precision = [] if settings.ace_music_precision == "auto" else ["--precision", settings.ace_music_precision]
    run([str(program), "hardware"], env=env)
    run([str(program), "setup", "--quiet"], env=env)
    print("ACE-Music-V1-Flash: downloading the models (about 10 GB)...")
    run([str(program), "download", "--source", "huggingface", "--quiet", *precision], env=env)

    _wait_previous_exit()
    backend_log_path = settings.log_dir / "ace-music-v1-flash-backend.log"
    backend_proc = popen(
        [
            str(program),
            "serve",
            "--port",
            str(settings.ace_music_backend_port),
            "--out",
            str(app_dir / "songs"),
            *precision,
        ],
        cwd=str(app_dir),
        env=env,
        log_path=backend_log_path,
    )
    _wait_ready(settings, backend_proc, backend_log_path)

    python_bin = ensure_venv(app_dir)
    uv_pip_install(python_bin, ["fastapi", "uvicorn", "requests"])
    write_text(app_dir / "app.py", settings.read_repo_text("src/apps/ace_music_v1_flash_app.py"))

    wrapper_log_path = settings.log_dir / "ace-music-v1-flash-uvicorn.log"
    proc = popen(
        [
            str(app_dir / ".venv" / "bin" / "uvicorn"),
            "app:app",
            "--host",
            "0.0.0.0",
            "--port",
            str(settings.app_port),
            "--log-level",
            "info",
        ],
        cwd=str(app_dir),
        env={
            **os.environ,
            "PYTHONUNBUFFERED": "1",
            "BACKEND_URL": f"http://127.0.0.1:{settings.ace_music_backend_port}",
            "OPENAI_MODEL_ID": settings.openai_model_id or MODEL_ID,
            "ACE_MUSIC_DURATION": str(settings.ace_music_duration),
            "ACE_MUSIC_MAX_DURATION": str(settings.ace_music_max_duration),
            "ACE_MUSIC_LYRICS": settings.ace_music_lyrics,
            "ACE_MUSIC_ABC": "1" if settings.ace_music_abc else "0",
        },
        log_path=wrapper_log_path,
    )
    return {
        "proc": proc,
        "backend_proc": backend_proc,
        "app_dir": app_dir,
        "log_path": wrapper_log_path,
        "backend_log_path": backend_log_path,
    }
