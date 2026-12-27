from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

from src.config import Settings
from src.runtime import ensure_venv, popen, run, tail_log, uv_pip_install, wait_http, write_text


ENGINE = "Drama-3-Japanese-v2"
REPO = "StudioYebisu-ship-it/Drama-3-Japanese-v2-speech-cpp-gguf"
REVISION = "98e5763128de015487fe2fffe2df8c531bae6a31"
SPEECH = "a32deb7a439d3329af5d1d302ef72884bf0999bf"
GGML = "2e0321200c448d94b3528ff69e432125967a8430"
SPEECH_PATCH = "speechcpp-v0.20.2-drama3-prq.patch"
GGML_PATCH = "ggml-v0.27.0-prq-cuda.patch"


def _download(python: Path, folder: Path, model: str) -> Path:
    name = f"Drama-35B-A3B-Japanese-v2-{model}.gguf"
    files = [SPEECH_PATCH, GGML_PATCH, name, "LICENSE", "LICENSE-SPEECH-CPP", "NOTICE"]
    run([
        str(python), "-c",
        "import sys; from huggingface_hub import snapshot_download; "
        "snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=sys.argv[4:])",
        REPO, REVISION, str(folder), "SHA256SUMS.txt", *files,
    ])
    sums = {}
    for line in (folder / "SHA256SUMS.txt").read_text().splitlines():
        if line.strip():
            digest, filename = line.split(maxsplit=1)
            sums[filename] = digest
    for filename in files:
        sha = hashlib.sha256()
        with (folder / filename).open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                sha.update(block)
        if sha.hexdigest() != sums.get(filename):
            raise RuntimeError(f"Missing or mismatched SHA256SUMS.txt entry for {filename}")
    return folder / name


def _source(folder: Path, project: str, commit: str, patch: Path) -> None:
    folder.mkdir(exist_ok=True)
    archive = folder.parent / f"{project}.tar.gz"
    run(["curl", "-fsSL", "--retry", "3", "-o", str(archive),
         f"https://codeload.github.com/nyosegawa/{project}/tar.gz/{commit}"])
    run(["tar", "-xzf", str(archive), "--strip-components=1", "-C", str(folder)])
    run(["patch", "--batch", "--fuzz=0", "-p1", "-i", str(patch)], cwd=str(folder))


def _build(app_dir: Path, assets: Path, arch: str) -> Path:
    binary = app_dir / "speech"
    stamp = app_dir / "build.json"
    flags = [f"-DCMAKE_MAKE_PROGRAM={app_dir / '.venv/bin/ninja'}",
             "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
             "-DSPEECH_INSTALLED_GGML=OFF"]
    patches = {p: hashlib.sha256((assets / p).read_bytes()).hexdigest() for p in (SPEECH_PATCH, GGML_PATCH)}
    key = json.dumps([SPEECH, GGML, REVISION, patches, flags], sort_keys=True)
    if binary.is_file() and stamp.is_file() and stamp.read_text() == key:
        return binary

    # Build in a fresh source tree so a failed attempt never leaves half-applied patches.
    with tempfile.TemporaryDirectory(dir=app_dir) as tmp:
        src = Path(tmp) / "speech.cpp"
        _source(src, "speech.cpp", SPEECH, assets / SPEECH_PATCH)
        _source(src / "ggml", "ggml", GGML, assets / GGML_PATCH)
        build = src / "build"
        run(["cmake", "-S", str(src), "-B", str(build), "-G", "Ninja", *flags])
        run(["cmake", "--build", str(build), "--target", "speech-cli", "--parallel", str(os.cpu_count() or 2)])
        stamp.unlink(missing_ok=True)
        (build / "speech").replace(binary)
        stamp.write_text(key)
    return binary


def install(settings: Settings) -> dict:
    model = settings.drama3_v2_model
    wav = settings.drama3_v2_prompt_wav.strip()
    transcript = settings.drama3_v2_prompt_text.strip()
    if model not in ("PRQ2_G16", "PRQ3_G16"):
        raise ValueError("Choose PRQ2_G16 or PRQ3_G16.")
    if bool(wav) != bool(transcript) or (wav and not Path(wav).is_file()):
        raise ValueError("Supply both an existing --drama3-v2-prompt-wav and its --drama3-v2-prompt-text.")
    if settings.drama3_v2_default_voice == "clone" and (not wav or settings.drama3_v2_voice_caption.strip()):
        raise ValueError("The clone default requires a reference and cannot use a voice caption.")
    if not 1 <= settings.drama3_v2_max_seconds <= 90:
        raise ValueError("--drama3-v2-max-seconds must be between 1 and 90.")
    temperature = settings.drama3_v2_temperature
    if not (math.isfinite(temperature) and temperature > 0 and 0 < settings.drama3_v2_top_p <= 1
            and 1 <= settings.drama3_v2_top_k <= 4097):
        raise ValueError("Expected temperature > 0, 0 < top_p <= 1 and 1 <= top_k <= 4097.")

    app_dir = (settings.engines_dir / ENGINE).resolve()
    app_dir.mkdir(parents=True, exist_ok=True)
    arch = run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
               capture_output=True).stdout.splitlines()[0].strip().replace(".", "")
    python = ensure_venv(app_dir)
    uv_pip_install(python, ["fastapi", "uvicorn", "requests", "huggingface_hub", "ninja"])
    assets = app_dir / REVISION
    gguf = _download(python, assets, model)
    binary = _build(app_dir, assets, arch)
    port = settings.drama3_v2_backend_port
    url = f"http://127.0.0.1:{port}"
    cmd = [str(binary), "serve", str(gguf), "--device", "CUDA0", "--host", "127.0.0.1", "--port", str(port)]
    if wav:
        # Use a fresh output path and avoid printing the transcript through run().
        with tempfile.TemporaryDirectory(dir=app_dir) as tmp:
            voice = Path(tmp) / "clone.voice.gguf"
            result = subprocess.run([str(binary), "voice", str(gguf), str(Path(wav).resolve()),
                                     "--transcript", transcript, str(voice)])
            if result.returncode:
                raise RuntimeError("speech voice could not encode the Drama 3 reference.")
            voice.replace(app_dir / voice.name)
        cmd += ["--add-voice", f"clone={app_dir / voice.name}"]

    write_text(app_dir / "app.py", settings.read_repo_text("src/apps/drama3_japanese_v2_app.py"))
    env = {
        **os.environ, "BACKEND_URL": url, "OPENAI_MODEL_ID": settings.openai_model_id or ENGINE,
        "DEFAULT_VOICE": settings.drama3_v2_default_voice, "CLONE_ENABLED": "1" if wav else "0",
        "VOICE_CAPTION": settings.drama3_v2_voice_caption, "STYLE_CAPTION": settings.drama3_v2_style_caption,
        "TEMPERATURE": str(temperature), "TOP_P": str(settings.drama3_v2_top_p),
        "TOP_K": str(settings.drama3_v2_top_k), "MAX_SECONDS": str(settings.drama3_v2_max_seconds),
    }
    backend_log = settings.log_dir / "drama3-v2-backend.log"
    log = settings.log_dir / "drama3-v2-uvicorn.log"
    backend = popen(cmd, cwd=str(app_dir), log_path=backend_log)
    try:
        deadline = time.monotonic() + 1200
        while backend.poll() is None and time.monotonic() < deadline:
            if wait_http(url + "/health", timeout=2) and backend.poll() is None:
                break
        else:
            tail_log(backend_log)
            raise RuntimeError("Drama-3-Japanese-v2 speech serve failed to start.")
        proc = popen([str(python), "-m", "uvicorn", "app:app", "--host", "0.0.0.0",
                      "--port", str(settings.app_port)], cwd=str(app_dir), env=env, log_path=log)
    except BaseException:
        backend.terminate()
        raise
    return {"proc": proc, "backend_proc": backend, "app_dir": app_dir, "log_path": log,
            "backend_log_path": backend_log}
