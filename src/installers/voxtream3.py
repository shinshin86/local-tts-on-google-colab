from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

from src.config import Settings
from src.runtime import popen, run, uv_pip_install, write_text


# herimor/voxtream@5035127fae089522327a28834be59c49495d85fc
WHEEL = (
    "https://files.pythonhosted.org/packages/70/26/"
    "e7458b11aed1746a324f1f0975b640d9b48b6291057d020498520746c598/voxtream-0.3.1-py3-none-any.whl"
    "#sha256=34367822fdf4a8a3619494d02858f7127c60537e682e8d3a5a6508ef8823ff79"
)
MODEL = "herimor/voxtream3"
REVISION = "85b52c66842b2b6547455be1c258a25d306b09b4"
PROMPTS = "herimor/voxtream3-prompts"
PROMPT_REVISION = "4a5ec4e45db13c1f0c27c9b406fbe7f96dcc82e4"
ENCODER_REVISION = "c5bbe0b76e37df698c403f8844e41304ceab6307"
ENCODER_FILE = "b3-vb2+vox2+cnc2_v0-lm.pt"
ENCODER_SHA256 = "b64989536ef8822447d72517ad9019b870a951e85a3f176f0ed42d2a4c3d811d"


def prepare_encoder(hub: Path) -> None:
    # Upstream uses torch.hub.load(trust_repo=True). Populate its private cache
    # with pinned code and verify the v1.0.0 checkpoint before deserialization.
    repo = hub / f"PalabraAI_redimnet2_{ENCODER_REVISION}"
    checkpoint = hub / "checkpoints" / ENCODER_FILE
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=hub) as tmp:
        if not repo.exists():
            archive = Path(tmp) / "encoder.tar.gz"
            run(["curl", "-fsSL", "--retry", "3", "-o", str(archive),
                 f"https://codeload.github.com/PalabraAI/redimnet2/tar.gz/{ENCODER_REVISION}"])
            run(["tar", "-xzf", str(archive), "-C", tmp])
            (Path(tmp) / f"redimnet2-{ENCODER_REVISION}").rename(repo)
        source = checkpoint
        if not checkpoint.is_file():
            source = Path(tmp) / ENCODER_FILE
            run(["curl", "-fsSL", "--retry", "3", "-o", str(source),
                 "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/" + ENCODER_FILE.replace("+", "%2B")])
        with source.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != ENCODER_SHA256:
                raise RuntimeError("ReDimNet2 checkpoint checksum mismatch.")
        if source != checkpoint:
            source.rename(checkpoint)


def install(settings: Settings) -> dict:
    wav = settings.voxtream3_prompt_wav.strip()
    if (wav and not Path(wav).is_file()) or (settings.voxtream3_default_voice == "clone" and not wav):
        raise ValueError("For clone, set VOXTREAM3_PROMPT_WAV to a local recording you have permission to use.")

    engine_dir = (settings.engines_dir / "voxtream3").resolve()
    engine_dir.mkdir(parents=True, exist_ok=True)
    run(["apt-get", "-qq", "update"])
    run(["apt-get", "-qq", "-y", "install", "espeak-ng", "libespeak-ng1"])
    venv = engine_dir / ".venv"
    if not venv.exists():
        run(["uv", "venv", "--python", "3.12", str(venv)])
    python = venv / "bin" / "python"
    uv_pip_install(python, [
        "--index-url", "https://download.pytorch.org/whl/cu128",
        "torch==2.8.0+cu128", "torchaudio==2.8.0+cu128",
    ])
    run([
        str(python), "-c",
        "import sys, torch; torch.cuda.is_available() or sys.exit('VoXtream3: select a Colab GPU runtime.')",
    ])
    uv_pip_install(python, [
        WHEEL, "moshi==0.2.13", "espeakng-loader==0.2.4", "pyopenjtalk-plus==0.4.1.post11",
        "fastapi==0.135.1", "uvicorn>=0.44",
    ])
    model_dir = engine_dir / REVISION
    prompts = engine_dir / PROMPT_REVISION
    # Upstream resolves Mimi by filename on the default branch. Check the content
    # against kyutai/moshiko-pytorch-bf16@2bfc9ae6e89079a5cc7ed2a68436010d91a3d289.
    run([
        str(python), "-c",
        "import sys, hashlib; from huggingface_hub import snapshot_download, hf_hub_download; "
        "snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], "
        "allow_patterns=['model.safetensors', 'config.json', 'phoneme_vocab.json', 'README.md']); "
        "snapshot_download(sys.argv[4], repo_type='dataset', revision=sys.argv[5], local_dir=sys.argv[6], "
        "allow_patterns=['ja/female.flac', 'ja/male.flac', 'metadata.jsonl', 'README.md']); "
        "mimi = hf_hub_download('kyutai/moshiko-pytorch-bf16', 'tokenizer-e351c8d8-checkpoint125.safetensors'); "
        "digest = hashlib.file_digest(open(mimi, 'rb'), 'sha256').hexdigest(); "
        "digest == '09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50' "
        "or sys.exit('Mimi checkpoint checksum mismatch.')",
        MODEL, REVISION, str(model_dir), PROMPTS, PROMPT_REVISION, str(prompts),
    ])
    torch_home = engine_dir / "torch"
    prepare_encoder(torch_home / "hub")
    write_text(engine_dir / "app.py", settings.read_repo_text("src/apps/voxtream3_app.py"))
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "TORCH_HOME": str(torch_home),
        "OPENAI_MODEL_ID": settings.openai_model_id or "VoXtream3",
        "VOXTREAM3_MODEL_DIR": str(model_dir),
        "VOXTREAM3_PROMPTS_DIR": str(prompts),
        "VOXTREAM3_ENCODER_REVISION": ENCODER_REVISION,
        "VOXTREAM3_LANGUAGE": settings.voxtream3_language,
        "VOXTREAM3_DEFAULT_VOICE": settings.voxtream3_default_voice,
        "VOXTREAM3_PROMPT_WAV": str(Path(wav).resolve()) if wav else "",
    }
    log = settings.log_dir / "voxtream3-uvicorn.log"
    proc = popen(
        [str(python), "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(settings.app_port)],
        cwd=str(engine_dir), env=env, log_path=log,
    )
    return {"proc": proc, "app_dir": engine_dir, "log_path": log}
