from __future__ import annotations

# Irodori-TTS v5-Small distilled with Parallel Decoding Distillation (PDD) by
# DeNA (dena-ai/Irodori-TTS-v5-Small-PDD-4step / -2step). Only the DiT is
# distilled; text/caption encoders, duration predictor and codec are unchanged,
# so the OpenAI mapping is exactly the Irodori-TTS-v5 one. This module patches
# the upstream runtime the way the model card does, then serves the v5 app.
#
# Optionally the codec decoder is replaced by one of DeNA's distilled decoders
# (dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder). Only the 48 kHz
# variants fit the runtime, which always outputs 48 kHz.

import json
import logging
import math
import os
from pathlib import Path

import irodori_tts.checkpoint
import irodori_tts.generation
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

logger = logging.getLogger("uvicorn.error")

DECODER_REPO = os.environ.get(
    "IRODORI_PDD_DECODER_REPO", "dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder"
)
DECODER_VARIANT = os.environ.get("IRODORI_PDD_DECODER", "none").strip() or "none"
SUPPORTED_DECODERS = {"none", "w768-48k", "w384-48k"}
if DECODER_VARIANT not in SUPPORTED_DECODERS:
    raise ValueError(
        f"Unsupported distilled decoder {DECODER_VARIANT!r}; choose one of "
        f"{sorted(SUPPORTED_DECODERS)} (24 kHz variants do not fit the 48 kHz runtime)."
    )

# Number of sampling steps, read from the checkpoint before the model is built:
# the PDD output layer holds one velocity head per step (out_proj rows = steps * latent_dim).
_pdd_steps: int | None = None


def _steps_from_checkpoint(checkpoint_path: str, latent_dim: int) -> int:
    with safe_open(checkpoint_path, framework="pt") as f:
        rows = f.get_slice("out_proj.weight").get_shape()[0]
    if rows % latent_dim or rows // latent_dim < 1:
        raise ValueError(
            f"out_proj has {rows} rows, not a multiple of latent_dim={latent_dim}; "
            "this does not look like a PDD checkpoint."
        )
    return rows // latent_dim


class PDDModel(irodori_tts.checkpoint.TextToLatentRFDiT):
    """Holds one velocity head per sampling step in the output layer."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if _pdd_steps is None:
            raise RuntimeError("PDD step count was not resolved before building the model.")
        out = self.out_proj
        self.out_proj = nn.Linear(out.in_features, _pdd_steps * out.out_features)


def pdd_schedule(steps: int) -> torch.Tensor:
    """The cosine time grid used in training, from noise (t=1) to data (t=0)."""
    grid = torch.cos(torch.arange(129, dtype=torch.float64) * math.pi / 256)
    grid[0], grid[-1] = 1.0, 0.0
    return grid.float()[:: 128 // steps]


@torch.inference_mode()
def sample_pdd(model, conditions, latent_mask, *, initial_noise, use_context_kv_cache=True, **_):
    """Guidance is distilled into the weights, so each step is one conditional forward pass.

    Upstream sampling options (num_steps, guidance scales) are accepted and ignored.
    """
    steps = _pdd_steps
    x = initial_noise.float()
    context = model.project_context(conditions) if use_context_kv_cache else None
    times = pdd_schedule(steps).to(x.device)
    for i in range(steps):
        t = times[i].expand(x.shape[0]).to(model.dtype)
        out = model.velocity(x.to(model.dtype), t, conditions, latent_mask, context_kv=context)
        velocity = out.reshape(*x.shape[:2], steps, x.shape[2])[:, :, i].float()
        x = x + (times[i + 1] - times[i]) * velocity
    return x.to(model.dtype)


# The runtime builds the model and samples through these module globals.
irodori_tts.checkpoint.TextToLatentRFDiT = PDDModel
irodori_tts.generation.sample_euler_rf_cfg = sample_pdd


# ---------------------------------------------------------------- distilled decoder
# Architecture from the model card of
# dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder.
STRIDES = {48000: (12, 10, 8, 2), 24000: (12, 10, 4, 2)}


class Snake(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).square()


class Residual(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.layers = nn.Sequential(
            Snake(channels),
            nn.Conv1d(channels, channels, 7, padding=3 * dilation, dilation=dilation),
            Snake(channels),
            nn.Conv1d(channels, channels, 1),
        )

    def forward(self, x):
        return x + self.layers(x)


class DistilledDecoder(nn.Module):
    """(batch, 32, frames) latent -> (batch, 1, frames * hop) waveform."""

    def __init__(self, width, sample_rate):
        super().__init__()
        self.projection = nn.Conv1d(32, 1024, 1)
        self.intro = nn.Conv1d(1024, width, 7, padding=3)
        self.blocks = nn.ModuleList()
        for i, stride in enumerate(STRIDES[sample_rate]):
            before, after = width // 2**i, width // 2 ** (i + 1)
            self.blocks.append(
                nn.Sequential(
                    Snake(before),
                    nn.ConvTranspose1d(
                        before, after, 2 * stride, stride=stride, padding=stride // 2
                    ),
                    *(Residual(after, d) for d in (1, 3, 9)),
                )
            )
        last = width // 16
        self.post = nn.Sequential(Snake(last), nn.Conv1d(last, 1, 7, padding=3), nn.Tanh())

    def forward(self, latent):
        x = self.intro(self.projection(latent))
        for block in self.blocks:
            x = block(x)
        return self.post(x)

    @classmethod
    def from_pretrained(cls, directory):
        directory = Path(directory)
        config = json.loads((directory / "config.json").read_text())
        decoder = cls(**config)
        decoder.load_state_dict(load_file(directory / "model.safetensors"))
        return decoder.eval().requires_grad_(False), config


def _install_distilled_decoder(runtime) -> None:
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(repo_id=DECODER_REPO, allow_patterns=[f"{DECODER_VARIANT}/*"])
    )
    decoder, config = DistilledDecoder.from_pretrained(snapshot / DECODER_VARIANT)
    codec = runtime.codec
    if int(config["sample_rate"]) != int(codec.sample_rate):
        raise ValueError(
            f"Distilled decoder {DECODER_VARIANT} outputs {config['sample_rate']} Hz but the "
            f"runtime codec runs at {codec.sample_rate} Hz."
        )
    # The distilled decoder includes the latent projection (quantizer.out_proj of the
    # original). The SilentCipher watermark is applied after decoding and stays on.
    codec.model.quantizer.out_proj = nn.Identity()
    codec.model.decoder = decoder.to(codec.device, codec.dtype)
    logger.info("Using distilled decoder %s/%s", DECODER_REPO, DECODER_VARIANT)


# ---------------------------------------------------------------- serve the v5 app
import irodori_v5_app_shared as v5  # noqa: E402  (must load after the patches above)

_build_runtime = v5.get_runtime


def get_runtime():
    global _pdd_steps
    if v5._runtime is None:
        checkpoint_path = v5.download_hf_checkpoint(v5.HF_CHECKPOINT)
        with safe_open(checkpoint_path, framework="pt") as f:
            model_cfg = json.loads(f.metadata()["config_json"])
        _pdd_steps = _steps_from_checkpoint(checkpoint_path, int(model_cfg["latent_dim"]))
        logger.info("PDD checkpoint %s: %d sampling steps", v5.HF_CHECKPOINT, _pdd_steps)
        runtime = _build_runtime()
        if DECODER_VARIANT != "none":
            _install_distilled_decoder(runtime)
    return v5._runtime


# audio_speech() in the v5 app resolves get_runtime through its module globals.
v5.get_runtime = get_runtime
app = v5.app


@app.get("/v1/pdd")
def pdd_info():
    return {
        "checkpoint": v5.HF_CHECKPOINT,
        "steps": _pdd_steps,
        "decoder": DECODER_VARIANT if DECODER_VARIANT == "none" else f"{DECODER_REPO}/{DECODER_VARIANT}",
    }
