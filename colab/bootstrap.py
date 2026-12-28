from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.config import Settings
from src.installers import INSTALLERS
from src.installers.chibi_tts import MODELS as CHIBI_TTS_MODELS
from src.launcher import launch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True, choices=sorted(INSTALLERS.keys()))
    parser.set_defaults(expose_public_url=True)
    parser.add_argument("--expose-public-url", dest="expose_public_url", action="store_true")
    parser.add_argument("--no-expose-public-url", dest="expose_public_url", action="store_false")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--test-text", default="こんにちは。これは OpenAI 互換 TTS の動作確認です。")
    parser.add_argument("--test-speed", type=float, default=1.0)
    parser.add_argument("--test-voice", default="")
    parser.add_argument("--openai-model-id", default="")
    parser.add_argument("--f5tts-model", default="F5TTS_v1_Base")
    parser.add_argument("--fish-speech-model", default="fishaudio/s2-pro")
    parser.add_argument("--f5tts-ckpt-file", default="")
    parser.add_argument("--f5tts-vocab-file", default="")
    # V4.1 is the default. V4/V3/V2/V1 remain available through the same runtime.
    parser.add_argument("--irodori-hf-checkpoint", default="Aratako/Irodori-TTS-v4.1-Small")
    # V1を利用する場合: "facebook/dacvae-watermarked"
    parser.add_argument("--irodori-codec-repo", default="Aratako/Semantic-DACVAE-Japanese-32dim")
    parser.add_argument("--irodori-model-precision", default="fp32")
    parser.add_argument("--irodori-codec-precision", default="fp32")
    parser.add_argument("--irodori-prompt-wav", default="")
    parser.add_argument("--irodori-default-voice", default="default", choices=["default", "clone"])
    parser.add_argument(
        "--irodori-large-hf-checkpoint",
        default="Aratako/Irodori-TTS-v4-Large-Quantized/int8-weight-only",
    )
    parser.add_argument(
        "--irodori-large-codec-repo",
        default="Aratako/Semantic-DACVAE-Japanese-32dim",
    )
    parser.add_argument("--irodori-large-model-precision", default="bf16")
    parser.add_argument("--irodori-large-codec-precision", default="bf16")
    parser.add_argument("--irodori-large-prompt-wav", default="")
    parser.add_argument(
        "--irodori-large-default-voice", default="default", choices=["default", "clone"]
    )
    parser.add_argument("--irodori-large-default-instructions", default="")
    parser.add_argument(
        "--irodori-mf-hf-checkpoint", default="Aratako/Irodori-TTS-v4.1-Small-MF"
    )
    parser.add_argument(
        "--irodori-mf-codec-repo", default="Aratako/Semantic-DACVAE-Japanese-32dim"
    )
    parser.add_argument("--irodori-mf-model-precision", default="fp32")
    parser.add_argument("--irodori-mf-codec-precision", default="fp32")
    parser.add_argument("--irodori-mf-prompt-wav", default="")
    parser.add_argument(
        "--irodori-mf-default-voice", default="default", choices=["default", "clone"]
    )
    parser.add_argument("--irodori-v5-hf-checkpoint", default="Aratako/Irodori-TTS-v5-Small")
    parser.add_argument(
        "--irodori-v5-codec-repo", default="Aratako/Semantic-DACVAE-Japanese-32dim"
    )
    parser.add_argument("--irodori-v5-model-precision", default="fp32")
    parser.add_argument("--irodori-v5-codec-precision", default="fp32")
    parser.add_argument("--irodori-v5-num-steps", type=int, default=40)
    parser.add_argument("--irodori-v5-prompt-wav", default="")
    parser.add_argument(
        "--irodori-v5-default-voice", default="default", choices=["default", "clone"]
    )
    parser.add_argument("--irodori-v5-voice-caption", default="")
    parser.add_argument("--irodori-v5-default-instructions", default="")
    parser.add_argument(
        "--irodori-v5-pdd-hf-checkpoint", default="dena-ai/Irodori-TTS-v5-Small-PDD-4step"
    )
    parser.add_argument(
        "--irodori-v5-pdd-codec-repo", default="Aratako/Semantic-DACVAE-Japanese-32dim"
    )
    parser.add_argument("--irodori-v5-pdd-model-precision", default="fp32")
    parser.add_argument("--irodori-v5-pdd-codec-precision", default="fp32")
    parser.add_argument(
        "--irodori-v5-pdd-decoder", default="none", choices=["none", "w768-48k", "w384-48k"]
    )
    parser.add_argument(
        "--irodori-v5-pdd-decoder-repo",
        default="dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder",
    )
    parser.add_argument("--irodori-v5-pdd-prompt-wav", default="")
    parser.add_argument(
        "--irodori-v5-pdd-default-voice", default="default", choices=["default", "clone"]
    )
    parser.add_argument("--irodori-v5-pdd-voice-caption", default="")
    parser.add_argument("--irodori-v5-pdd-default-instructions", default="")
    parser.add_argument(
        "--irodori-anime-hf-checkpoint",
        default="phasefield-audio/Irodori-TTS-v4.1-Anime",
    )
    parser.add_argument(
        "--irodori-anime-codec-repo",
        default="Aratako/Semantic-DACVAE-Japanese-32dim",
    )
    parser.add_argument("--irodori-anime-model-precision", default="fp32")
    parser.add_argument("--irodori-anime-codec-precision", default="fp32")
    parser.add_argument(
        "--irodori-lite-hf-checkpoint", default="kizuna-intelligence/Irodori-TTS-Lite-int4"
    )
    parser.add_argument("--irodori-lite-checkpoint-file", default="dit_int4.safetensors")
    parser.add_argument(
        "--irodori-lite-codec-repo", default="Aratako/Semantic-DACVAE-Japanese-32dim"
    )
    parser.add_argument("--irodori-lite-codec-int4", action="store_true")
    parser.add_argument("--kokoro-default-voice", default="jf_alpha")
    parser.add_argument("--kokoro-default-lang-code", default="j")
    parser.add_argument("--kokoro-onnx-hf-model", default="nvidia/kokoro-82M-onnx-opt")
    parser.add_argument("--kokoro-onnx-default-voice", default="jf_alpha")
    parser.add_argument("--kokoro-onnx-default-lang-code", default="j")
    parser.add_argument("--kokoro-onnx-provider", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--kyutai-hf-repo", default="kyutai/tts-1.6b-en_fr")
    parser.add_argument("--kyutai-voice-repo", default="kyutai/tts-voices")
    parser.add_argument(
        "--kyutai-voice", default="expresso/ex03-ex01_happy_001_channel1_334s.wav"
    )
    parser.add_argument("--kyutai-prompt-wav", default="")
    parser.add_argument("--kyutai-default-voice", default="default")
    parser.add_argument("--pokka-variant", default="pokka", choices=["pokka", "mini"])
    parser.add_argument("--pokka-language", default="ja", choices=["ja", "en", "fr", "de", "es", "it", "pt", "ru", "ar", "zh", "ko", "hi", "cs", "uk", "fa", "tr", "id", "pl", "nl", "vi", "yue", "sv", "ur", "th", "bn"])
    parser.add_argument("--pokka-default-voice", default="default", choices=["default", "clone", "en-us-f", "en-us-f2", "en-us-m", "en-us-m2", "en-gb-m", "en-gb-f", "en-gb-m2", "en-gb-m3", "en-au-m", "en-intl-f", "en-intl-m", "fr", "de", "es", "es-m", "it", "pt", "ru", "ru-f", "ar", "zh", "ja", "ja-f", "ko", "ko-f", "hi", "hi-m", "cs", "uk", "fa", "tr", "id", "pl", "nl", "vi", "yue", "sv", "ur", "th", "bn"])
    parser.add_argument("--pokka-prompt-wav", default="")
    parser.add_argument("--pocket-language", default="english")
    parser.add_argument("--pocket-default-speaker", default="alba")
    parser.add_argument("--pocket-prompt-wav", default="")
    parser.add_argument("--pocket-default-voice", default="default")
    parser.add_argument("--phonon-temperature", type=float, default=0.3)
    parser.add_argument("--awa-tts-voice-model", default="awa-voice-2kb", choices=["awa-voice-2kb", "awa-voice-2kb-s1"])
    parser.add_argument("--awa-tts-g2p-model", default="5kb", choices=["5kb", "6kb"])
    parser.add_argument("--chibi-tts-model", choices=sorted(CHIBI_TTS_MODELS), default="simulacra-inc/chibi-tts")
    parser.add_argument("--chibi-tts-default-voice", default="default")
    parser.add_argument("--tsubu-tts-pitch", type=float, default=0.0)
    parser.add_argument("--kome-tts-default-voice", choices=["mio", "mio-30k", "mio-min"], default="mio")
    parser.add_argument("--mame-tts-default-voice", choices=["yamato", "mio", "heart", "michael"], default="yamato")
    parser.add_argument("--tiny-voca-default-voice", choices=["F2", "M2"], default="F2")
    parser.add_argument("--melo-language", default="JP")
    parser.add_argument("--melo-default-voice", default="JP")
    parser.add_argument("--style-bert-model-repo", default="litagin/style_bert_vits2_jvnv")
    parser.add_argument("--style-bert-model-subdir", default="jvnv-F2-jp")
    parser.add_argument("--style-bert-model-name", default="jvnv-F2-jp")
    parser.add_argument("--style-bert-speaker-id", type=int, default=0)
    parser.add_argument("--style-bert-style", default="Neutral")
    parser.add_argument("--piper-voice", default="en_US-lessac-medium")
    parser.add_argument("--piper-speaker-id", type=int, default=-1)
    parser.add_argument("--piper-plus-model", default="tsukuyomi")
    parser.add_argument("--longtail-tts-seed", type=int, default=42)
    parser.add_argument("--longtail-tts-max-new-tokens", type=int, default=2048)
    parser.add_argument("--qwen3-hf-model", default="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")
    parser.add_argument("--qwen3-language", default="Japanese")
    parser.add_argument("--qwen3-default-speaker", default="ono_anna")
    parser.add_argument(
        "--audio8-hf-model",
        default="Audio8/Audio8-TTS-Preview-0.6b",
        help="Audio8 Transformers model ID. Use Edge0/Audio8-TTS-Realistic-Air for the 23-language checkpoint.",
    )
    parser.add_argument("--audio8-prompt-wav", default="")
    parser.add_argument("--audio8-prompt-text", default="")
    parser.add_argument("--audio8-default-voice", default="default")
    parser.add_argument("--audio8-device", default="auto")
    parser.add_argument("--audio8-dtype", default="auto")
    parser.add_argument("--audio8-max-new-tokens", type=int, default=1024)
    parser.add_argument("--audio8-temperature", type=float, default=0.8)
    parser.add_argument("--audio8-top-p", type=float, default=0.95)
    parser.add_argument("--audio8-top-k", type=int, default=50)
    parser.add_argument("--breeze-tts2-hf-model", default="BreezeBlue/Breeze-TTS-2")
    parser.add_argument("--breeze-tts2-prompt-wav", default="")
    parser.add_argument("--breeze-tts2-prompt-text", default="")
    parser.add_argument(
        "--breeze-tts2-default-voice", default="default", choices=["default", "clone"]
    )
    parser.add_argument("--breeze-tts2-default-instructions", default="")
    parser.add_argument("--breeze-tts2-seed", type=int, default=42)
    parser.add_argument("--breeze-tts2-instruction-cfg-scale", type=float, default=4.0)
    parser.add_argument("--breeze-tts2-backend-port", type=int, default=5007)
    parser.add_argument("--zerotts-hf-model", default="zeroweight-ai/ZeroTTS")
    parser.add_argument("--zerotts-default-voice", default="maichi")
    parser.add_argument("--zerotts-cfg-scale", type=float, default=1.0)
    parser.add_argument("--zerotts-audio-temperature", type=float, default=0.8)
    parser.add_argument("--zerotts-audio-topk", type=int, default=25)
    parser.add_argument("--zerotts-audio-topp", type=float, default=0.95)
    parser.add_argument("--zerotts-audio-repetition-penalty", type=float, default=1.2)
    parser.add_argument("--moss-tts-nano-hf-model", default="OpenMOSS-Team/MOSS-TTS-Nano-100M")
    parser.add_argument("--moss-tts-nano-mode", default="continuation")
    parser.add_argument("--moss-tts-v1-5-hf-model", default="OpenMOSS-Team/MOSS-TTS-v1.5")
    parser.add_argument("--moss-tts-v1-5-language", default="Japanese")
    parser.add_argument("--moss-tts-v1-5-prompt-wav", default="")
    parser.add_argument("--moss-tts-v1-5-default-voice", default="default")
    parser.add_argument("--moss-tts-v1-5-attn-impl", default="sdpa")
    parser.add_argument("--moss-tts-v1-5-max-new-tokens", type=int, default=4096)
    parser.add_argument(
        "--moss-local-v1-5-hf-model",
        default="OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5",
    )
    parser.add_argument("--moss-local-v1-5-language", default="Japanese")
    parser.add_argument("--moss-local-v1-5-prompt-wav", default="")
    parser.add_argument("--moss-local-v1-5-default-voice", default="default")
    parser.add_argument("--moss-local-v1-5-attn-impl", default="sdpa")
    parser.add_argument("--moss-local-v1-5-max-new-tokens", type=int, default=4096)
    parser.add_argument("--neutts-mini-language", default="ja", choices=["ja", "en", "fr", "de", "es", "pt", "it", "ko", "zh"])
    parser.add_argument("--neutts-mini-default-voice", default="default", choices=["default", "amelia", "oscar", "jonas", "lucia", "camille", "wei", "lena", "felix", "carmen", "diego", "chloe", "louis", "giulia", "marco", "haruka", "kenji", "minji", "junho", "rafael", "beatriz", "mei", "hao", "clone"])
    parser.add_argument("--neutts-mini-prompt-wav", default="")
    parser.add_argument("--neutts-mini-prompt-text", default="")
    parser.add_argument("--neutts-backbone-repo", default="neuphonic/neutts-air")
    parser.add_argument("--neutts-codec-repo", default="neuphonic/neucodec")
    parser.add_argument("--neutts-default-voice", default="jo")
    parser.add_argument("--voxtream3-language", default="ja", choices=["ja", "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bs", "ca", "cmn", "cs", "cy", "da", "de", "el", "en", "es", "et", "eu", "fa", "fi", "fr", "ga", "gn", "gu", "he", "hi", "hr", "hu", "hy", "id", "is", "it", "ka", "kk", "kn", "ko", "ku", "ky", "lt", "lv", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "nb", "ne", "nl", "om", "or", "pa", "pl", "pt", "ro", "ru", "sd", "sk", "sl", "sq", "sr", "sv", "sw", "ta", "te", "th", "ti", "tr", "tt", "ug", "uk", "ur", "uz", "vi", "yue"])
    parser.add_argument("--voxtream3-default-voice", default="ja-female", choices=["ja-female", "ja-male", "clone"])
    parser.add_argument("--voxtream3-prompt-wav", default="")
    parser.add_argument("--voxcpm-hf-model", default="openbmb/VoxCPM2")
    parser.add_argument("--voxcpm-cfg-value", type=float, default=2.0)
    parser.add_argument("--voxcpm-inference-timesteps", type=int, default=10)
    parser.add_argument("--voxtral-hf-model", default="mistralai/Voxtral-4B-TTS-2603")
    parser.add_argument("--voxtral-default-voice", default="neutral_female")
    parser.add_argument("--voxtral-backend-port", type=int, default=5001)
    parser.add_argument("--sarashina-hf-model", default="sbintuitions/sarashina2.2-tts")
    parser.add_argument("--sarashina-use-vllm", action="store_true")
    parser.add_argument("--sarashina-prompt-wav", default="")
    parser.add_argument("--sarashina-prompt-text", default="")
    parser.add_argument("--sarashina-default-voice", default="default")
    parser.add_argument("--chatterbox-language", default="ja")
    parser.add_argument("--chatterbox-t3-model", default="v3", choices=["v3", "v2"])
    parser.add_argument("--chatterbox-prompt-wav", default="")
    parser.add_argument("--chatterbox-default-voice", default="default")
    parser.add_argument("--zonos-hf-model", default="Zyphra/Zonos-v0.1-transformer")
    parser.add_argument("--zonos-language", default="ja")
    parser.add_argument("--zonos-prompt-wav", default="")
    parser.add_argument("--zonos-default-voice", default="default")
    parser.add_argument("--zonos2-hf-model", default="Zyphra/ZONOS2")
    parser.add_argument(
        "--zonos2-language",
        default="ja",
        choices=["en_us", "en_gb", "fr_fr", "de", "es", "it", "pt_br", "ja", "cmn", "ko"],
    )
    parser.add_argument("--zonos2-prompt-wav", default="")
    parser.add_argument("--zonos2-default-voice", default="default")
    parser.add_argument("--zonos2-default-ref", default="AmericanFemale.mp3")
    parser.add_argument("--zonos2-no-accurate-mode", action="store_true")
    parser.add_argument("--zonos2-seed", type=int, default=-1)
    parser.add_argument("--zonos2-backend-port", type=int, default=5003)
    parser.add_argument("--zonos3-mini-language", default="ja")
    parser.add_argument("--zonos3-mini-prompt-wav", default="")
    parser.add_argument("--zonos3-mini-default-voice", choices=["default", "clone"], default="default")
    parser.add_argument("--zonos3-mini-speaking-rate", type=float, default=0.0)
    parser.add_argument("--zonos3-mini-speaker-cfg-scale", type=float, default=1.0)
    parser.add_argument("--outetts-model-size", default="0.6B")
    parser.add_argument("--outetts-backend", default="HF")
    parser.add_argument("--outetts-default-speaker", default="EN-FEMALE-1-NEUTRAL")
    parser.add_argument("--outetts-prompt-wav", default="")
    parser.add_argument("--outetts-prompt-text", default="")
    parser.add_argument("--outetts-default-voice", default="default")
    parser.add_argument("--dia-hf-model", default="nari-labs/Dia-1.6B-0626")
    parser.add_argument("--dia-compute-dtype", default="float16")
    parser.add_argument("--dia-prompt-wav", default="")
    parser.add_argument("--dia-prompt-text", default="")
    parser.add_argument("--dia-default-voice", default="default")
    parser.add_argument("--openvoice-language", default="JP")
    parser.add_argument("--openvoice-prompt-wav", default="")
    parser.add_argument("--openvoice-default-voice", default="default")
    parser.add_argument("--orpheus-hf-model", default="canopylabs/orpheus-tts-0.1-finetune-prod")
    parser.add_argument("--orpheus-default-voice", default="tara")
    parser.add_argument("--orpheus-max-model-len", type=int, default=2048)
    parser.add_argument("--cosyvoice-hf-model", default="FunAudioLLM/CosyVoice2-0.5B")
    parser.add_argument("--cosyvoice-prompt-wav", default="")
    parser.add_argument("--cosyvoice-prompt-text", default="")
    parser.add_argument("--cosyvoice-default-voice", default="default")
    parser.add_argument("--cosyvoice3-hf-model", default="FunAudioLLM/Fun-CosyVoice3-0.5B-2512")
    parser.add_argument("--cosyvoice3-prompt-wav", default="")
    parser.add_argument("--cosyvoice3-prompt-text", default="")
    parser.add_argument("--cosyvoice3-instruct", default="")
    parser.add_argument("--cosyvoice3-default-voice", default="default")
    parser.add_argument("--spark-hf-model", default="SparkAudio/Spark-TTS-0.5B")
    parser.add_argument("--spark-default-voice", default="default")
    parser.add_argument("--spark-default-gender", default="female")
    parser.add_argument("--spark-default-pitch", default="moderate")
    parser.add_argument("--spark-default-speed", default="moderate")
    parser.add_argument("--spark-prompt-wav", default="")
    parser.add_argument("--spark-prompt-text", default="")
    parser.add_argument("--vibevoice-hf-model", default="microsoft/VibeVoice-Realtime-0.5B")
    parser.add_argument("--vibevoice-default-speaker", default="jp-Spk1_woman")
    parser.add_argument("--vibevoice-ddpm-steps", type=int, default=5)
    parser.add_argument("--vibevoice-cfg-scale", type=float, default=1.5)
    parser.add_argument("--omnivoice-hf-model", default="k2-fsa/OmniVoice")
    parser.add_argument("--omnivoice-language", default="ja")
    parser.add_argument("--omnivoice-default-voice", default="auto")
    parser.add_argument("--omnivoice-prompt-wav", default="")
    parser.add_argument("--omnivoice-prompt-text", default="")
    parser.add_argument("--omnivoice-instruct", default="")
    parser.add_argument("--omnivoice-num-steps", type=int, default=32)
    parser.add_argument("--omnivoice-guidance-scale", type=float, default=2.0)
    parser.add_argument("--fireredtts2-hf-model", default="FireRedTeam/FireRedTTS2")
    parser.add_argument("--fireredtts2-generation-mode", default="monologue", choices=["monologue", "dialogue"])
    parser.add_argument("--fireredtts2-default-voice", default="random")
    parser.add_argument("--fireredtts2-prompt-wav", default="")
    parser.add_argument("--fireredtts2-prompt-text", default="")
    parser.add_argument("--fireredtts2-temperature", type=float, default=0.75)
    parser.add_argument("--fireredtts2-topk", type=int, default=20)
    parser.add_argument("--fireredtts2-no-bf16", action="store_true")
    parser.add_argument("--indextts2-hf-model", default="IndexTeam/IndexTTS-2")
    parser.add_argument("--indextts2-default-voice", default="default")
    parser.add_argument("--indextts2-prompt-wav", default="")
    parser.add_argument("--indextts2-emotion-wav", default="")
    parser.add_argument("--indextts2-emotion-text", default="")
    parser.add_argument("--indextts2-emotion-vector", default="")
    parser.add_argument("--indextts2-emotion-alpha", type=float, default=0.6)
    parser.add_argument("--indextts2-use-random", action="store_true")
    parser.add_argument("--indextts2-no-fp16", action="store_true")
    parser.add_argument("--indextts25-language", choices=["ja", "en", "zh", "es", "ar"], default="ja")
    parser.add_argument("--indextts25-default-voice", choices=["default", "clone"], default="default")
    parser.add_argument("--indextts25-prompt-wav", default="")
    parser.add_argument("--bark-default-voice", default="v2/en_speaker_6")
    parser.add_argument("--bark-use-small-models", action="store_true")
    parser.add_argument("--chattts-default-voice", default="default")
    parser.add_argument("--chattts-seed", type=int, default=2)
    parser.add_argument("--chattts-temperature", type=float, default=0.3)
    parser.add_argument("--csm-hf-model", default="sesame/csm-1b")
    parser.add_argument("--csm-llama-model", default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--csm-default-voice", default="default")
    parser.add_argument("--csm-default-speaker", type=int, default=0)
    parser.add_argument("--csm-max-audio-length-ms", type=int, default=10000)
    parser.add_argument("--csm-temperature", type=float, default=0.9)
    parser.add_argument("--misotts-hf-model", default="MisoLabs/MisoTTS")
    parser.add_argument("--misotts-default-voice", default="default")
    parser.add_argument("--misotts-default-speaker", type=int, default=0)
    parser.add_argument("--misotts-prompt-wav", default="")
    parser.add_argument("--misotts-prompt-text", default="")
    parser.add_argument("--misotts-max-audio-length-ms", type=int, default=30000)
    parser.add_argument("--misotts-temperature", type=float, default=0.9)
    parser.add_argument("--misotts-topk", type=int, default=50)
    parser.add_argument("--misotts-tokenizer-repo", default="unsloth/Llama-3.2-1B")
    parser.add_argument("--miotts-gguf-repo", default="Aratako/MioTTS-GGUF")
    parser.add_argument("--miotts-gguf-file", default="MioTTS-1.7B-Q8_0.gguf")
    parser.add_argument("--miotts-codec-model", default="Aratako/MioCodec-25Hz-44.1kHz-v2")
    parser.add_argument("--miotts-llama-cuda", default="cu124")
    parser.add_argument("--miotts-n-ctx", type=int, default=8192)
    parser.add_argument("--miotts-default-preset", default="jp_female")
    parser.add_argument("--miotts-prompt-wav", default="")
    parser.add_argument("--miotts-default-voice", default="default")
    parser.add_argument("--miotts-temperature", type=float, default=0.8)
    parser.add_argument("--miotts-top-p", type=float, default=1.0)
    parser.add_argument("--miotts-repetition-penalty", type=float, default=1.0)
    parser.add_argument("--miotts-max-tokens", type=int, default=700)
    parser.add_argument("--styletts2-default-voice", default="default")
    parser.add_argument("--styletts2-prompt-wav", default="")
    parser.add_argument("--styletts2-alpha", type=float, default=0.3)
    parser.add_argument("--styletts2-beta", type=float, default=0.7)
    parser.add_argument("--styletts2-diffusion-steps", type=int, default=5)
    parser.add_argument("--styletts2-embedding-scale", type=float, default=1.0)
    parser.add_argument("--maskgct-default-voice", default="default")
    parser.add_argument("--maskgct-prompt-wav", default="")
    parser.add_argument("--maskgct-prompt-text", default="")
    parser.add_argument("--maskgct-prompt-lang", default="en")
    parser.add_argument("--maskgct-target-lang", default="en")
    parser.add_argument("--gpt-sovits-version", default="v2")
    parser.add_argument("--gpt-sovits-default-voice", default="default")
    parser.add_argument("--gpt-sovits-prompt-wav", default="")
    parser.add_argument("--gpt-sovits-prompt-text", default="")
    parser.add_argument("--gpt-sovits-prompt-lang", default="en")
    parser.add_argument("--gpt-sovits-target-lang", default="en")
    parser.add_argument("--higgs-hf-model", default="bosonai/higgs-audio-v2-generation-3B-base")
    parser.add_argument("--higgs-hf-tokenizer", default="bosonai/higgs-audio-v2-tokenizer")
    parser.add_argument("--higgs-default-voice", default="default")
    parser.add_argument("--higgs-default-ref-voice", default="belinda")
    parser.add_argument("--higgs-prompt-wav", default="")
    parser.add_argument("--higgs-prompt-text", default="")
    parser.add_argument("--higgs-max-new-tokens", type=int, default=1024)
    parser.add_argument("--higgs-temperature", type=float, default=0.7)
    parser.add_argument("--higgs-v3-hf-model", default="bosonai/higgs-audio-v3-tts-4b")
    parser.add_argument("--higgs-v3-default-voice", default="default")
    parser.add_argument("--higgs-v3-prompt-wav", default="")
    parser.add_argument("--higgs-v3-prompt-text", default="")
    parser.add_argument("--higgs-v3-temperature", type=float, default=0.7)
    parser.add_argument("--higgs-v3-top-k", type=int, default=50)
    parser.add_argument("--higgs-v3-max-new-tokens", type=int, default=2048)
    parser.add_argument("--higgs-v3-backend-port", type=int, default=5002)
    parser.add_argument("--dots-tts-hf-model", default="rednote-hilab/dots.tts-base")
    parser.add_argument("--dots-tts-default-voice", default="default")
    parser.add_argument("--dots-tts-prompt-wav", default="")
    parser.add_argument("--dots-tts-prompt-text", default="")
    parser.add_argument("--dots-tts-language", default="auto_detect")
    parser.add_argument("--dots-tts-precision", default="bfloat16")
    parser.add_argument("--dots-tts-num-steps", type=int, default=10)
    parser.add_argument("--dots-tts-guidance-scale", type=float, default=1.2)
    parser.add_argument("--dots-tts-speaker-scale", type=float, default=1.5)
    parser.add_argument("--dots-tts-max-generate-length", type=int, default=500)
    parser.add_argument("--lfm2-audio-jp-hf-model", default="LiquidAI/LFM2.5-Audio-1.5B-JP")
    parser.add_argument("--lfm2-audio-jp-system-prompt", default="Perform TTS in japanese.")
    parser.add_argument("--lfm2-audio-jp-max-new-tokens", type=int, default=1024)
    parser.add_argument("--lfm2-audio-jp-audio-temperature", type=float, default=0.8)
    parser.add_argument("--lfm2-audio-jp-audio-top-k", type=int, default=64)
    parser.add_argument(
        "--magpie-tts-language", choices=["ar", "de", "en", "es", "fr", "hi", "it", "ja", "ko", "pt", "vi", "zh"],
        default="ja",
    )
    parser.add_argument("--magpie-tts-default-voice", choices=["aria", "jason", "john", "leo", "sofia"], default="sofia")
    parser.add_argument("--magpie-tts-text-normalization", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ming3-tts-language-id", choices=["ja", "ko", "de", "fr", "es", "zh", "en"], default="ja")
    parser.add_argument("--ming3-tts-default-voice", choices=["default", "clone"], default="default")
    parser.add_argument("--ming3-tts-prompt-wav", default="")
    parser.add_argument("--ming3-tts-prompt-text", default="")
    parser.add_argument("--ming-omni-tts-hf-model", default="inclusionAI/Ming-omni-tts-16.8B-A3B")
    parser.add_argument("--ming-omni-tts-default-voice", default="default")
    parser.add_argument("--ming-omni-tts-prompt-wav", default="")
    parser.add_argument("--ming-omni-tts-prompt-text", default="")
    parser.add_argument(
        "--ming-omni-tts-gen-prompt",
        default="Please generate speech based on the following description.\n",
    )
    parser.add_argument("--ming-omni-tts-max-decode-steps", type=int, default=200)
    parser.add_argument("--ming-omni-tts-cfg", type=float, default=2.0)
    parser.add_argument("--ming-omni-tts-sigma", type=float, default=0.25)
    parser.add_argument("--ming-omni-tts-temperature", type=float, default=0.0)
    parser.add_argument("--ming-omni-tts-task", default="speech", choices=["speech", "music", "tta"])
    parser.add_argument("--ming-omni-tts-style", default="")
    parser.add_argument("--ming-omni-tts-emotion", default="")
    parser.add_argument("--ming-omni-tts-dialect", default="")
    parser.add_argument("--serifu-tts-default-voice", default="Shiori", choices=["Shiori", "Nagi", "Koharu", "Rin", "Toya", "Gen"])
    parser.add_argument("--serifu-tts-seed", type=int, default=0)
    parser.add_argument("--supertonic-model", default="supertonic-3")
    parser.add_argument("--supertonic-default-voice", default="M1")
    parser.add_argument("--supertonic-default-lang", default="en")
    parser.add_argument("--supertonic-total-steps", type=int, default=5)
    parser.add_argument("--kitten-tts-hf-model", default="KittenML/kitten-tts-mini-0.8")
    parser.add_argument("--kitten-tts-default-voice", default="Jasper")
    parser.add_argument("--kitten-tts2-mini-weights", default="int8", choices=["int8", "int4"])
    parser.add_argument("--kitten-tts2-mini-default-voice", default="Yuki", choices=["Yuki", "Sakura", "Haruka", "Aoi", "Haruto", "Eleanor", "Martha", "Serena", "Iris", "Grace", "Edith", "Diana", "Otis", "Vincent", "Max", "Danny", "Lena", "Greta", "Jonas", "Felix", "Lucia", "Carmen", "Javier", "Diego", "Giulia", "Chiara", "Marco", "Luca", "Beatriz", "Camila", "Rafael", "Thiago", "Anastasia", "Natasha", "Dmitri", "Ivan", "Priya", "Ananya", "Arjun", "Vikram", "Freja", "Mads", "Rasmus", "Aino", "Helmi", "Eero", "Juho", "Ville", "Camille", "Chloe", "Manon", "Louis", "Antoine", "Julien", "Mathis", "Etienne", "Seoyeon", "Minjun", "Jihoon", "Sanne", "Fenna", "Daan", "Bram", "Joris", "Astrid", "Elsa", "Oskar", "Zawadi", "Neema", "Baraka", "Juma", "Elif", "Zeynep"])
    parser.add_argument("--kitten-tts2-hf-model", default="KittenML/kitten-tts-2")
    parser.add_argument(
        "--kitten-tts2-weights", default="packed", choices=["packed", "emb4", "full"]
    )
    parser.add_argument(
        "--kitten-tts2-decoder", default="default", choices=["default", "student_w4"]
    )
    parser.add_argument("--kitten-tts2-default-voice", default="JapaneseAnimeHeroine")
    parser.add_argument("--kitten-tts2-prompt-wav", default="")
    parser.add_argument("--kitten-tts2-prompt-text", default="")
    parser.add_argument(
        "--kitten-tts2-preset", default="stable", choices=["stable", "expressive"]
    )
    parser.add_argument("--kitten-tts2-seed", type=int, default=-1)
    parser.add_argument("--sine-wave-tts-ref", default="v0.1.0")
    parser.add_argument("--sine-wave-tts-default-speaker", default="default")
    parser.add_argument("--sine-wave-tts-default-emotion", default="neutral")
    parser.add_argument("--sine-wave-tts-backend-port", type=int, default=5006)
    parser.add_argument("--dramabox-hf-model", default="ResembleAI/Dramabox")
    parser.add_argument("--dramabox-gemma-repo", default="unsloth/gemma-3-12b-it-bnb-4bit")
    parser.add_argument("--dramabox-default-voice", default="default")
    parser.add_argument("--dramabox-default-ref-voice", default="female_american")
    parser.add_argument("--dramabox-prompt-wav", default="")
    parser.add_argument("--dramabox-dtype", default="bf16")
    parser.add_argument("--dramabox-cfg-scale", type=float, default=2.5)
    parser.add_argument("--dramabox-stg-scale", type=float, default=1.5)
    parser.add_argument("--dramabox-duration-multiplier", type=float, default=1.1)
    parser.add_argument("--dramabox-seed", type=int, default=42)
    parser.add_argument("--dramabox-compile", action="store_true")
    parser.add_argument("--dramabox-no-bnb-4bit", action="store_true")
    parser.add_argument("--scenema-default-voice", default="default")
    parser.add_argument("--scenema-default-gender", default="male")
    parser.add_argument("--scenema-prompt-wav", default="")
    parser.add_argument("--scenema-gemma-quantize", default="nf4")
    parser.add_argument("--scenema-seed", type=int, default=-1)
    parser.add_argument("--scenema-pace", type=float, default=1.5)
    parser.add_argument("--scenema-no-validate", action="store_true")
    parser.add_argument("--scenema-min-match-ratio", type=float, default=0.90)
    parser.add_argument("--scenema-skip-vc", action="store_true")
    parser.add_argument("--scenema-vc-steps", type=int, default=25)
    parser.add_argument("--scenema-vc-cfg-rate", type=float, default=0.5)
    parser.add_argument("--scenema-background-sfx", action="store_true")
    parser.add_argument("--vyvo-hf-model", default="Vyvo/Vyvo-Multilingual-v0.1")
    parser.add_argument("--vyvo-mimi-repo", default="kyutai/mimi")
    parser.add_argument("--vyvo-prompt-wav", default="")
    parser.add_argument("--vyvo-prompt-text", default="")
    parser.add_argument("--vyvo-default-voice", default="clone")
    parser.add_argument("--vyvo-temperature", type=float, default=0.7)
    parser.add_argument("--vyvo-top-p", type=float, default=0.9)
    parser.add_argument("--vyvo-repetition-penalty", type=float, default=1.1)
    parser.add_argument("--vyvo-max-new-tokens", type=int, default=9600)
    parser.add_argument("--vyvo-min-new-tokens", type=int, default=960)
    parser.add_argument("--speech-cpp-version", default="0.8.6")
    parser.add_argument("--speech-cpp-model", default="qwen3-tts-0.6b")
    parser.add_argument("--speech-cpp-default-voice", default="default")
    parser.add_argument("--speech-cpp-qwen3-speaker", default="ono_anna")
    parser.add_argument("--speech-cpp-prompt-wav", default="")
    parser.add_argument("--speech-cpp-instructions", default="")
    parser.add_argument("--speech-cpp-language", default="ja")
    parser.add_argument("--speech-cpp-steps", type=int, default=0)
    parser.add_argument("--speech-cpp-device", default="auto")
    parser.add_argument("--speech-cpp-no-vulkan", action="store_true")
    parser.add_argument("--speech-cpp-backend-port", type=int, default=5007)
    parser.add_argument("--drama3-v2-model", choices=["PRQ2_G16", "PRQ3_G16"], default="PRQ2_G16")
    parser.add_argument("--drama3-v2-default-voice", choices=["default", "clone"], default="default")
    parser.add_argument("--drama3-v2-prompt-wav", default="")
    parser.add_argument("--drama3-v2-prompt-text", default="")
    parser.add_argument("--drama3-v2-voice-caption", default="")
    parser.add_argument("--drama3-v2-style-caption", default="")
    parser.add_argument("--drama3-v2-temperature", type=float, default=0.7)
    parser.add_argument("--drama3-v2-top-p", type=float, default=0.7)
    parser.add_argument("--drama3-v2-top-k", type=int, default=30)
    parser.add_argument("--drama3-v2-max-seconds", type=int, default=30)
    parser.add_argument("--drama3-v2-backend-port", type=int, default=5011)
    parser.add_argument("--drama3-model", choices=["small", "japanese"], default="small")
    parser.add_argument("--drama3-hf-revision", default="4a3078e885344bb9b24d511cec389d2726854d15")
    parser.add_argument("--drama3-japanese-hf-revision", default="cca4c0d8cfab67a2bccbb634d52e544199ac5108")
    parser.add_argument("--drama3-cuda-arch", default="")
    parser.add_argument("--drama3-default-voice", default="default")
    parser.add_argument("--drama3-prompt-wav", default="")
    parser.add_argument("--drama3-prompt-text", default="")
    parser.add_argument("--drama3-instructions", default="")
    parser.add_argument("--drama3-temperature", type=float, default=0.7)
    parser.add_argument("--drama3-top-p", type=float, default=0.7)
    parser.add_argument("--drama3-top-k", type=int, default=30)
    parser.add_argument("--drama3-max-tokens", type=int, default=1024)
    parser.add_argument("--drama3-context-length", type=int, default=4096)
    parser.add_argument("--drama3-max-pause-frames", type=int, default=10)
    parser.add_argument("--drama3-backend-port", type=int, default=5010)
    parser.add_argument("--ace-music-version", default="0.1.1")
    parser.add_argument("--ace-music-precision", choices=["auto", "bf16", "int8", "int4", "fp8"], default="auto")
    parser.add_argument("--ace-music-lyrics", default="")
    parser.add_argument("--ace-music-duration", type=float, default=30.0)
    parser.add_argument("--ace-music-max-duration", type=float, default=60.0)
    parser.add_argument("--ace-music-abc", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ace-music-backend-port", type=int, default=23765)
    parser.add_argument("--root-dir", default="/content/openai-compatible-local-tts")
    return parser.parse_args()


def main():
    args = parse_args()
    settings = Settings(
        engine=args.engine,
        expose_public_url=args.expose_public_url,
        dry_run=args.dry_run,
        test_text=args.test_text,
        test_speed=args.test_speed,
        test_voice=args.test_voice,
        openai_model_id=args.openai_model_id,
        f5tts_model=args.f5tts_model,
        f5tts_ckpt_file=args.f5tts_ckpt_file,
        f5tts_vocab_file=args.f5tts_vocab_file,
        fish_speech_model=args.fish_speech_model,
        irodori_hf_checkpoint=args.irodori_hf_checkpoint,
        irodori_codec_repo=args.irodori_codec_repo,
        irodori_model_precision=args.irodori_model_precision,
        irodori_codec_precision=args.irodori_codec_precision,
        irodori_prompt_wav=args.irodori_prompt_wav,
        irodori_default_voice=args.irodori_default_voice,
        irodori_large_hf_checkpoint=args.irodori_large_hf_checkpoint,
        irodori_large_codec_repo=args.irodori_large_codec_repo,
        irodori_large_model_precision=args.irodori_large_model_precision,
        irodori_large_codec_precision=args.irodori_large_codec_precision,
        irodori_large_prompt_wav=args.irodori_large_prompt_wav,
        irodori_large_default_voice=args.irodori_large_default_voice,
        irodori_large_default_instructions=args.irodori_large_default_instructions,
        irodori_mf_hf_checkpoint=args.irodori_mf_hf_checkpoint,
        irodori_mf_codec_repo=args.irodori_mf_codec_repo,
        irodori_mf_model_precision=args.irodori_mf_model_precision,
        irodori_mf_codec_precision=args.irodori_mf_codec_precision,
        irodori_mf_prompt_wav=args.irodori_mf_prompt_wav,
        irodori_mf_default_voice=args.irodori_mf_default_voice,
        irodori_v5_hf_checkpoint=args.irodori_v5_hf_checkpoint,
        irodori_v5_codec_repo=args.irodori_v5_codec_repo,
        irodori_v5_model_precision=args.irodori_v5_model_precision,
        irodori_v5_codec_precision=args.irodori_v5_codec_precision,
        irodori_v5_num_steps=args.irodori_v5_num_steps,
        irodori_v5_prompt_wav=args.irodori_v5_prompt_wav,
        irodori_v5_default_voice=args.irodori_v5_default_voice,
        irodori_v5_voice_caption=args.irodori_v5_voice_caption,
        irodori_v5_default_instructions=args.irodori_v5_default_instructions,
        irodori_v5_pdd_hf_checkpoint=args.irodori_v5_pdd_hf_checkpoint,
        irodori_v5_pdd_codec_repo=args.irodori_v5_pdd_codec_repo,
        irodori_v5_pdd_model_precision=args.irodori_v5_pdd_model_precision,
        irodori_v5_pdd_codec_precision=args.irodori_v5_pdd_codec_precision,
        irodori_v5_pdd_decoder=args.irodori_v5_pdd_decoder,
        irodori_v5_pdd_decoder_repo=args.irodori_v5_pdd_decoder_repo,
        irodori_v5_pdd_prompt_wav=args.irodori_v5_pdd_prompt_wav,
        irodori_v5_pdd_default_voice=args.irodori_v5_pdd_default_voice,
        irodori_v5_pdd_voice_caption=args.irodori_v5_pdd_voice_caption,
        irodori_v5_pdd_default_instructions=args.irodori_v5_pdd_default_instructions,
        irodori_anime_hf_checkpoint=args.irodori_anime_hf_checkpoint,
        irodori_anime_codec_repo=args.irodori_anime_codec_repo,
        irodori_anime_model_precision=args.irodori_anime_model_precision,
        irodori_anime_codec_precision=args.irodori_anime_codec_precision,
        irodori_lite_hf_checkpoint=args.irodori_lite_hf_checkpoint,
        irodori_lite_checkpoint_file=args.irodori_lite_checkpoint_file,
        irodori_lite_codec_repo=args.irodori_lite_codec_repo,
        irodori_lite_codec_int4=args.irodori_lite_codec_int4,
        kokoro_default_voice=args.kokoro_default_voice,
        kokoro_default_lang_code=args.kokoro_default_lang_code,
        kokoro_onnx_hf_model=args.kokoro_onnx_hf_model,
        kokoro_onnx_default_voice=args.kokoro_onnx_default_voice,
        kokoro_onnx_default_lang_code=args.kokoro_onnx_default_lang_code,
        kokoro_onnx_provider=args.kokoro_onnx_provider,
        kyutai_hf_repo=args.kyutai_hf_repo,
        kyutai_voice_repo=args.kyutai_voice_repo,
        kyutai_voice=args.kyutai_voice,
        kyutai_prompt_wav=args.kyutai_prompt_wav,
        kyutai_default_voice=args.kyutai_default_voice,
        pokka_variant=args.pokka_variant,
        pokka_language=args.pokka_language,
        pokka_default_voice=args.pokka_default_voice,
        pokka_prompt_wav=args.pokka_prompt_wav,
        pocket_language=args.pocket_language,
        pocket_default_speaker=args.pocket_default_speaker,
        pocket_prompt_wav=args.pocket_prompt_wav,
        pocket_default_voice=args.pocket_default_voice,
        phonon_temperature=args.phonon_temperature,
        awa_tts_voice_model=args.awa_tts_voice_model,
        awa_tts_g2p_model=args.awa_tts_g2p_model,
        chibi_tts_model=args.chibi_tts_model,
        chibi_tts_default_voice=args.chibi_tts_default_voice,
        tsubu_tts_pitch=args.tsubu_tts_pitch,
        kome_tts_default_voice=args.kome_tts_default_voice,
        mame_tts_default_voice=args.mame_tts_default_voice,
        tiny_voca_default_voice=args.tiny_voca_default_voice,
        melo_language=args.melo_language,
        melo_default_voice=args.melo_default_voice,
        style_bert_model_repo=args.style_bert_model_repo,
        style_bert_model_subdir=args.style_bert_model_subdir,
        style_bert_model_name=args.style_bert_model_name,
        style_bert_speaker_id=args.style_bert_speaker_id,
        style_bert_style=args.style_bert_style,
        piper_voice=args.piper_voice,
        piper_speaker_id=args.piper_speaker_id,
        piper_plus_model=args.piper_plus_model,
        longtail_tts_seed=args.longtail_tts_seed,
        longtail_tts_max_new_tokens=args.longtail_tts_max_new_tokens,
        qwen3_hf_model=args.qwen3_hf_model,
        qwen3_language=args.qwen3_language,
        qwen3_default_speaker=args.qwen3_default_speaker,
        audio8_hf_model=args.audio8_hf_model,
        audio8_prompt_wav=args.audio8_prompt_wav,
        audio8_prompt_text=args.audio8_prompt_text,
        audio8_default_voice=args.audio8_default_voice,
        audio8_device=args.audio8_device,
        audio8_dtype=args.audio8_dtype,
        audio8_max_new_tokens=args.audio8_max_new_tokens,
        audio8_temperature=args.audio8_temperature,
        audio8_top_p=args.audio8_top_p,
        audio8_top_k=args.audio8_top_k,
        breeze_tts2_hf_model=args.breeze_tts2_hf_model,
        breeze_tts2_prompt_wav=args.breeze_tts2_prompt_wav,
        breeze_tts2_prompt_text=args.breeze_tts2_prompt_text,
        breeze_tts2_default_voice=args.breeze_tts2_default_voice,
        breeze_tts2_default_instructions=args.breeze_tts2_default_instructions,
        breeze_tts2_seed=args.breeze_tts2_seed,
        breeze_tts2_instruction_cfg_scale=args.breeze_tts2_instruction_cfg_scale,
        breeze_tts2_backend_port=args.breeze_tts2_backend_port,
        zerotts_hf_model=args.zerotts_hf_model,
        zerotts_default_voice=args.zerotts_default_voice,
        zerotts_cfg_scale=args.zerotts_cfg_scale,
        zerotts_audio_temperature=args.zerotts_audio_temperature,
        zerotts_audio_topk=args.zerotts_audio_topk,
        zerotts_audio_topp=args.zerotts_audio_topp,
        zerotts_audio_repetition_penalty=args.zerotts_audio_repetition_penalty,
        moss_tts_nano_hf_model=args.moss_tts_nano_hf_model,
        moss_tts_nano_mode=args.moss_tts_nano_mode,
        moss_tts_v1_5_hf_model=args.moss_tts_v1_5_hf_model,
        moss_tts_v1_5_language=args.moss_tts_v1_5_language,
        moss_tts_v1_5_prompt_wav=args.moss_tts_v1_5_prompt_wav,
        moss_tts_v1_5_default_voice=args.moss_tts_v1_5_default_voice,
        moss_tts_v1_5_attn_impl=args.moss_tts_v1_5_attn_impl,
        moss_tts_v1_5_max_new_tokens=args.moss_tts_v1_5_max_new_tokens,
        moss_local_v1_5_hf_model=args.moss_local_v1_5_hf_model,
        moss_local_v1_5_language=args.moss_local_v1_5_language,
        moss_local_v1_5_prompt_wav=args.moss_local_v1_5_prompt_wav,
        moss_local_v1_5_default_voice=args.moss_local_v1_5_default_voice,
        moss_local_v1_5_attn_impl=args.moss_local_v1_5_attn_impl,
        moss_local_v1_5_max_new_tokens=args.moss_local_v1_5_max_new_tokens,
        neutts_mini_language=args.neutts_mini_language,
        neutts_mini_default_voice=args.neutts_mini_default_voice,
        neutts_mini_prompt_wav=args.neutts_mini_prompt_wav,
        neutts_mini_prompt_text=args.neutts_mini_prompt_text,
        neutts_backbone_repo=args.neutts_backbone_repo,
        neutts_codec_repo=args.neutts_codec_repo,
        neutts_default_voice=args.neutts_default_voice,
        voxtream3_language=args.voxtream3_language,
        voxtream3_default_voice=args.voxtream3_default_voice,
        voxtream3_prompt_wav=args.voxtream3_prompt_wav,
        voxcpm_hf_model=args.voxcpm_hf_model,
        voxcpm_cfg_value=args.voxcpm_cfg_value,
        voxcpm_inference_timesteps=args.voxcpm_inference_timesteps,
        voxtral_hf_model=args.voxtral_hf_model,
        voxtral_default_voice=args.voxtral_default_voice,
        voxtral_backend_port=args.voxtral_backend_port,
        sarashina_hf_model=args.sarashina_hf_model,
        sarashina_use_vllm=args.sarashina_use_vllm,
        sarashina_prompt_wav=args.sarashina_prompt_wav,
        sarashina_prompt_text=args.sarashina_prompt_text,
        sarashina_default_voice=args.sarashina_default_voice,
        chatterbox_language=args.chatterbox_language,
        chatterbox_t3_model=args.chatterbox_t3_model,
        chatterbox_prompt_wav=args.chatterbox_prompt_wav,
        chatterbox_default_voice=args.chatterbox_default_voice,
        zonos_hf_model=args.zonos_hf_model,
        zonos_language=args.zonos_language,
        zonos_prompt_wav=args.zonos_prompt_wav,
        zonos_default_voice=args.zonos_default_voice,
        zonos2_hf_model=args.zonos2_hf_model,
        zonos2_language=args.zonos2_language,
        zonos2_prompt_wav=args.zonos2_prompt_wav,
        zonos2_default_voice=args.zonos2_default_voice,
        zonos2_default_ref=args.zonos2_default_ref,
        zonos2_accurate_mode=not args.zonos2_no_accurate_mode,
        zonos2_seed=args.zonos2_seed,
        zonos2_backend_port=args.zonos2_backend_port,
        zonos3_mini_language=args.zonos3_mini_language,
        zonos3_mini_prompt_wav=args.zonos3_mini_prompt_wav,
        zonos3_mini_default_voice=args.zonos3_mini_default_voice,
        zonos3_mini_speaking_rate=args.zonos3_mini_speaking_rate,
        zonos3_mini_speaker_cfg_scale=args.zonos3_mini_speaker_cfg_scale,
        outetts_model_size=args.outetts_model_size,
        outetts_backend=args.outetts_backend,
        outetts_default_speaker=args.outetts_default_speaker,
        outetts_prompt_wav=args.outetts_prompt_wav,
        outetts_prompt_text=args.outetts_prompt_text,
        outetts_default_voice=args.outetts_default_voice,
        dia_hf_model=args.dia_hf_model,
        dia_compute_dtype=args.dia_compute_dtype,
        dia_prompt_wav=args.dia_prompt_wav,
        dia_prompt_text=args.dia_prompt_text,
        dia_default_voice=args.dia_default_voice,
        openvoice_language=args.openvoice_language,
        openvoice_prompt_wav=args.openvoice_prompt_wav,
        openvoice_default_voice=args.openvoice_default_voice,
        orpheus_hf_model=args.orpheus_hf_model,
        orpheus_default_voice=args.orpheus_default_voice,
        orpheus_max_model_len=args.orpheus_max_model_len,
        cosyvoice_hf_model=args.cosyvoice_hf_model,
        cosyvoice_prompt_wav=args.cosyvoice_prompt_wav,
        cosyvoice_prompt_text=args.cosyvoice_prompt_text,
        cosyvoice_default_voice=args.cosyvoice_default_voice,
        cosyvoice3_hf_model=args.cosyvoice3_hf_model,
        cosyvoice3_prompt_wav=args.cosyvoice3_prompt_wav,
        cosyvoice3_prompt_text=args.cosyvoice3_prompt_text,
        cosyvoice3_instruct=args.cosyvoice3_instruct,
        cosyvoice3_default_voice=args.cosyvoice3_default_voice,
        spark_hf_model=args.spark_hf_model,
        spark_default_voice=args.spark_default_voice,
        spark_default_gender=args.spark_default_gender,
        spark_default_pitch=args.spark_default_pitch,
        spark_default_speed=args.spark_default_speed,
        spark_prompt_wav=args.spark_prompt_wav,
        spark_prompt_text=args.spark_prompt_text,
        vibevoice_hf_model=args.vibevoice_hf_model,
        vibevoice_default_speaker=args.vibevoice_default_speaker,
        vibevoice_ddpm_steps=args.vibevoice_ddpm_steps,
        vibevoice_cfg_scale=args.vibevoice_cfg_scale,
        omnivoice_hf_model=args.omnivoice_hf_model,
        omnivoice_language=args.omnivoice_language,
        omnivoice_default_voice=args.omnivoice_default_voice,
        omnivoice_prompt_wav=args.omnivoice_prompt_wav,
        omnivoice_prompt_text=args.omnivoice_prompt_text,
        omnivoice_instruct=args.omnivoice_instruct,
        omnivoice_num_steps=args.omnivoice_num_steps,
        omnivoice_guidance_scale=args.omnivoice_guidance_scale,
        fireredtts2_hf_model=args.fireredtts2_hf_model,
        fireredtts2_generation_mode=args.fireredtts2_generation_mode,
        fireredtts2_default_voice=args.fireredtts2_default_voice,
        fireredtts2_prompt_wav=args.fireredtts2_prompt_wav,
        fireredtts2_prompt_text=args.fireredtts2_prompt_text,
        fireredtts2_temperature=args.fireredtts2_temperature,
        fireredtts2_topk=args.fireredtts2_topk,
        fireredtts2_use_bf16=not args.fireredtts2_no_bf16,
        indextts2_hf_model=args.indextts2_hf_model,
        indextts2_default_voice=args.indextts2_default_voice,
        indextts2_prompt_wav=args.indextts2_prompt_wav,
        indextts2_emotion_wav=args.indextts2_emotion_wav,
        indextts2_emotion_text=args.indextts2_emotion_text,
        indextts2_emotion_vector=args.indextts2_emotion_vector,
        indextts2_emotion_alpha=args.indextts2_emotion_alpha,
        indextts2_use_random=args.indextts2_use_random,
        indextts2_use_fp16=not args.indextts2_no_fp16,
        indextts25_language=args.indextts25_language,
        indextts25_default_voice=args.indextts25_default_voice,
        indextts25_prompt_wav=args.indextts25_prompt_wav,
        bark_default_voice=args.bark_default_voice,
        bark_use_small_models=args.bark_use_small_models,
        chattts_default_voice=args.chattts_default_voice,
        chattts_seed=args.chattts_seed,
        chattts_temperature=args.chattts_temperature,
        csm_hf_model=args.csm_hf_model,
        csm_llama_model=args.csm_llama_model,
        csm_default_voice=args.csm_default_voice,
        csm_default_speaker=args.csm_default_speaker,
        csm_max_audio_length_ms=args.csm_max_audio_length_ms,
        csm_temperature=args.csm_temperature,
        misotts_hf_model=args.misotts_hf_model,
        misotts_default_voice=args.misotts_default_voice,
        misotts_default_speaker=args.misotts_default_speaker,
        misotts_prompt_wav=args.misotts_prompt_wav,
        misotts_prompt_text=args.misotts_prompt_text,
        misotts_max_audio_length_ms=args.misotts_max_audio_length_ms,
        misotts_temperature=args.misotts_temperature,
        misotts_topk=args.misotts_topk,
        misotts_tokenizer_repo=args.misotts_tokenizer_repo,
        miotts_gguf_repo=args.miotts_gguf_repo,
        miotts_gguf_file=args.miotts_gguf_file,
        miotts_codec_model=args.miotts_codec_model,
        miotts_llama_cuda=args.miotts_llama_cuda,
        miotts_n_ctx=args.miotts_n_ctx,
        miotts_default_preset=args.miotts_default_preset,
        miotts_prompt_wav=args.miotts_prompt_wav,
        miotts_default_voice=args.miotts_default_voice,
        miotts_temperature=args.miotts_temperature,
        miotts_top_p=args.miotts_top_p,
        miotts_repetition_penalty=args.miotts_repetition_penalty,
        miotts_max_tokens=args.miotts_max_tokens,
        styletts2_default_voice=args.styletts2_default_voice,
        styletts2_prompt_wav=args.styletts2_prompt_wav,
        styletts2_alpha=args.styletts2_alpha,
        styletts2_beta=args.styletts2_beta,
        styletts2_diffusion_steps=args.styletts2_diffusion_steps,
        styletts2_embedding_scale=args.styletts2_embedding_scale,
        maskgct_default_voice=args.maskgct_default_voice,
        maskgct_prompt_wav=args.maskgct_prompt_wav,
        maskgct_prompt_text=args.maskgct_prompt_text,
        maskgct_prompt_lang=args.maskgct_prompt_lang,
        maskgct_target_lang=args.maskgct_target_lang,
        gpt_sovits_version=args.gpt_sovits_version,
        gpt_sovits_default_voice=args.gpt_sovits_default_voice,
        gpt_sovits_prompt_wav=args.gpt_sovits_prompt_wav,
        gpt_sovits_prompt_text=args.gpt_sovits_prompt_text,
        gpt_sovits_prompt_lang=args.gpt_sovits_prompt_lang,
        gpt_sovits_target_lang=args.gpt_sovits_target_lang,
        higgs_hf_model=args.higgs_hf_model,
        higgs_hf_tokenizer=args.higgs_hf_tokenizer,
        higgs_default_voice=args.higgs_default_voice,
        higgs_default_ref_voice=args.higgs_default_ref_voice,
        higgs_prompt_wav=args.higgs_prompt_wav,
        higgs_prompt_text=args.higgs_prompt_text,
        higgs_max_new_tokens=args.higgs_max_new_tokens,
        higgs_temperature=args.higgs_temperature,
        higgs_v3_hf_model=args.higgs_v3_hf_model,
        higgs_v3_default_voice=args.higgs_v3_default_voice,
        higgs_v3_prompt_wav=args.higgs_v3_prompt_wav,
        higgs_v3_prompt_text=args.higgs_v3_prompt_text,
        higgs_v3_temperature=args.higgs_v3_temperature,
        higgs_v3_top_k=args.higgs_v3_top_k,
        higgs_v3_max_new_tokens=args.higgs_v3_max_new_tokens,
        higgs_v3_backend_port=args.higgs_v3_backend_port,
        dots_tts_hf_model=args.dots_tts_hf_model,
        dots_tts_default_voice=args.dots_tts_default_voice,
        dots_tts_prompt_wav=args.dots_tts_prompt_wav,
        dots_tts_prompt_text=args.dots_tts_prompt_text,
        dots_tts_language=args.dots_tts_language,
        dots_tts_precision=args.dots_tts_precision,
        dots_tts_num_steps=args.dots_tts_num_steps,
        dots_tts_guidance_scale=args.dots_tts_guidance_scale,
        dots_tts_speaker_scale=args.dots_tts_speaker_scale,
        dots_tts_max_generate_length=args.dots_tts_max_generate_length,
        lfm2_audio_jp_hf_model=args.lfm2_audio_jp_hf_model,
        lfm2_audio_jp_system_prompt=args.lfm2_audio_jp_system_prompt,
        lfm2_audio_jp_max_new_tokens=args.lfm2_audio_jp_max_new_tokens,
        lfm2_audio_jp_audio_temperature=args.lfm2_audio_jp_audio_temperature,
        lfm2_audio_jp_audio_top_k=args.lfm2_audio_jp_audio_top_k,
        magpie_tts_language=args.magpie_tts_language,
        magpie_tts_default_voice=args.magpie_tts_default_voice,
        magpie_tts_text_normalization=args.magpie_tts_text_normalization,
        ming3_tts_language_id=args.ming3_tts_language_id,
        ming3_tts_default_voice=args.ming3_tts_default_voice,
        ming3_tts_prompt_wav=args.ming3_tts_prompt_wav,
        ming3_tts_prompt_text=args.ming3_tts_prompt_text,
        ming_omni_tts_hf_model=args.ming_omni_tts_hf_model,
        ming_omni_tts_default_voice=args.ming_omni_tts_default_voice,
        ming_omni_tts_prompt_wav=args.ming_omni_tts_prompt_wav,
        ming_omni_tts_prompt_text=args.ming_omni_tts_prompt_text,
        ming_omni_tts_gen_prompt=args.ming_omni_tts_gen_prompt,
        ming_omni_tts_max_decode_steps=args.ming_omni_tts_max_decode_steps,
        ming_omni_tts_cfg=args.ming_omni_tts_cfg,
        ming_omni_tts_sigma=args.ming_omni_tts_sigma,
        ming_omni_tts_temperature=args.ming_omni_tts_temperature,
        ming_omni_tts_task=args.ming_omni_tts_task,
        ming_omni_tts_style=args.ming_omni_tts_style,
        ming_omni_tts_emotion=args.ming_omni_tts_emotion,
        ming_omni_tts_dialect=args.ming_omni_tts_dialect,
        serifu_tts_default_voice=args.serifu_tts_default_voice,
        serifu_tts_seed=args.serifu_tts_seed,
        supertonic_model=args.supertonic_model,
        supertonic_default_voice=args.supertonic_default_voice,
        supertonic_default_lang=args.supertonic_default_lang,
        supertonic_total_steps=args.supertonic_total_steps,
        kitten_tts_hf_model=args.kitten_tts_hf_model,
        kitten_tts_default_voice=args.kitten_tts_default_voice,
        kitten_tts2_mini_weights=args.kitten_tts2_mini_weights,
        kitten_tts2_mini_default_voice=args.kitten_tts2_mini_default_voice,
        kitten_tts2_hf_model=args.kitten_tts2_hf_model,
        kitten_tts2_weights=args.kitten_tts2_weights,
        kitten_tts2_decoder=args.kitten_tts2_decoder,
        kitten_tts2_default_voice=args.kitten_tts2_default_voice,
        kitten_tts2_prompt_wav=args.kitten_tts2_prompt_wav,
        kitten_tts2_prompt_text=args.kitten_tts2_prompt_text,
        kitten_tts2_preset=args.kitten_tts2_preset,
        kitten_tts2_seed=args.kitten_tts2_seed,
        sine_wave_tts_ref=args.sine_wave_tts_ref,
        sine_wave_tts_default_speaker=args.sine_wave_tts_default_speaker,
        sine_wave_tts_default_emotion=args.sine_wave_tts_default_emotion,
        sine_wave_tts_backend_port=args.sine_wave_tts_backend_port,
        dramabox_hf_model=args.dramabox_hf_model,
        dramabox_gemma_repo=args.dramabox_gemma_repo,
        dramabox_default_voice=args.dramabox_default_voice,
        dramabox_default_ref_voice=args.dramabox_default_ref_voice,
        dramabox_prompt_wav=args.dramabox_prompt_wav,
        dramabox_dtype=args.dramabox_dtype,
        dramabox_cfg_scale=args.dramabox_cfg_scale,
        dramabox_stg_scale=args.dramabox_stg_scale,
        dramabox_duration_multiplier=args.dramabox_duration_multiplier,
        dramabox_seed=args.dramabox_seed,
        dramabox_compile=args.dramabox_compile,
        dramabox_bnb_4bit=not args.dramabox_no_bnb_4bit,
        scenema_default_voice=args.scenema_default_voice,
        scenema_default_gender=args.scenema_default_gender,
        scenema_prompt_wav=args.scenema_prompt_wav,
        scenema_gemma_quantize=args.scenema_gemma_quantize,
        scenema_seed=args.scenema_seed,
        scenema_pace=args.scenema_pace,
        scenema_validate=not args.scenema_no_validate,
        scenema_min_match_ratio=args.scenema_min_match_ratio,
        scenema_skip_vc=args.scenema_skip_vc,
        scenema_vc_steps=args.scenema_vc_steps,
        scenema_vc_cfg_rate=args.scenema_vc_cfg_rate,
        scenema_background_sfx=args.scenema_background_sfx,
        vyvo_hf_model=args.vyvo_hf_model,
        vyvo_mimi_repo=args.vyvo_mimi_repo,
        vyvo_prompt_wav=args.vyvo_prompt_wav,
        vyvo_prompt_text=args.vyvo_prompt_text,
        vyvo_default_voice=args.vyvo_default_voice,
        vyvo_temperature=args.vyvo_temperature,
        vyvo_top_p=args.vyvo_top_p,
        vyvo_repetition_penalty=args.vyvo_repetition_penalty,
        vyvo_max_new_tokens=args.vyvo_max_new_tokens,
        vyvo_min_new_tokens=args.vyvo_min_new_tokens,
        speech_cpp_version=args.speech_cpp_version,
        speech_cpp_model=args.speech_cpp_model,
        speech_cpp_default_voice=args.speech_cpp_default_voice,
        speech_cpp_qwen3_speaker=args.speech_cpp_qwen3_speaker,
        speech_cpp_prompt_wav=args.speech_cpp_prompt_wav,
        speech_cpp_instructions=args.speech_cpp_instructions,
        speech_cpp_language=args.speech_cpp_language,
        speech_cpp_steps=args.speech_cpp_steps,
        speech_cpp_device=args.speech_cpp_device,
        speech_cpp_use_vulkan=not args.speech_cpp_no_vulkan,
        speech_cpp_backend_port=args.speech_cpp_backend_port,
        drama3_v2_model=args.drama3_v2_model,
        drama3_v2_default_voice=args.drama3_v2_default_voice,
        drama3_v2_prompt_wav=args.drama3_v2_prompt_wav,
        drama3_v2_prompt_text=args.drama3_v2_prompt_text,
        drama3_v2_voice_caption=args.drama3_v2_voice_caption,
        drama3_v2_style_caption=args.drama3_v2_style_caption,
        drama3_v2_temperature=args.drama3_v2_temperature,
        drama3_v2_top_p=args.drama3_v2_top_p,
        drama3_v2_top_k=args.drama3_v2_top_k,
        drama3_v2_max_seconds=args.drama3_v2_max_seconds,
        drama3_v2_backend_port=args.drama3_v2_backend_port,
        drama3_model=args.drama3_model,
        drama3_hf_revision=args.drama3_hf_revision,
        drama3_japanese_hf_revision=args.drama3_japanese_hf_revision,
        drama3_cuda_arch=args.drama3_cuda_arch,
        drama3_default_voice=args.drama3_default_voice,
        drama3_prompt_wav=args.drama3_prompt_wav,
        drama3_prompt_text=args.drama3_prompt_text,
        drama3_instructions=args.drama3_instructions,
        drama3_temperature=args.drama3_temperature,
        drama3_top_p=args.drama3_top_p,
        drama3_top_k=args.drama3_top_k,
        drama3_max_tokens=args.drama3_max_tokens,
        drama3_context_length=args.drama3_context_length,
        drama3_max_pause_frames=args.drama3_max_pause_frames,
        drama3_backend_port=args.drama3_backend_port,
        ace_music_version=args.ace_music_version,
        ace_music_precision=args.ace_music_precision,
        # The Colab form is single-line, so a typed \n stands for a line break.
        ace_music_lyrics=args.ace_music_lyrics.replace("\\n", "\n"),
        ace_music_duration=args.ace_music_duration,
        ace_music_max_duration=args.ace_music_max_duration,
        ace_music_abc=args.ace_music_abc,
        ace_music_backend_port=args.ace_music_backend_port,
        root_dir=Path(args.root_dir),
        repo_dir=REPO_DIR,
    )
    launch(settings)


if __name__ == "__main__":
    main()
