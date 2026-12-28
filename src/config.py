from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


KOKORO_VOICE_PRESETS = [
    "jf_alpha",
    "jf_gongitsune",
    "jm_kumo",
    "af_heart",
    "af_bella",
    "am_adam",
    "bf_emma",
    "bm_george",
    "zf_xiaobei",
]

KOKORO_ONNX_VOICE_PRESETS = [
    "af_heart",
    "af_bella",
    "am_adam",
    "am_michael",
    "bf_emma",
    "bm_george",
    "jf_alpha",
    "jf_gongitsune",
    "jm_kumo",
    "zf_xiaobei",
    "zm_yunjian",
    "ef_dora",
    "ff_siwis",
    "hf_alpha",
    "if_sara",
    "pf_dora",
]

NEUTTS_VOICE_PRESETS = ["dave", "jo", "greta", "juliette", "mateo"]

MELO_VOICE_PRESETS = [
    "JP",
    "EN-Default",
    "EN-US",
    "EN-BR",
    "EN_INDIA",
    "EN-AU",
    "ZH",
    "ES",
    "FR",
    "KR",
]


def default_repo_dir() -> Path:
    return Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    engine: str
    expose_public_url: bool = True
    dry_run: bool = False
    test_text: str = "こんにちは。これは OpenAI 互換 TTS の動作確認です。"
    test_speed: float = 1.0
    test_voice: str = ""
    openai_model_id: str = ""
    f5tts_model: str = "F5TTS_v1_Base"
    fish_speech_model: str = "fishaudio/s2-pro"
    f5tts_ckpt_file: str = ""
    f5tts_vocab_file: str = ""
    # V4.1 is the default. V4/V3/V2/V1 remain selectable.
    irodori_hf_checkpoint: str = "Aratako/Irodori-TTS-v4.1-Small"
    # V1を利用する場合: "facebook/dacvae-watermarked"
    irodori_codec_repo: str = "Aratako/Semantic-DACVAE-Japanese-32dim"
    irodori_model_precision: str = "fp32"
    irodori_codec_precision: str = "fp32"
    irodori_prompt_wav: str = ""
    irodori_default_voice: str = "default"
    # Official v4-Large. The default uses the recommended torchao INT8
    # weight-only checkpoint so it fits comfortably on a 24 GB Colab GPU.
    irodori_large_hf_checkpoint: str = (
        "Aratako/Irodori-TTS-v4-Large-Quantized/int8-weight-only"
    )
    irodori_large_codec_repo: str = "Aratako/Semantic-DACVAE-Japanese-32dim"
    irodori_large_model_precision: str = "bf16"
    irodori_large_codec_precision: str = "bf16"
    irodori_large_prompt_wav: str = ""
    irodori_large_default_voice: str = "default"
    irodori_large_default_instructions: str = ""
    # Official MeanFlow-distilled v4.1-Small. Upstream auto-selects its
    # recommended four-step sampler when num_steps is omitted.
    irodori_mf_hf_checkpoint: str = "Aratako/Irodori-TTS-v4.1-Small-MF"
    irodori_mf_codec_repo: str = "Aratako/Semantic-DACVAE-Japanese-32dim"
    irodori_mf_model_precision: str = "fp32"
    irodori_mf_codec_precision: str = "fp32"
    irodori_mf_prompt_wav: str = ""
    irodori_mf_default_voice: str = "default"
    # Official Irodori-TTS v5-Small (separate Voice / Style captions, tags).
    # Runs on the v5 upstream runtime pinned in src/installers/irodori_v5.py.
    irodori_v5_hf_checkpoint: str = "Aratako/Irodori-TTS-v5-Small"
    irodori_v5_codec_repo: str = "Aratako/Semantic-DACVAE-Japanese-32dim"
    irodori_v5_model_precision: str = "fp32"
    irodori_v5_codec_precision: str = "fp32"
    irodori_v5_num_steps: int = 40
    irodori_v5_prompt_wav: str = ""
    irodori_v5_default_voice: str = "default"
    # Voice caption for voice="default" (Voice Design); empty = unconstrained voice.
    irodori_v5_voice_caption: str = ""
    # Default Style caption, used when a request omits `instructions`.
    irodori_v5_default_instructions: str = ""
    # DeNA's PDD-distilled Irodori-TTS v5-Small (4 or 2 sampling steps), on the
    # upstream revision pinned in src/installers/irodori_v5_pdd.py.
    irodori_v5_pdd_hf_checkpoint: str = "dena-ai/Irodori-TTS-v5-Small-PDD-4step"
    irodori_v5_pdd_codec_repo: str = "Aratako/Semantic-DACVAE-Japanese-32dim"
    irodori_v5_pdd_model_precision: str = "fp32"
    irodori_v5_pdd_codec_precision: str = "fp32"
    # Distilled codec decoder: "none" (original), "w768-48k" or "w384-48k".
    irodori_v5_pdd_decoder: str = "none"
    irodori_v5_pdd_decoder_repo: str = "dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder"
    irodori_v5_pdd_prompt_wav: str = ""
    irodori_v5_pdd_default_voice: str = "default"
    irodori_v5_pdd_voice_caption: str = ""
    irodori_v5_pdd_default_instructions: str = ""
    # Third-party anime-style fine-tune of Irodori-TTS-v4.1-Small.
    irodori_anime_hf_checkpoint: str = "phasefield-audio/Irodori-TTS-v4.1-Anime"
    irodori_anime_codec_repo: str = "Aratako/Semantic-DACVAE-Japanese-32dim"
    irodori_anime_model_precision: str = "fp32"
    irodori_anime_codec_precision: str = "fp32"
    # Irodori-TTS-Lite: int4-quantized runtime that monkey-patches the upstream Irodori-TTS.
    # Default: voice-design int4 (no Duration Predictor; seconds derived from text).
    # Switch to "kizuna-intelligence/Irodori-TTS-500M-v3-int4" with checkpoint_file="model.safetensors"
    # to use the v3 int4 (with Duration Predictor).
    irodori_lite_hf_checkpoint: str = "kizuna-intelligence/Irodori-TTS-Lite-int4"
    irodori_lite_checkpoint_file: str = "dit_int4.safetensors"
    irodori_lite_codec_repo: str = "Aratako/Semantic-DACVAE-Japanese-32dim"
    irodori_lite_codec_int4: bool = False
    kokoro_default_voice: str = "jf_alpha"
    kokoro_default_lang_code: str = "j"
    kokoro_onnx_hf_model: str = "nvidia/kokoro-82M-onnx-opt"
    kokoro_onnx_default_voice: str = "jf_alpha"
    kokoro_onnx_default_lang_code: str = "j"
    kokoro_onnx_provider: str = "auto"
    kyutai_hf_repo: str = "kyutai/tts-1.6b-en_fr"
    kyutai_voice_repo: str = "kyutai/tts-voices"
    kyutai_voice: str = "expresso/ex03-ex01_happy_001_channel1_334s.wav"
    kyutai_prompt_wav: str = ""
    kyutai_default_voice: str = "default"
    pokka_variant: str = "pokka"
    pokka_language: str = "ja"
    pokka_default_voice: str = "default"
    pokka_prompt_wav: str = ""
    pocket_language: str = "english"
    pocket_default_speaker: str = "alba"
    pocket_prompt_wav: str = ""
    pocket_default_voice: str = "default"
    phonon_temperature: float = 0.3
    awa_tts_voice_model: str = "awa-voice-2kb"
    awa_tts_g2p_model: str = "5kb"
    chibi_tts_model: str = "simulacra-inc/chibi-tts"
    chibi_tts_default_voice: str = "default"
    tsubu_tts_pitch: float = 0.0
    kome_tts_default_voice: str = "mio"
    mame_tts_default_voice: str = "yamato"
    tiny_voca_default_voice: str = "F2"
    melo_language: str = "JP"
    melo_default_voice: str = "JP"
    style_bert_model_repo: str = "litagin/style_bert_vits2_jvnv"
    style_bert_model_subdir: str = "jvnv-F2-jp"
    style_bert_model_name: str = "jvnv-F2-jp"
    style_bert_speaker_id: int = 0
    style_bert_style: str = "Neutral"
    piper_voice: str = "en_US-lessac-medium"
    piper_speaker_id: int = -1
    piper_plus_model: str = "tsukuyomi"
    longtail_tts_seed: int = 42
    longtail_tts_max_new_tokens: int = 2048
    qwen3_hf_model: str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    qwen3_language: str = "Japanese"
    qwen3_default_speaker: str = "ono_anna"
    # Audio8 TTS Preview: compact multilingual DualAR TTS with optional
    # zero-shot cloning from one reference audio/transcript pair.
    audio8_hf_model: str = "Audio8/Audio8-TTS-Preview-0.6b"
    audio8_prompt_wav: str = ""
    audio8_prompt_text: str = ""
    audio8_default_voice: str = "default"
    audio8_device: str = "auto"
    audio8_dtype: str = "auto"
    audio8_max_new_tokens: int = 1024
    audio8_temperature: float = 0.8
    audio8_top_p: float = 0.95
    audio8_top_k: int = 50
    # Breeze TTS 2: bilingual TTS with text-directed Voice Design and
    # reference-audio Voice Clone / Voice Direction modes.
    breeze_tts2_hf_model: str = "BreezeBlue/Breeze-TTS-2"
    breeze_tts2_prompt_wav: str = ""
    breeze_tts2_prompt_text: str = ""
    breeze_tts2_default_voice: str = "default"
    breeze_tts2_default_instructions: str = ""
    breeze_tts2_seed: int = 42
    breeze_tts2_instruction_cfg_scale: float = 4.0
    breeze_tts2_backend_port: int = 5007
    # ZeroTTS: Vietnamese ONNX/CPU runtime with bundled speaker-latent presets.
    # The public package can load voice packs but cannot encode a new reference voice.
    zerotts_hf_model: str = "zeroweight-ai/ZeroTTS"
    zerotts_default_voice: str = "maichi"
    zerotts_cfg_scale: float = 1.0
    zerotts_audio_temperature: float = 0.8
    zerotts_audio_topk: int = 25
    zerotts_audio_topp: float = 0.95
    zerotts_audio_repetition_penalty: float = 1.2
    moss_tts_nano_hf_model: str = "OpenMOSS-Team/MOSS-TTS-Nano-100M"
    moss_tts_nano_mode: str = "continuation"
    moss_tts_v1_5_hf_model: str = "OpenMOSS-Team/MOSS-TTS-v1.5"
    moss_tts_v1_5_language: str = "Japanese"
    moss_tts_v1_5_prompt_wav: str = ""
    moss_tts_v1_5_default_voice: str = "default"
    moss_tts_v1_5_attn_impl: str = "sdpa"
    moss_tts_v1_5_max_new_tokens: int = 4096
    moss_local_v1_5_hf_model: str = "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"
    moss_local_v1_5_language: str = "Japanese"
    moss_local_v1_5_prompt_wav: str = ""
    moss_local_v1_5_default_voice: str = "default"
    moss_local_v1_5_attn_impl: str = "sdpa"
    moss_local_v1_5_max_new_tokens: int = 4096
    neutts_mini_language: str = "ja"
    neutts_mini_default_voice: str = "default"
    neutts_mini_prompt_wav: str = ""
    neutts_mini_prompt_text: str = ""
    neutts_backbone_repo: str = "neuphonic/neutts-air"
    neutts_codec_repo: str = "neuphonic/neucodec"
    neutts_default_voice: str = "jo"
    voxtream3_language: str = "ja"
    voxtream3_default_voice: str = "ja-female"
    voxtream3_prompt_wav: str = ""
    voxcpm_hf_model: str = "openbmb/VoxCPM2"
    voxcpm_cfg_value: float = 2.0
    voxcpm_inference_timesteps: int = 10
    voxtral_hf_model: str = "mistralai/Voxtral-4B-TTS-2603"
    voxtral_default_voice: str = "neutral_female"
    voxtral_backend_port: int = 5001
    sarashina_hf_model: str = "sbintuitions/sarashina2.2-tts"
    sarashina_use_vllm: bool = False
    sarashina_prompt_wav: str = ""
    sarashina_prompt_text: str = ""
    sarashina_default_voice: str = "default"
    chatterbox_language: str = "ja"
    chatterbox_t3_model: str = "v3"
    chatterbox_prompt_wav: str = ""
    chatterbox_default_voice: str = "default"
    zonos_hf_model: str = "Zyphra/Zonos-v0.1-transformer"
    zonos_language: str = "ja"
    zonos_prompt_wav: str = ""
    zonos_default_voice: str = "default"
    # ZONOS2 (Zyphra): MoE backbone + DAC tokens + ECAPA-TDNN embedding served
    # by the bundled Mini-SGLang server (GPU sm_80+ required: flashinfer /
    # sgl_kernel / cutlass kernels). Multilingual (tier-1: en/zh/ja). We launch
    # `uv run python -m zonos2` as a backend and proxy its /tts/generate
    # (44.1 kHz float32 PCM). default = a shipped reference voice; clone =
    # --zonos2-prompt-wav. Code MIT (pyproject), weights Apache-2.0 (HF card).
    zonos2_hf_model: str = "Zyphra/ZONOS2"
    zonos2_language: str = "ja"
    zonos2_prompt_wav: str = ""
    zonos2_default_voice: str = "default"
    # Bare filename → looked up inside the cloned repo's default_voices/.
    zonos2_default_ref: str = "AmericanFemale.mp3"
    zonos2_accurate_mode: bool = True
    # >= 0 forces a fixed seed for reproducible output; -1 leaves it random.
    zonos2_seed: int = -1
    zonos2_backend_port: int = 5003
    # ZONOS3-Mini uses the official Transformers checkpoint.
    zonos3_mini_language: str = "ja"
    zonos3_mini_prompt_wav: str = ""
    zonos3_mini_default_voice: str = "default"
    zonos3_mini_speaking_rate: float = 0.0  # 0 leaves the pace unconditioned
    zonos3_mini_speaker_cfg_scale: float = 1.0
    outetts_model_size: str = "0.6B"
    outetts_backend: str = "HF"
    outetts_default_speaker: str = "EN-FEMALE-1-NEUTRAL"
    outetts_prompt_wav: str = ""
    outetts_prompt_text: str = ""
    outetts_default_voice: str = "default"
    dia_hf_model: str = "nari-labs/Dia-1.6B-0626"
    dia_compute_dtype: str = "float16"
    dia_prompt_wav: str = ""
    dia_prompt_text: str = ""
    dia_default_voice: str = "default"
    openvoice_language: str = "JP"
    openvoice_prompt_wav: str = ""
    openvoice_default_voice: str = "default"
    orpheus_hf_model: str = "canopylabs/orpheus-tts-0.1-finetune-prod"
    orpheus_default_voice: str = "tara"
    orpheus_max_model_len: int = 2048
    cosyvoice_hf_model: str = "FunAudioLLM/CosyVoice2-0.5B"
    cosyvoice_prompt_wav: str = ""
    cosyvoice_prompt_text: str = ""
    cosyvoice_default_voice: str = "default"
    cosyvoice3_hf_model: str = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"
    cosyvoice3_prompt_wav: str = ""
    cosyvoice3_prompt_text: str = ""
    cosyvoice3_instruct: str = ""
    cosyvoice3_default_voice: str = "default"
    spark_hf_model: str = "SparkAudio/Spark-TTS-0.5B"
    spark_default_voice: str = "default"
    spark_default_gender: str = "female"
    spark_default_pitch: str = "moderate"
    spark_default_speed: str = "moderate"
    spark_prompt_wav: str = ""
    spark_prompt_text: str = ""
    vibevoice_hf_model: str = "microsoft/VibeVoice-Realtime-0.5B"
    vibevoice_default_speaker: str = "jp-Spk1_woman"
    vibevoice_ddpm_steps: int = 5
    vibevoice_cfg_scale: float = 1.5
    # OmniVoice: 0.6B massively multilingual diffusion TTS. `auto` needs no
    # reference; `design` needs instruct; `clone` needs prompt wav + transcript.
    # Code Apache-2.0. Main weights CC-BY-NC; bundled Higgs Audio 2 tokenizer
    # carries the Boson community license (extra license above 100k annual users).
    omnivoice_hf_model: str = "k2-fsa/OmniVoice"
    omnivoice_language: str = "ja"
    omnivoice_default_voice: str = "auto"
    omnivoice_prompt_wav: str = ""
    omnivoice_prompt_text: str = ""
    omnivoice_instruct: str = ""
    omnivoice_num_steps: int = 32
    omnivoice_guidance_scale: float = 2.0
    # FireRedTTS2: 1.5B long-form multilingual TTS. Monologue loads the
    # pretrain checkpoint; dialogue loads the posttrain checkpoint and accepts
    # [S1]...[S4]. Code/weights Apache-2.0; cloning is academic-use-only upstream.
    fireredtts2_hf_model: str = "FireRedTeam/FireRedTTS2"
    fireredtts2_generation_mode: str = "monologue"
    fireredtts2_default_voice: str = "random"
    fireredtts2_prompt_wav: str = ""
    fireredtts2_prompt_text: str = ""
    fireredtts2_temperature: float = 0.75
    fireredtts2_topk: int = 20
    fireredtts2_use_bf16: bool = True
    # IndexTTS2: EN/ZH zero-shot cloning with speaker/emotion disentanglement.
    # The advertised duration-control path is not enabled in the public release.
    # The effective stack is non-commercial because its required MaskGCT
    # semantic codec weights are CC-BY-NC-4.0.
    indextts2_hf_model: str = "IndexTeam/IndexTTS-2"
    indextts2_default_voice: str = "default"
    indextts2_prompt_wav: str = ""
    indextts2_emotion_wav: str = ""
    indextts2_emotion_text: str = ""
    indextts2_emotion_vector: str = ""
    indextts2_emotion_alpha: float = 0.6
    indextts2_use_random: bool = False
    indextts2_use_fp16: bool = True
    # IndexTTS-2.5 has its own multilingual inference API and checkpoint.
    indextts25_language: str = "ja"
    indextts25_default_voice: str = "default"
    indextts25_prompt_wav: str = ""
    bark_default_voice: str = "v2/en_speaker_6"
    bark_use_small_models: bool = False
    chattts_default_voice: str = "default"
    chattts_seed: int = 2
    chattts_temperature: float = 0.3
    csm_hf_model: str = "sesame/csm-1b"
    csm_llama_model: str = "meta-llama/Llama-3.2-1B"
    csm_default_voice: str = "default"
    csm_default_speaker: int = 0
    csm_max_audio_length_ms: int = 10000
    csm_temperature: float = 0.9
    misotts_hf_model: str = "MisoLabs/MisoTTS"
    misotts_default_voice: str = "default"
    misotts_default_speaker: int = 0
    misotts_prompt_wav: str = ""
    misotts_prompt_text: str = ""
    misotts_max_audio_length_ms: int = 30000
    misotts_temperature: float = 0.9
    misotts_topk: int = 50
    # Ungated mirror of the Llama 3.2 tokenizer (byte-identical to the gated
    # meta-llama/Llama-3.2-1B). Set to "meta-llama/Llama-3.2-1B" (+ HF_TOKEN) for the official source.
    misotts_tokenizer_repo: str = "unsloth/Llama-3.2-1B"
    # MioTTS (Aratako): LLM-based TTS. A Qwen3-1.7B-Base backbone autoregressively
    # generates MioCodec tokens (25 Hz) that decode to 44.1 kHz audio. Triple
    # process: a llama-cpp-python OpenAI server (prebuilt CUDA wheel) hosts the
    # GGUF, run_server.py is the synthesis backend, and our app.py proxies
    # /v1/audio/speech -> /v1/tts. default = a shipped preset; one of the preset
    # names selects it directly; clone = --miotts-prompt-wav reference audio.
    # Code MIT, MioTTS-1.7B weights Apache-2.0, MioCodec Apache-2.0. NOTE: the
    # bundled default presets are derived from T5Gemma-TTS / Gemini 2.5 Pro TTS
    # and CANNOT be used commercially — clone your own voice for commercial use.
    miotts_gguf_repo: str = "Aratako/MioTTS-GGUF"
    miotts_gguf_file: str = "MioTTS-1.7B-Q8_0.gguf"
    miotts_codec_model: str = "Aratako/MioCodec-25Hz-44.1kHz-v2"
    # llama-cpp-python CUDA wheel index tag (cu121..cu125). Match Colab's CUDA.
    miotts_llama_cuda: str = "cu124"
    miotts_n_ctx: int = 8192
    miotts_default_preset: str = "jp_female"
    miotts_prompt_wav: str = ""
    miotts_default_voice: str = "default"
    # Upstream DefaultLLMParams (miotts_server/config.py).
    miotts_temperature: float = 0.8
    miotts_top_p: float = 1.0
    miotts_repetition_penalty: float = 1.0
    miotts_max_tokens: int = 700
    miotts_llm_port: int = 5004
    miotts_backend_port: int = 5005
    styletts2_default_voice: str = "default"
    styletts2_prompt_wav: str = ""
    styletts2_alpha: float = 0.3
    styletts2_beta: float = 0.7
    styletts2_diffusion_steps: int = 5
    styletts2_embedding_scale: float = 1.0
    maskgct_default_voice: str = "default"
    maskgct_prompt_wav: str = ""
    maskgct_prompt_text: str = ""
    maskgct_prompt_lang: str = "en"
    maskgct_target_lang: str = "en"
    gpt_sovits_version: str = "v2"
    gpt_sovits_default_voice: str = "default"
    gpt_sovits_prompt_wav: str = ""
    gpt_sovits_prompt_text: str = ""
    gpt_sovits_prompt_lang: str = "en"
    gpt_sovits_target_lang: str = "en"
    higgs_hf_model: str = "bosonai/higgs-audio-v2-generation-3B-base"
    higgs_hf_tokenizer: str = "bosonai/higgs-audio-v2-tokenizer"
    higgs_default_voice: str = "default"
    higgs_default_ref_voice: str = "belinda"
    higgs_prompt_wav: str = ""
    higgs_prompt_text: str = ""
    higgs_max_new_tokens: int = 1024
    higgs_temperature: float = 0.7
    # Higgs Audio v3: a separate 4B chat-native TTS served by SGLang-Omni
    # (Qwen3-4B backbone). Weights are ungated (no HF_TOKEN). Research /
    # non-commercial license only — see the README license table.
    higgs_v3_hf_model: str = "bosonai/higgs-audio-v3-tts-4b"
    higgs_v3_default_voice: str = "default"
    higgs_v3_prompt_wav: str = ""
    higgs_v3_prompt_text: str = ""
    higgs_v3_temperature: float = 0.7
    higgs_v3_top_k: int = 50
    higgs_v3_max_new_tokens: int = 2048
    higgs_v3_backend_port: int = 5002
    # KittenTTS v0.8: English-only CPU ONNX TTS with 8 preset voices.
    # Code and all selectable official weights are Apache-2.0.
    kitten_tts_hf_model: str = "KittenML/kitten-tts-mini-0.8"
    kitten_tts_default_voice: str = "Jasper"
    kitten_tts2_mini_weights: str = "int8"
    kitten_tts2_mini_default_voice: str = "Yuki"
    # KittenTTS 2: 1.7B speech LM (S3 codec + Chatterbox-Turbo s3gen decoder)
    # with 115 built-in voices in 16 languages and in-context voice cloning.
    # Code Apache-2.0; weights Stellon Labs Community License.
    kitten_tts2_hf_model: str = "KittenML/kitten-tts-2"
    kitten_tts2_weights: str = "packed"
    kitten_tts2_decoder: str = "default"
    kitten_tts2_default_voice: str = "JapaneseAnimeHeroine"
    kitten_tts2_prompt_wav: str = ""
    kitten_tts2_prompt_text: str = ""
    kitten_tts2_preset: str = "stable"
    kitten_tts2_seed: int = -1
    serifu_tts_default_voice: str = "Shiori"
    serifu_tts_seed: int = 0
    supertonic_model: str = "supertonic-3"
    supertonic_default_voice: str = "M1"
    supertonic_default_lang: str = "en"
    supertonic_total_steps: int = 5
    # Sine-Wave-TTS: deterministic Japanese text vocalization rendered as
    # electronic sine-wave tones (not intelligible human speech). The upstream
    # v0.1.0 Node server already provides /v1/audio/speech; our thin wrapper
    # adds the root and /v1/voices endpoints used by the shared launcher.
    sine_wave_tts_ref: str = "v0.1.0"
    sine_wave_tts_default_speaker: str = "default"
    sine_wave_tts_default_emotion: str = "neutral"
    sine_wave_tts_backend_port: int = 5006
    dramabox_hf_model: str = "ResembleAI/Dramabox"
    dramabox_gemma_repo: str = "unsloth/gemma-3-12b-it-bnb-4bit"
    dramabox_default_voice: str = "default"
    dramabox_default_ref_voice: str = "female_american"
    dramabox_prompt_wav: str = ""
    dramabox_dtype: str = "bf16"
    dramabox_cfg_scale: float = 2.5
    dramabox_stg_scale: float = 1.5
    dramabox_duration_multiplier: float = 1.1
    dramabox_seed: int = 42
    dramabox_compile: bool = False
    dramabox_bnb_4bit: bool = True
    scenema_default_voice: str = "default"
    scenema_default_gender: str = "male"
    scenema_prompt_wav: str = ""
    scenema_gemma_quantize: str = "nf4"
    scenema_seed: int = -1
    scenema_pace: float = 1.5
    scenema_validate: bool = True
    scenema_min_match_ratio: float = 0.90
    scenema_skip_vc: bool = False
    scenema_vc_steps: int = 25
    scenema_vc_cfg_rate: float = 0.5
    scenema_background_sfx: bool = False
    # dots.tts (rednote-hilab): 2B fully continuous AR TTS, 24 languages incl.
    # Japanese, Apache-2.0 for both code and weights. Fundamentally a zero-shot
    # cloning model: `default` = no reference (random-voice sampling), `clone` =
    # reference audio (+ optional transcript for continuation cloning).
    dots_tts_hf_model: str = "rednote-hilab/dots.tts-base"
    dots_tts_default_voice: str = "default"
    dots_tts_prompt_wav: str = ""
    dots_tts_prompt_text: str = ""
    dots_tts_language: str = "auto_detect"
    dots_tts_precision: str = "bfloat16"
    dots_tts_num_steps: int = 10
    dots_tts_guidance_scale: float = 1.2
    dots_tts_speaker_scale: float = 1.5
    dots_tts_max_generate_length: int = 500
    # LFM2.5-Audio-JP (LiquidAI): 1.5B end-to-end speech-text LM (speech-to-speech
    # / ASR / TTS), Japanese-only. Single built-in Japanese voice via system
    # prompt, no reference/cloning. Weights ungated (no HF_TOKEN). LFM Open
    # License v1.0 (commercial OK under $10M annual revenue).
    lfm2_audio_jp_hf_model: str = "LiquidAI/LFM2.5-Audio-1.5B-JP"
    lfm2_audio_jp_system_prompt: str = "Perform TTS in japanese."
    lfm2_audio_jp_max_new_tokens: int = 1024
    lfm2_audio_jp_audio_temperature: float = 0.8
    lfm2_audio_jp_audio_top_k: int = 64
    # Magpie-TTS v2607 supports twelve languages with five built-in voices.
    magpie_tts_language: str = "ja"
    magpie_tts_default_voice: str = "sofia"
    magpie_tts_text_normalization: bool = True
    # Ming-3.0-TTS (0.5B dense checkpoint)
    ming3_tts_language_id: str = "ja"
    ming3_tts_default_voice: str = "default"
    ming3_tts_prompt_wav: str = ""
    ming3_tts_prompt_text: str = ""

    # Ming-omni-TTS (inclusionAI): 16.8B-A3B MoE audio LM (~3B active) with a
    # 12.5 Hz continuous tokenizer + DiT head. Runs in-process. `default` = the
    # built-in voice (zero speaker-embedding, no reference); `clone` = zero-shot
    # cloning from a reference wav (+ optional transcript). Code MIT (GitHub),
    # weights Apache-2.0 (HF card). ~34GB of weights → A100 40GB required.
    ming_omni_tts_hf_model: str = "inclusionAI/Ming-omni-tts-16.8B-A3B"
    ming_omni_tts_default_voice: str = "default"
    ming_omni_tts_prompt_wav: str = ""
    ming_omni_tts_prompt_text: str = ""
    ming_omni_tts_gen_prompt: str = "Please generate speech based on the following description.\n"
    ming_omni_tts_max_decode_steps: int = 200
    ming_omni_tts_cfg: float = 2.0
    ming_omni_tts_sigma: float = 0.25
    ming_omni_tts_temperature: float = 0.0
    # Prompt-driven control (all optional; empty = current behavior). task picks
    # what to generate (speech / music / tta); style/emotion/dialect are
    # natural-language voice design mapped to the instruction keys 风格/情感/方言.
    ming_omni_tts_task: str = "speech"
    ming_omni_tts_style: str = ""
    ming_omni_tts_emotion: str = ""
    ming_omni_tts_dialect: str = ""
    # Vyvo-Multilingual (Vyvo): a 0.9B Qwen3-0.6B-backbone LLM-TTS that
    # autoregressively emits kyutai/mimi audio tokens (32 codebooks, 24 kHz).
    # English + Japanese. It is fundamentally a zero-shot voice-cloning model
    # with no built-in default speaker, so every request needs a reference
    # audio + its transcript: `clone` (== `default`) requires --vyvo-prompt-wav
    # and --vyvo-prompt-text, otherwise the app returns 4xx (same contract as
    # GPT-SoVITS). Runs in-process via plain transformers (no upstream repo).
    # Code + Vyvo weights are Apache-2.0; the kyutai/mimi codec is CC-BY-4.0
    # (attribution required) — see the README license table.
    vyvo_hf_model: str = "Vyvo/Vyvo-Multilingual-v0.1"
    vyvo_mimi_repo: str = "kyutai/mimi"
    vyvo_prompt_wav: str = ""
    vyvo_prompt_text: str = ""
    vyvo_default_voice: str = "clone"
    # Generation params (Vyvo model card defaults).
    vyvo_temperature: float = 0.7
    vyvo_top_p: float = 0.9
    vyvo_repetition_penalty: float = 1.1
    vyvo_max_new_tokens: int = 9600
    vyvo_min_new_tokens: int = 960
    # speech.cpp (nyosegawa): a single C++/ggml executable that serves
    # Qwen3-TTS and Irodori-TTS v4.1 GGUF models over OpenAI's
    # /v1/audio/speech, on Vulkan or the CPU — no Python, PyTorch or CUDA.
    # Code MIT; Qwen3-TTS weights Apache-2.0; Irodori-TTS v4.1 weights MIT with
    # ethical restrictions. Its Irodori port does not apply the SilentCipher
    # watermark (the upstream runtime treats it as optional).
    speech_cpp_version: str = "0.8.6"
    speech_cpp_model: str = "qwen3-tts-0.6b"
    speech_cpp_default_voice: str = "default"
    speech_cpp_qwen3_speaker: str = "ono_anna"
    speech_cpp_prompt_wav: str = ""
    speech_cpp_instructions: str = ""
    speech_cpp_language: str = "ja"
    speech_cpp_steps: int = 0
    speech_cpp_device: str = "auto"
    speech_cpp_use_vulkan: bool = True
    speech_cpp_backend_port: int = 5007
    # Drama-3-Japanese-v2 on patched speech.cpp (independent of drama3-small).
    drama3_v2_model: str = "PRQ2_G16"
    drama3_v2_default_voice: str = "default"
    drama3_v2_prompt_wav: str = ""
    drama3_v2_prompt_text: str = ""
    drama3_v2_voice_caption: str = ""
    drama3_v2_style_caption: str = ""
    drama3_v2_temperature: float = 0.7
    drama3_v2_top_p: float = 0.7
    drama3_v2_top_k: int = 30
    drama3_v2_max_seconds: int = 30
    drama3_v2_backend_port: int = 5011

    # drama3-small (pentacoxian-dev): a pruned + IQ3_XXS GGUF derivative of
    # Fish Audio Drama 3, served by audio.cpp (JarodMica) at a pinned commit plus
    # the patch shipped in the model repo, built with CUDA on first launch.
    # audio.cpp code Apache-2.0; weights Fish Audio Community License v1.0
    # (non-commercial / under-USD-500k commercial; Hosted Services need a
    # separate license; "Built with Fish Audio" attribution).
    # drama3_model "japanese" swaps in StudioYebisu-ship-it's audio.cpp-layout IQ3_XXS
    # GGUF of Aratako/Drama-3-Japanese (same Fish Audio Community License v1.0).
    drama3_model: str = "small"
    drama3_hf_repo: str = "pentacoxian-dev/drama3-small-GGUF"
    drama3_hf_revision: str = "4a3078e885344bb9b24d511cec389d2726854d15"
    drama3_japanese_hf_repo: str = "StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf"
    drama3_japanese_hf_revision: str = "cca4c0d8cfab67a2bccbb634d52e544199ac5108"
    drama3_audiocpp_commit: str = "9277495adfdc9b41004bd91db7b7a4e5d456c8df"
    drama3_cuda_arch: str = ""
    drama3_default_voice: str = "default"
    drama3_prompt_wav: str = ""
    drama3_prompt_text: str = ""
    drama3_instructions: str = ""
    drama3_temperature: float = 0.7
    drama3_top_p: float = 0.7
    drama3_top_k: int = 30
    drama3_max_tokens: int = 1024
    drama3_context_length: int = 4096
    drama3_max_pause_frames: int = 10
    drama3_backend_port: int = 5010
    # ACE Music v1 Flash (ACE-Music): text-to-music, not TTS. The pinned upstream
    # `acemusic` release prepares its own environment and serves the models on loopback.
    # Code Apache-2.0; weights ACE Music v1 Flash Community License (free below USD 500k
    # annual revenue; offering a music generation service to others needs a separate
    # license; "ACE Music" attribution linked to https://acemusic.ai).
    # ace_music_max_duration keeps a synchronous request inside Cloudflare's ~100 s
    # limit: a 120 s song took 119 s on a Colab L4.
    ace_music_version: str = "0.1.1"
    ace_music_precision: str = "auto"
    ace_music_lyrics: str = ""
    ace_music_duration: float = 30.0
    ace_music_max_duration: float = 60.0
    ace_music_abc: bool = True
    ace_music_backend_port: int = 23765
    root_dir: Path = Path("/content/openai-compatible-local-tts")
    repo_dir: Path = field(default_factory=default_repo_dir)
    app_port: int = 8000
    piper_backend_port: int = 5000

    @property
    def engines_dir(self) -> Path:
        return self.root_dir / "engines"

    @property
    def log_dir(self) -> Path:
        return self.root_dir / "logs"

    @property
    def output_dir(self) -> Path:
        return self.root_dir / "outputs"

    @property
    def cloudflared_path(self) -> Path:
        return self.root_dir / "cloudflared"

    def ensure_directories(self) -> None:
        for path in (self.root_dir, self.engines_dir, self.log_dir, self.output_dir):
            path.mkdir(parents=True, exist_ok=True)

    def read_repo_text(self, relative_path: str) -> str:
        source_path = self.repo_dir / relative_path
        if not source_path.exists():
            raise FileNotFoundError(
                f"Required source file not found: {source_path}. "
                "Run this script from a cloned local-tts-on-google-colab repository."
            )
        return source_path.read_text(encoding="utf-8")
