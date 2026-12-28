"""
Google Colab 向けの最小 bootstrap セル。

このコードを Colab の 1 セルに貼り付けて実行すると、
指定した ref のリポジトリを clone / checkout し、
`colab/bootstrap.py` を呼び出して対象エンジンを起動する。
"""

#@title Local TTS on Google Colab -> OpenAI Compatible `/v1/audio/speech`
REPO_URL = "https://github.com/shinshin86/local-tts-on-google-colab.git"  #@param {type:"string"}
REPO_REF = "main"  #@param {type:"string"}
WORKDIR = "/content/local-tts-on-google-colab"  #@param {type:"string"}

ENGINE = "Kokoro"  #@param ["ACE-Music-V1-Flash", "Audio8-TTS", "awa-tts", "Bark", "Breeze-TTS-2", "ChatTTS", "Chatterbox", "chibi-tts", "CosyVoice2", "CosyVoice3", "CSM-1B", "Dia", "dots.tts", "Drama-3-Japanese-v2", "drama3-small", "DramaBox", "F5-TTS", "FireRedTTS2", "Fish-Speech", "GPT-SoVITS", "Higgs-Audio-v2", "Higgs-Audio-v3", "IndexTTS2", "IndexTTS-2.5", "Irodori-TTS", "Irodori-TTS-Anime", "Irodori-TTS-Large", "Irodori-TTS-Lite", "Irodori-TTS-MF", "Irodori-TTS-v5", "Irodori-TTS-v5-PDD", "KittenTTS", "KittenTTS-2", "KittenTTS-2-Mini", "Kokoro", "Kokoro-ONNX", "kome-tts", "Kyutai-TTS", "LFM2.5-Audio-JP", "LongTail-TTS", "Magpie-TTS", "mame-tts", "MaskGCT", "MeloTTS", "Ming-3.0-TTS", "Ming-omni-TTS", "MioTTS", "MisoTTS", "MOSS-TTS-Nano", "MOSS-TTS-v1.5", "MOSS-TTS-Local-v1.5", "NeuTTS-Mini-1", "NeuTTS", "OmniVoice", "OpenVoice-V2", "Orpheus-TTS", "OuteTTS", "Phonon", "Piper", "Piper-Plus", "Pocket-TTS", "Pokka", "Qwen3-TTS", "Sarashina-TTS", "Scenema", "Serifu-TTS", "Sine-Wave-TTS", "Spark-TTS", "speech.cpp", "Style-Bert-VITS2", "StyleTTS2", "Supertonic", "TinyTTS", "tiny-voca", "tsubu-tts", "VibeVoice-Realtime", "VoxCPM2", "Voxtral-TTS", "VoXtream3", "Vyvo-Multilingual", "ZeroTTS", "Zonos", "ZONOS2", "ZONOS3-Mini"]
EXPOSE_PUBLIC_URL = True  #@param {type:"boolean"}
TEST_TEXT = "こんにちは。これは OpenAI 互換 TTS の動作確認です。"  #@param {type:"string"}
TEST_SPEED = 1.0  #@param {type:"number"}
TEST_VOICE = ""  #@param {type:"string"}
OPENAI_MODEL_ID = ""  #@param {type:"string"}

#@markdown ---
#@markdown Audio8-TTS (0.6B multilingual TTS, GPU recommended)
#@markdown - Preview (default) supports 11 languages. For 23 languages, set `AUDIO8_HF_MODEL` to `Edge0/Audio8-TTS-Realistic-Air`. Both support Japanese.
#@markdown - `default` needs no reference. `clone` requires both a reference WAV and its exact transcript.
#@markdown - For Preview, upstream recommends up to 150 characters per input. Only clone voices with consent and disclose synthetic audio where appropriate.
#@markdown - License: Apache-2.0 for both code and weights. See the upstream NOTICE for attribution details.
AUDIO8_HF_MODEL = "Audio8/Audio8-TTS-Preview-0.6b"  #@param {type:"string"}
AUDIO8_PROMPT_WAV = ""  #@param {type:"string"}
AUDIO8_PROMPT_TEXT = ""  #@param {type:"string"}
AUDIO8_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
AUDIO8_DEVICE = "auto"  #@param ["auto", "cuda", "cpu"]
AUDIO8_DTYPE = "auto"  #@param ["auto", "bfloat16", "float16", "float32"]
AUDIO8_MAX_NEW_TOKENS = 1024  #@param {type:"integer"}
AUDIO8_TEMPERATURE = 0.8  #@param {type:"number"}
AUDIO8_TOP_P = 0.95  #@param {type:"number"}
AUDIO8_TOP_K = 50  #@param {type:"integer"}

#@markdown ---
#@markdown Breeze-TTS-2 (English/Chinese, NVIDIA GPU required)
#@markdown - `voice="default"`: plain TTS without `instructions`, Voice Design with `instructions`.
#@markdown - `voice="clone"`: Voice Clone without `instructions`, Voice Direction with `instructions`; requires both a reference WAV and its exact transcript.
#@markdown - Uses the upstream eager path (~7.7GB VRAM; 12GB+ recommended). This wrapper currently returns WAV and accepts `speed=1.0` only; describe pace in `instructions`.
#@markdown - Code: Apache-2.0. Weights, derivatives, and self-hosted outputs: BreezeBlue Research and Non-Commercial License v1.1. No commercial use; use reference voices only with consent.
BREEZE_TTS2_HF_MODEL = "BreezeBlue/Breeze-TTS-2"  #@param {type:"string"}
BREEZE_TTS2_PROMPT_WAV = ""  #@param {type:"string"}
BREEZE_TTS2_PROMPT_TEXT = ""  #@param {type:"string"}
BREEZE_TTS2_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
BREEZE_TTS2_DEFAULT_INSTRUCTIONS = ""  #@param {type:"string"}
BREEZE_TTS2_SEED = 42  #@param {type:"integer"}
BREEZE_TTS2_INSTRUCTION_CFG_SCALE = 4.0  #@param {type:"number"}
BREEZE_TTS2_BACKEND_PORT = 5007  #@param {type:"integer"}

#@markdown ---
#@markdown ZeroTTS (Vietnamese, CPU/ONNX, MIT)
#@markdown - Uses bundled speaker-latent presets. The public package cannot create a new voice from reference audio because the voice encoder is not released.
#@markdown - Built for Vietnamese; English words inside Vietnamese text are supported, but it is not evaluated as an English TTS system.
#@markdown - License: MIT for code and weights; the bundled MOSS codec decoder is Apache-2.0. Do not use for impersonation or deception.
ZEROTTS_HF_MODEL = "zeroweight-ai/ZeroTTS"  #@param {type:"string"}
ZEROTTS_DEFAULT_VOICE = "maichi"  #@param ["maichi", "baotrang", "kimoanh", "hamy", "giahuy", "huuduc", "quangminh", "tiendat"]
ZEROTTS_CFG_SCALE = 1.0  #@param {type:"number"}
ZEROTTS_AUDIO_TEMPERATURE = 0.8  #@param {type:"number"}
ZEROTTS_AUDIO_TOPK = 25  #@param {type:"integer"}
ZEROTTS_AUDIO_TOPP = 0.95  #@param {type:"number"}
ZEROTTS_AUDIO_REPETITION_PENALTY = 1.2  #@param {type:"number"}

#@markdown ---
#@markdown F5-TTS (GPU required)
F5TTS_MODEL = "F5TTS_v1_Base"  #@param {type:"string"}
F5TTS_CKPT_FILE = ""  #@param {type:"string"}
F5TTS_VOCAB_FILE = ""  #@param {type:"string"}

#@markdown ---
#@markdown Fish-Speech (A100/L4 GPU required, VRAM 24GB+)
FISH_SPEECH_MODEL = "fishaudio/s2-pro"  #@param {type:"string"}

#@markdown ---
#@markdown Irodori-TTS
#@markdown - Default: v4.1-Small (v4-Small with an improved Duration Predictor; unified text / reference / caption model + always-on SilentCipher watermark). Set a reference WAV and select `clone` to copy its speaker characteristics; no transcript is required.
#@markdown - Previous variants: v4-Small, v3, v2, or v1 (v1 also needs codec_repo="facebook/dacvae-watermarked").
#@markdown - License: MIT for code ([Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)), all weight variants (v1/v2/v3/v4/v4.1), and the Aratako/Semantic-DACVAE-Japanese-32dim codec. Commercial use OK. The author requests ethical use (no impersonation/deepfake).
IRODORI_HF_CHECKPOINT = "Aratako/Irodori-TTS-v4.1-Small"  #@param ["Aratako/Irodori-TTS-v4.1-Small", "Aratako/Irodori-TTS-v4-Small", "Aratako/Irodori-TTS-500M-v3", "Aratako/Irodori-TTS-500M-v2", "Aratako/Irodori-TTS-500M"]
IRODORI_CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"  #@param {type:"string"}
IRODORI_MODEL_PRECISION = "fp32"  #@param ["fp32", "bf16", "fp16"]
IRODORI_CODEC_PRECISION = "fp32"  #@param ["fp32", "bf16", "fp16"]
IRODORI_PROMPT_WAV = ""  #@param {type:"string"}
IRODORI_DEFAULT_VOICE = "default"  #@param ["default", "clone"]

#@markdown ---
#@markdown Irodori-TTS-Large (3.29B Japanese TTS, L4 GPU recommended)
#@markdown - `voice="default"`: plain TTS without `instructions`, text-based Voice Design with `instructions`.
#@markdown - `voice="clone"`: Voice Clone without `instructions`, style-controlled cloning with `instructions`; requires a reference WAV but no transcript.
#@markdown - The default is the official INT8 weight-only variant (~3.66 GiB) with BF16 computation. The full FP32 checkpoint is ~12.25 GiB.
#@markdown - Code and codec: MIT. Weights: Gemma Terms of Use because the text/caption encoder derives from T5Gemma 2. Commercial use is not prohibited, but redistribution and hosted-service use must comply with the Gemma terms. The model card also prohibits unauthorized impersonation and misleading synthetic speech.
IRODORI_LARGE_HF_CHECKPOINT = "Aratako/Irodori-TTS-v4-Large-Quantized/int8-weight-only"  #@param ["Aratako/Irodori-TTS-v4-Large-Quantized/int8-weight-only", "Aratako/Irodori-TTS-v4-Large-Quantized/int4-weight-only", "Aratako/Irodori-TTS-v4-Large-Quantized/float8-weight-only", "Aratako/Irodori-TTS-v4-Large"]
IRODORI_LARGE_CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"  #@param {type:"string"}
IRODORI_LARGE_MODEL_PRECISION = "bf16"  #@param ["bf16"]
IRODORI_LARGE_CODEC_PRECISION = "bf16"  #@param ["bf16", "fp32"]
IRODORI_LARGE_PROMPT_WAV = ""  #@param {type:"string"}
IRODORI_LARGE_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
IRODORI_LARGE_DEFAULT_INSTRUCTIONS = ""  #@param {type:"string"}

#@markdown ---
#@markdown Irodori-TTS-MF (official faster v4.1-Small, GPU required)
#@markdown - Normally generates speech in four processing steps. Set a reference WAV and select `clone` to copy its speaker characteristics; no transcript is required.
#@markdown - License: MIT for code, model weights, and codec. SilentCipher watermarking and the upstream ethical-use restrictions remain in effect.
IRODORI_MF_HF_CHECKPOINT = "Aratako/Irodori-TTS-v4.1-Small-MF"  #@param {type:"string"}
IRODORI_MF_CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"  #@param {type:"string"}
IRODORI_MF_MODEL_PRECISION = "fp32"  #@param ["fp32", "bf16"]
IRODORI_MF_CODEC_PRECISION = "fp32"  #@param ["fp32", "bf16"]
IRODORI_MF_PROMPT_WAV = ""  #@param {type:"string"}
IRODORI_MF_DEFAULT_VOICE = "default"  #@param ["default", "clone"]

#@markdown ---
#@markdown Irodori-TTS-v5 (official v5-Small, 1.19B Japanese TTS, GPU required)
#@markdown - `voice="default"`: no reference. Set `IRODORI_V5_VOICE_CAPTION` (or send `voice_caption` per request) to design the voice from a description; leave it empty for an unconstrained voice.
#@markdown - `voice="clone"`: clones `IRODORI_V5_PROMPT_WAV` (no transcript needed; ~30 s of clean speech recommended). Cannot be combined with a Voice caption.
#@markdown - `instructions` is the Style caption (how the utterance is delivered). Tags inside `input` steer delivery: `[calm, measured narration]`, `[soft sigh]`, `<whisper>...</whisper>`. Emoji controls from v4.1 are gone.
#@markdown - License: MIT for code, v5 weights, and codec. SilentCipher watermarking and the model card's ethical-use restrictions remain in effect.
IRODORI_V5_HF_CHECKPOINT = "Aratako/Irodori-TTS-v5-Small"  #@param {type:"string"}
IRODORI_V5_CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"  #@param {type:"string"}
IRODORI_V5_MODEL_PRECISION = "fp32"  #@param ["fp32", "bf16"]
IRODORI_V5_CODEC_PRECISION = "fp32"  #@param ["fp32", "bf16"]
IRODORI_V5_NUM_STEPS = 40  #@param {type:"integer"}
IRODORI_V5_PROMPT_WAV = ""  #@param {type:"string"}
IRODORI_V5_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
IRODORI_V5_VOICE_CAPTION = ""  #@param {type:"string"}
IRODORI_V5_DEFAULT_INSTRUCTIONS = ""  #@param {type:"string"}

#@markdown ---
#@markdown Irodori-TTS-v5-PDD (DeNA's few-step distillation of v5-Small, GPU required)
#@markdown - `dena-ai/Irodori-TTS-v5-Small-PDD-4step` (default) or `dena-ai/Irodori-TTS-v5-Small-PDD-2step` (faster, slightly lower quality). The step count is read from the checkpoint.
#@markdown - Same inputs as Irodori-TTS-v5: `voice="default"` + Voice caption, `voice="clone"` with `IRODORI_V5_PDD_PROMPT_WAV`, `instructions` as the Style caption, tags in `input`.
#@markdown - `IRODORI_V5_PDD_DECODER`: `none` keeps the original codec decoder; `w768-48k` / `w384-48k` use DeNA's distilled decoders (faster decode; trained on v4.1 output, not evaluated with v5 by the publisher).
#@markdown - License: MIT for code, PDD weights, codec and distilled decoders. SilentCipher watermarking and the model card's ethical-use restrictions remain in effect.
IRODORI_V5_PDD_HF_CHECKPOINT = "dena-ai/Irodori-TTS-v5-Small-PDD-4step"  #@param {type:"string"}
IRODORI_V5_PDD_CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"  #@param {type:"string"}
IRODORI_V5_PDD_MODEL_PRECISION = "fp32"  #@param ["fp32", "bf16"]
IRODORI_V5_PDD_CODEC_PRECISION = "fp32"  #@param ["fp32", "bf16"]
IRODORI_V5_PDD_DECODER = "none"  #@param ["none", "w768-48k", "w384-48k"]
IRODORI_V5_PDD_PROMPT_WAV = ""  #@param {type:"string"}
IRODORI_V5_PDD_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
IRODORI_V5_PDD_VOICE_CAPTION = ""  #@param {type:"string"}
IRODORI_V5_PDD_DEFAULT_INSTRUCTIONS = ""  #@param {type:"string"}

#@markdown ---
#@markdown Irodori-TTS-Anime (third-party fine-tune, GPU required)
#@markdown - Unofficial anime-style fine-tune of Irodori-TTS-v4.1-Small, distributed by phasefield-audio rather than the official Aratako account.
#@markdown - This wrapper exposes text-only, no-reference inference with only voice="default". Caption, Voice cloning, and emoji controls are not exposed.
#@markdown - License: MIT for the upstream code, model weights, and codec. The base model's ethical restrictions prohibit unauthorized impersonation and misleading deepfakes.
IRODORI_ANIME_HF_CHECKPOINT = "phasefield-audio/Irodori-TTS-v4.1-Anime"  #@param {type:"string"}
IRODORI_ANIME_CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"  #@param {type:"string"}
IRODORI_ANIME_MODEL_PRECISION = "fp32"  #@param ["fp32", "bf16"]
IRODORI_ANIME_CODEC_PRECISION = "fp32"  #@param ["fp32", "bf16"]

#@markdown ---
#@markdown Irodori-TTS-Lite (int4-quantized Irodori-TTS, ~1GB VRAM, MIT)
#@markdown - Default checkpoint is voice-design int4 (speaker baked in, seconds derived from text via pyopenjtalk).
#@markdown - For the v3-derived int4 with built-in Duration Predictor, switch to
#@markdown   "kizuna-intelligence/Irodori-TTS-500M-v3-int4" AND set IRODORI_LITE_CHECKPOINT_FILE="model.safetensors".
#@markdown - License: MIT for the default `kizuna-intelligence/Irodori-TTS-Lite-int4` weights, inherited from upstream `Aratako/Irodori-TTS` (MIT). The alternate `kizuna-intelligence/Irodori-TTS-500M-v3-int4` HF card declares no license — confirm with upstream before commercial use.
IRODORI_LITE_HF_CHECKPOINT = "kizuna-intelligence/Irodori-TTS-Lite-int4"  #@param ["kizuna-intelligence/Irodori-TTS-Lite-int4", "kizuna-intelligence/Irodori-TTS-500M-v3-int4"]
IRODORI_LITE_CHECKPOINT_FILE = "dit_int4.safetensors"  #@param ["dit_int4.safetensors", "model.safetensors"]
IRODORI_LITE_CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"  #@param {type:"string"}
IRODORI_LITE_CODEC_INT4 = False  #@param {type:"boolean"}

#@markdown ---
#@markdown Kokoro
#@markdown - License: Apache 2.0 for both code ([hexgrad/kokoro](https://github.com/hexgrad/kokoro)) and weights ([hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)). Commercial use OK.
KOKORO_DEFAULT_VOICE = "jf_alpha"  #@param ["jf_alpha", "jf_gongitsune", "jm_kumo", "af_heart", "af_bella", "am_adam", "bf_emma", "bm_george", "zf_xiaobei"]
KOKORO_DEFAULT_LANG_CODE = "j"  #@param ["j", "a", "b", "e", "f", "h", "i", "p", "z"]

#@markdown ---
#@markdown Kokoro-ONNX (NVIDIA-optimized Kokoro-82M, onnxruntime, GPU/CPU)
#@markdown - NVIDIA's ONNX build of hexgrad/Kokoro-82M, run via onnxruntime with misaki G2P. 53 preset voices, 9 languages.
#@markdown - provider: auto/cuda prefer GPU and fall back to CPU; cpu forces CPU-only.
#@markdown - License: Apache 2.0 for both code and weights ([nvidia/kokoro-82M-onnx-opt](https://huggingface.co/nvidia/kokoro-82M-onnx-opt), base [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)). Commercial use OK.
KOKORO_ONNX_HF_MODEL = "nvidia/kokoro-82M-onnx-opt"  #@param {type:"string"}
KOKORO_ONNX_DEFAULT_VOICE = "jf_alpha"  #@param ["jf_alpha", "jf_gongitsune", "jm_kumo", "af_heart", "af_bella", "am_adam", "am_michael", "bf_emma", "bm_george", "zf_xiaobei", "zm_yunjian", "ef_dora", "ff_siwis", "hf_alpha", "if_sara", "pf_dora"]
KOKORO_ONNX_DEFAULT_LANG_CODE = "j"  #@param ["j", "a", "b", "e", "f", "h", "i", "p", "z"]
KOKORO_ONNX_PROVIDER = "auto"  #@param ["auto", "cuda", "cpu"]

#@markdown ---
#@markdown Kyutai-TTS (GPU recommended, English/French only, CC-BY-4.0 weights)
KYUTAI_HF_REPO = "kyutai/tts-1.6b-en_fr"  #@param {type:"string"}
KYUTAI_VOICE_REPO = "kyutai/tts-voices"  #@param {type:"string"}
KYUTAI_VOICE = "expresso/ex03-ex01_happy_001_channel1_334s.wav"  #@param {type:"string"}
KYUTAI_PROMPT_WAV = ""  #@param {type:"string"}
KYUTAI_DEFAULT_VOICE = "default"  #@param ["default", "clone"]

#@markdown ---
#@markdown Pokka (CPU, 25 languages / 40 voices, Mini 15 / 30)
#@markdown - Apache-2.0 code and weights. Kyutai Mimi: CC-BY-4.0. Check [voice credits](https://huggingface.co/bgub/pokka/blob/b446ce463298e0b45565b8885c6ab5d74b5e141e/docs/voice-attribution.md).
#@markdown - Both support Japanese (ja, ja-f). For clone, supply a local WAV you have permission to use (3–5 seconds).
#@markdown - The last 10 language and voice options (tr through bn) require the full pokka variant.
POKKA_VARIANT = "pokka"  #@param ["pokka", "mini"]
POKKA_LANGUAGE = "ja"  #@param ["ja", "en", "fr", "de", "es", "it", "pt", "ru", "ar", "zh", "ko", "hi", "cs", "uk", "fa", "tr", "id", "pl", "nl", "vi", "yue", "sv", "ur", "th", "bn"]
POKKA_DEFAULT_VOICE = "default"  #@param ["default", "clone", "en-us-f", "en-us-f2", "en-us-m", "en-us-m2", "en-gb-m", "en-gb-f", "en-gb-m2", "en-gb-m3", "en-au-m", "en-intl-f", "en-intl-m", "fr", "de", "es", "es-m", "it", "pt", "ru", "ru-f", "ar", "zh", "ja", "ja-f", "ko", "ko-f", "hi", "hi-m", "cs", "uk", "fa", "tr", "id", "pl", "nl", "vi", "yue", "sv", "ur", "th", "bn"]
POKKA_PROMPT_WAV = ""  #@param {type:"string"}
#@markdown ---

#@markdown Pocket-TTS (CPU-only, EN/FR/DE/IT/PT/ES, MIT code, CC-BY-4.0 weights)
POCKET_LANGUAGE = "english"  #@param ["english", "english_2026-01", "english_2026-04", "french_24l", "german_24l", "italian", "portuguese", "spanish_24l"]
POCKET_DEFAULT_SPEAKER = "alba"  #@param ["alba", "anna", "azelma", "bill_boerst", "caro_davy", "charles", "cosette", "eponine", "eve", "fantine", "george", "jane", "jean", "javert", "marius", "mary", "michael", "paul", "peter_yearsley", "stuart_bell", "vera"]
POCKET_PROMPT_WAV = ""  #@param {type:"string"}
POCKET_DEFAULT_VOICE = "default"  #@param ["default", "clone"]

#@markdown ---
#@markdown Phonon (CPU, English)
#@markdown - Gradium's 31M English checkpoint (Q8) uses the bundled `default` voice. Set `TEST_TEXT` to English before running the smoke test.
#@markdown - Runtime: MIT OR Apache-2.0. Weights, tokenizer and bundled voice: Apache-2.0.
PHONON_TEMPERATURE = 0.3  #@param {type:"number"}

#@markdown ---
#@markdown awa-tts (CPU, Japanese, 24 kHz mono WAV)
#@markdown - Code and bundled models: Apache-2.0. Upstream does not identify the training audio.
#@markdown - Only voice=default and speed=1.0. No voice cloning. Use punctuation for pauses.
#@markdown - Up to 500 characters per request, with at most 127 consecutive Latin letters (ASCII or full-width).
AWA_TTS_VOICE_MODEL = "awa-voice-2kb"  #@param ["awa-voice-2kb", "awa-voice-2kb-s1"]
AWA_TTS_G2P_MODEL = "5kb"  #@param ["5kb", "6kb"]
#@markdown ---

#@markdown chibi-tts (CPU, Japanese)
#@markdown - Voices (default first): base → yamato / mio, torano → torano, shitora → shitora / yamato / mio, ailog → あいろぐ.
#@markdown - Leave the voice at `default` when switching models. Output is 24 kHz mono WAV. Code and weights are Apache-2.0.
CHIBI_TTS_MODEL = "simulacra-inc/chibi-tts"  #@param ["simulacra-inc/chibi-tts", "tlano/chibi-tts-torano", "pipolll/chibi-tts-shitora", "AILogDev/chibi-tts-ailog"]
CHIBI_TTS_DEFAULT_VOICE = "default"  #@param ["default", "yamato", "mio", "torano", "shitora", "あいろぐ"]

#@markdown ---
#@markdown tsubu-tts (CPU, Japanese, one whisper voice)
#@markdown - Code: Apache-2.0. Keep NOTICE.txt on redistribution. No separate license is stated for sasayaki.tsubu.
#@markdown - Pitch in semitones (-6 to 6; little audible effect on this whisper voice). Only voice=default, WAV at 24 kHz, speed 0.6 to 1.6. No cloning.
#@markdown - Up to 500 characters. Split long sentences with 。 or newlines. Use hiragana to correct misreadings.
TSUBU_TTS_PITCH = 0.0  #@param {type:"number"}

#@markdown ---
#@markdown kome-tts (CPU, Japanese)
#@markdown - Experimental standalone edition with a built-in dictionary. Requires Node.js 20.12+ and outputs 24 kHz mono WAV.
#@markdown - One speaker, three acoustic model sizes: mio (58.9 KB), mio-30k (30.4 KB), mio-min (15.8 KB).
#@markdown - Code and weights: Apache-2.0. Keep the IPADIC notice for the mame-yomi dictionary.
KOME_TTS_DEFAULT_VOICE = "mio"  #@param ["mio", "mio-30k", "mio-min"]

#@markdown ---
#@markdown mame-tts (CPU, Japanese and English)
#@markdown - Node.js 20.12+, 24 kHz mono WAV. English-only sentences use English pronunciation. English words in Japanese sentences use katakana readings.
#@markdown - For Japanese, try yamato or mio. The training data for heart and michael contains only English speech.
#@markdown - Code and weights: Apache-2.0. Retain NOTICE and LICENSES (chibi-tts, IPADIC, CMUdict) when redistributing.
MAME_TTS_DEFAULT_VOICE = "yamato"  #@param ["yamato", "mio", "heart", "michael"]

#@markdown ---
#@markdown tiny-voca (CPU, English)
#@markdown - Built-in voices: `F2` and `M2`. Set `TEST_TEXT` to English for the smoke test. Speech output is 24 kHz mono WAV.
#@markdown - Code and weights: Apache-2.0. The bundled phonemizer data retains its upstream license notices.
TINY_VOCA_DEFAULT_VOICE = "F2"  #@param ["F2", "M2"]

#@markdown ---
#@markdown MeloTTS
#@markdown - License: MIT for both code ([myshell-ai/MeloTTS](https://github.com/myshell-ai/MeloTTS)) and the per-language weight repos. Commercial use OK.
MELO_LANGUAGE = "JP"  #@param ["JP", "EN", "ZH", "ES", "FR", "KR"]
MELO_DEFAULT_VOICE = "JP"  #@param ["JP", "EN-Default", "EN-US", "EN-BR", "EN_INDIA", "EN-AU", "ZH", "ES", "FR", "KR"]

#@markdown ---
#@markdown Style-Bert-VITS2
#@markdown - License: code is **AGPL-3.0** ([litagin02/Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2)); default weights are **CC-BY-SA-4.0** (`litagin/style_bert_vits2_jvnv`, inherited from the JVNV corpus). Commercial use is permitted only under copyleft obligations: AGPL §13 requires source disclosure to network users; CC-BY-SA requires attribution + share-alike on any derivative.
STYLE_BERT_MODEL_REPO = "litagin/style_bert_vits2_jvnv"  #@param {type:"string"}
STYLE_BERT_MODEL_SUBDIR = "jvnv-F2-jp"  #@param {type:"string"}
STYLE_BERT_MODEL_NAME = "jvnv-F2-jp"  #@param {type:"string"}
STYLE_BERT_SPEAKER_ID = 0  #@param {type:"integer"}
STYLE_BERT_STYLE = "Neutral"  #@param {type:"string"}

#@markdown ---
#@markdown Piper
#@markdown - License: code is MIT ([rhasspy/piper](https://github.com/rhasspy/piper)). The default `rhasspy/piper-voices` repo is MIT at the repo level, but **each individual voice has its own license** (MIT / CC0 / CC-BY / CC-BY-SA / etc.) depending on dataset provenance. Before commercial deployment, check the specific voice's MODEL_CARD inside the voice repo.
PIPER_VOICE = "en_US-lessac-medium"  #@param {type:"string"}
PIPER_SPEAKER_ID = -1  #@param {type:"integer"}

#@markdown ---
#@markdown Piper-Plus
PIPER_PLUS_MODEL = "tsukuyomi"  #@param {type:"string"}

#@markdown ---
#@markdown LongTail-TTS (Japanese, BF16 CUDA GPU)
#@markdown - One built-in voice: `ref_audio` (also `default`). No cloning. 24 kHz mono WAV, speed 1.0. MAX_NEW_TOKENS accepts 1–2048.
#@markdown - [Non-commercial only](https://huggingface.co/SakanaAI/longtail-tts/blob/3b3882787e4ca1bf8ee3d2768d42c7f34fcd37b2/LICENSE): weights, speaker assets, derivatives and outputs. Do not share the public URL or provide inference to third parties, even for free. Turn off EXPOSE_PUBLIC_URL when unnecessary.
#@markdown - Credit LongTail-TTS by Sakana AI when sharing outputs, redistributing models or presenting research. Clearly label shared audio as AI-generated speech. See section 5 for exceptions and permissions.
LONGTAIL_TTS_SEED = 42  #@param {type:"integer"}
LONGTAIL_TTS_MAX_NEW_TOKENS = 2048  #@param {type:"integer"}

#@markdown ---
#@markdown Qwen3-TTS (GPU required)
QWEN3_HF_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"  #@param ["Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"]
QWEN3_LANGUAGE = "Japanese"  #@param ["Chinese", "English", "Japanese", "Korean", "German", "French", "Russian", "Portuguese", "Spanish", "Italian"]
QWEN3_DEFAULT_SPEAKER = "ono_anna"  #@param ["aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian"]

#@markdown ---
#@markdown VoXtream3 (GPU, 80 languages including Japanese)
#@markdown - **Noncommercial use only**. Weights: CC-BY-NC-4.0. Code: MIT. Installs eSpeak NG (GPL-3.0-or-later).
#@markdown - A reference is required. ja-female (default) and ja-male use [herimor/voxtream3-prompts](https://huggingface.co/datasets/herimor/voxtream3-prompts) (Google FLEURS-R, CC BY 4.0).
#@markdown - For clone, set a local WAV you have permission to use (3 to 15 seconds, no transcript). Anyone with the public URL can use it.
#@markdown - Select the language of the text. WAV only, speed 1.0. First launch downloads models and warms up CUDA graphs.
VOXTREAM3_LANGUAGE = "ja"  #@param ["ja", "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bs", "ca", "cmn", "cs", "cy", "da", "de", "el", "en", "es", "et", "eu", "fa", "fi", "fr", "ga", "gn", "gu", "he", "hi", "hr", "hu", "hy", "id", "is", "it", "ka", "kk", "kn", "ko", "ku", "ky", "lt", "lv", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "nb", "ne", "nl", "om", "or", "pa", "pl", "pt", "ro", "ru", "sd", "sk", "sl", "sq", "sr", "sv", "sw", "ta", "te", "th", "ti", "tr", "tt", "ug", "uk", "ur", "uz", "vi", "yue"]
VOXTREAM3_DEFAULT_VOICE = "ja-female"  #@param ["ja-female", "ja-male", "clone"]
VOXTREAM3_PROMPT_WAV = ""  #@param {type:"string"}
#@markdown ---

#@markdown VoxCPM2 (GPU required)
VOXCPM_HF_MODEL = "openbmb/VoxCPM2"  #@param {type:"string"}
VOXCPM_CFG_VALUE = 2.0  #@param {type:"number"}
VOXCPM_INFERENCE_TIMESTEPS = 10  #@param {type:"integer"}

#@markdown ---
#@markdown MOSS-TTS-Nano (CPU OK)
MOSS_TTS_NANO_HF_MODEL = "OpenMOSS-Team/MOSS-TTS-Nano-100M"  #@param {type:"string"}
MOSS_TTS_NANO_MODE = "continuation"  #@param ["continuation", "voice_clone"]

#@markdown ---
#@markdown MOSS-TTS-v1.5 (A100 required — L4 22GB is insufficient, 31 languages, Apache 2.0)
#@markdown - 8B-parameter LLM-based TTS from [OpenMOSS/MOSS-TTS](https://github.com/OpenMOSS/MOSS-TTS) with zero-shot voice cloning.
#@markdown - Verified on Colab A100; OOM-confirmed on Colab L4 (22GB) — transformers device_map pre-allocates ~22GB at load before the audio tokenizer is moved to GPU.
#@markdown - Installs with the upstream `[torch-runtime]` extra (`torch==2.9.1+cu128`, `transformers==5.0.0`) plus `accelerate` under a dedicated Python 3.12 venv.
#@markdown - License: code and weights are both Apache 2.0. Commercial use OK.
MOSS_TTS_V1_5_HF_MODEL = "OpenMOSS-Team/MOSS-TTS-v1.5"  #@param {type:"string"}
MOSS_TTS_V1_5_LANGUAGE = "Japanese"  #@param ["Chinese", "Cantonese", "English", "Arabic", "Czech", "Danish", "Dutch", "Finnish", "French", "German", "Greek", "Hebrew", "Hindi", "Hungarian", "Italian", "Japanese", "Korean", "Macedonian", "Malay", "Persian", "Polish", "Portuguese", "Romanian", "Russian", "Spanish", "Swahili", "Swedish", "Tagalog", "Thai", "Turkish", "Vietnamese"]
MOSS_TTS_V1_5_PROMPT_WAV = ""  #@param {type:"string"}
MOSS_TTS_V1_5_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
MOSS_TTS_V1_5_ATTN_IMPL = "sdpa"  #@param ["sdpa", "eager", "flash_attention_2"]
MOSS_TTS_V1_5_MAX_NEW_TOKENS = 4096  #@param {type:"integer"}

#@markdown ---
#@markdown MOSS-TTS-Local-v1.5 (L4 OK — ~4B MossTTSLocal, 31 languages, 48kHz stereo, Apache 2.0)
#@markdown - ~4B-parameter MossTTSLocal checkpoint from [OpenMOSS/MOSS-TTS](https://github.com/OpenMOSS/MOSS-TTS) with zero-shot voice cloning.
#@markdown - Lighter than the 8B MOSS-TTS-v1.5 (MossTTSDelay), so it fits on Colab L4; uses MOSS-Audio-Tokenizer-v2 for native 48kHz stereo output.
#@markdown - Installs with the upstream `[torch-runtime]` extra (`torch==2.9.1+cu128`, `transformers==5.0.0`) plus `accelerate` under a dedicated Python 3.12 venv.
#@markdown - License: code and weights are both Apache 2.0. Commercial use OK.
MOSS_LOCAL_V1_5_HF_MODEL = "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"  #@param {type:"string"}
MOSS_LOCAL_V1_5_LANGUAGE = "Japanese"  #@param ["Chinese", "Cantonese", "English", "Arabic", "Czech", "Danish", "Dutch", "Finnish", "French", "German", "Greek", "Hebrew", "Hindi", "Hungarian", "Italian", "Japanese", "Korean", "Macedonian", "Malay", "Persian", "Polish", "Portuguese", "Romanian", "Russian", "Spanish", "Swahili", "Swedish", "Tagalog", "Thai", "Turkish", "Vietnamese"]
MOSS_LOCAL_V1_5_PROMPT_WAV = ""  #@param {type:"string"}
MOSS_LOCAL_V1_5_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
MOSS_LOCAL_V1_5_ATTN_IMPL = "sdpa"  #@param ["sdpa", "eager", "flash_attention_2"]
MOSS_LOCAL_V1_5_MAX_NEW_TOKENS = 4096  #@param {type:"integer"}

#@markdown ---
#@markdown NeuTTS-Mini-1 (CPU, 9 languages, 22 voices, Perth watermark)
#@markdown - Accept the [model terms](https://huggingface.co/neuphonic/neutts-mini-1). Set HF_TOKEN in Colab Secrets with notebook access or in the environment.
#@markdown - NeuTTS Open License 1.1 covers commercial use of outputs. Check terms at USD 1M annual revenue or above.
#@markdown - Japanese: haruka / kenji. For clone, set the recording language and supply an authorized local WAV and its transcript.
NEUTTS_MINI_LANGUAGE = "ja"  #@param ["ja", "en", "fr", "de", "es", "pt", "it", "ko", "zh"]
NEUTTS_MINI_DEFAULT_VOICE = "default"  #@param ["default", "amelia", "oscar", "jonas", "lucia", "camille", "wei", "lena", "felix", "carmen", "diego", "chloe", "louis", "giulia", "marco", "haruka", "kenji", "minji", "junho", "rafael", "beatriz", "mei", "hao", "clone"]
NEUTTS_MINI_PROMPT_WAV = ""  #@param {type:"string"}
NEUTTS_MINI_PROMPT_TEXT = ""  #@param {type:"string"}
#@markdown ---

#@markdown NeuTTS (CPU OK, EN/ES/DE/FR, voice cloning)
#@markdown - License is **split** across backbones:
#@markdown   - Code [neuphonic/neutts](https://github.com/neuphonic/neutts): Apache 2.0.
#@markdown   - Weights `neuphonic/neutts-air` and codec `neuphonic/neucodec`: Apache 2.0 (commercial use OK).
#@markdown   - Weights `neuphonic/neutts-nano` and the per-language Nano variants (`-french` / `-german` / `-spanish`): **NeuTTS Open License v1.0** — commercial use OK only if your annual revenue is below USD $5M; above that, a paid license from Neuphonic is required.
#@markdown - All outputs include a Resemble Perth (imperceptible) watermark.
NEUTTS_BACKBONE_REPO = "neuphonic/neutts-air"  #@param ["neuphonic/neutts-air", "neuphonic/neutts-nano", "neuphonic/neutts-nano-french", "neuphonic/neutts-nano-german", "neuphonic/neutts-nano-spanish"]
NEUTTS_CODEC_REPO = "neuphonic/neucodec"  #@param {type:"string"}
NEUTTS_DEFAULT_VOICE = "jo"  #@param ["dave", "jo", "greta", "juliette", "mateo"]

#@markdown ---
#@markdown Sarashina-TTS (GPU required, ~6GB VRAM, JP/EN, NonCommercial)
SARASHINA_HF_MODEL = "sbintuitions/sarashina2.2-tts"  #@param {type:"string"}
SARASHINA_USE_VLLM = False  #@param {type:"boolean"}
SARASHINA_PROMPT_WAV = ""  #@param {type:"string"}
SARASHINA_PROMPT_TEXT = ""  #@param {type:"string"}
SARASHINA_DEFAULT_VOICE = "default"  #@param ["default", "clone"]

#@markdown ---
#@markdown Chatterbox Multilingual V3 (GPU recommended, 0.5B, 23 languages incl JP, voice cloning)
#@markdown - V3 improves speaker similarity, naturalness, and stability while reducing hallucinations versus V2.
#@markdown - V3 is not yet in PyPI 0.1.7; the installer pins an official GitHub commit that contains the V3 API.
#@markdown - Code and V3 weights: MIT. All outputs include Resemble's imperceptible Perth watermark.
CHATTERBOX_LANGUAGE = "ja"  #@param ["ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko", "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh"]
CHATTERBOX_T3_MODEL = "v3"  #@param ["v3", "v2"]
CHATTERBOX_PROMPT_WAV = ""  #@param {type:"string"}
CHATTERBOX_DEFAULT_VOICE = "default"  #@param ["default", "clone"]

#@markdown ---
#@markdown Zonos (GPU recommended, JP/EN/ZH/FR/DE, voice cloning, Apache 2.0)
ZONOS_HF_MODEL = "Zyphra/Zonos-v0.1-transformer"  #@param {type:"string"}
ZONOS_LANGUAGE = "ja"  #@param ["en", "ja", "zh", "fr", "de"]
ZONOS_PROMPT_WAV = ""  #@param {type:"string"}
ZONOS_DEFAULT_VOICE = "default"  #@param ["default", "clone"]

#@markdown ---
#@markdown ZONOS2 (L4 required, 41 languages incl. Japanese, voice cloning)
#@markdown - Zyphra's latest TTS: MoE backbone + DAC tokens + ECAPA-TDNN embedding, served by the bundled Mini-SGLang server. We launch `uv run python -m zonos2` as a backend and proxy its `/tts/generate` (44.1 kHz float32 PCM) as OpenAI-compatible.
#@markdown - **GPU sm_80+ required** (L4 / A100): the backbone uses flashinfer / sgl_kernel / cutlass kernels, so T4 does not work. First launch is slow (`uv sync` fetches GPU kernels, then the weights download).
#@markdown - `default` = a shipped reference voice (`default_voices/<ZONOS2_DEFAULT_REF>`); set `ZONOS2_PROMPT_WAV` and use `voice="clone"` for your own reference. `accurate_mode` on = closer voice match, off = more expressive.
#@markdown - License: code is **MIT** (pyproject), weights are **Apache-2.0** ([HF model card](https://huggingface.co/Zyphra/ZONOS2)). Both allow commercial use.
ZONOS2_HF_MODEL = "Zyphra/ZONOS2"  #@param {type:"string"}
ZONOS2_LANGUAGE = "ja"  #@param ["en_us", "en_gb", "fr_fr", "de", "es", "it", "pt_br", "ja", "cmn", "ko"]
ZONOS2_PROMPT_WAV = ""  #@param {type:"string"}
ZONOS2_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
ZONOS2_DEFAULT_REF = "AmericanFemale.mp3"  #@param {type:"string"}
ZONOS2_ACCURATE_MODE = True  #@param {type:"boolean"}
ZONOS2_SEED = -1  #@param {type:"integer"}

#@markdown ---
#@markdown ZONOS3-Mini (L4 recommended, 43 languages including Japanese)
#@markdown - The official Transformers checkpoint includes the ZAC-1 decoder and speaker encoder.
#@markdown - Use `default` for Savannah or set `ZONOS3_MINI_PROMPT_WAV` (up to 60 seconds used) for `clone`.
#@markdown - Speaking rate is in UTF-8 bytes/second (0 leaves it unset). Speaker CFG above 1 strengthens voice conditioning and costs an extra model pass per step.
ZONOS3_MINI_LANGUAGE = "ja"  #@param {type:"string"}
ZONOS3_MINI_PROMPT_WAV = ""  #@param {type:"string"}
ZONOS3_MINI_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
ZONOS3_MINI_SPEAKING_RATE = 0.0  #@param {type:"number"}
ZONOS3_MINI_SPEAKER_CFG_SCALE = 1.0  #@param {type:"number"}

#@markdown ---
#@markdown OuteTTS (CPU OK, multilingual incl JP, voice cloning)
#@markdown - 0.6B: code/weights both Apache 2.0 (commercial use OK).
#@markdown - 1B: weights are CC-BY-NC-SA-4.0 + Llama 3.2 Community License (non-commercial only).
OUTETTS_MODEL_SIZE = "0.6B"  #@param ["0.6B", "1B"]
OUTETTS_BACKEND = "HF"  #@param ["HF", "LLAMACPP"]
OUTETTS_DEFAULT_SPEAKER = "EN-FEMALE-1-NEUTRAL"  #@param {type:"string"}
OUTETTS_PROMPT_WAV = ""  #@param {type:"string"}
OUTETTS_PROMPT_TEXT = ""  #@param {type:"string"}
OUTETTS_DEFAULT_VOICE = "default"  #@param ["default", "clone"]

#@markdown ---
#@markdown Dia (GPU recommended, English-only, [S1]/[S2] dialogue, Apache 2.0)
DIA_HF_MODEL = "nari-labs/Dia-1.6B-0626"  #@param {type:"string"}
DIA_COMPUTE_DTYPE = "float16"  #@param ["float16", "bfloat16", "float32"]
DIA_PROMPT_WAV = ""  #@param {type:"string"}
DIA_PROMPT_TEXT = ""  #@param {type:"string"}
DIA_DEFAULT_VOICE = "default"  #@param ["default", "clone"]

#@markdown ---
#@markdown OpenVoice V2 (GPU recommended, multilingual incl JP, voice cloning, MIT)
#@markdown - Pipeline: MeloTTS base TTS -> ToneColorConverter (V2 checkpoints).
#@markdown - May hit the same MeloTTS dependency issue that breaks the standalone MeloTTS engine.
OPENVOICE_LANGUAGE = "JP"  #@param ["EN", "ES", "FR", "ZH", "JP", "KR"]
OPENVOICE_PROMPT_WAV = ""  #@param {type:"string"}
OPENVOICE_DEFAULT_VOICE = "default"  #@param ["default", "clone"]

#@markdown ---
#@markdown CosyVoice2 (GPU recommended, multilingual incl JP, Apache 2.0)
#@markdown - Forces a Python 3.10 venv because upstream pins (torch 2.3.1, openai-whisper 20231117, etc.) do not resolve under Python 3.12.
#@markdown - License: Apache 2.0 for both code ([FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice)) and weights ([FunAudioLLM/CosyVoice2-0.5B](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B)). Commercial use OK. The model card adds a non-binding academic-purpose / takedown request.
COSYVOICE_HF_MODEL = "FunAudioLLM/CosyVoice2-0.5B"  #@param {type:"string"}
COSYVOICE_PROMPT_WAV = ""  #@param {type:"string"}
COSYVOICE_PROMPT_TEXT = ""  #@param {type:"string"}
COSYVOICE_DEFAULT_VOICE = "default"  #@param ["default", "clone"]

#@markdown ---
#@markdown CosyVoice3 (GPU recommended, 9 languages incl JP, voice cloning + instruction control)
#@markdown - Japanese text must be converted to Katakana per upstream guidance.
#@markdown - Code and `Fun-CosyVoice3-0.5B-2512` weights are Apache 2.0. The upstream README also includes an academic/demo disclaimer and takedown request.
COSYVOICE3_HF_MODEL = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"  #@param {type:"string"}
COSYVOICE3_PROMPT_WAV = ""  #@param {type:"string"}
COSYVOICE3_PROMPT_TEXT = ""  #@param {type:"string"}
COSYVOICE3_INSTRUCT = ""  #@param {type:"string"}
COSYVOICE3_DEFAULT_VOICE = "default"  #@param ["default", "clone"]

#@markdown ---
#@markdown Spark-TTS (GPU recommended, EN/ZH only, voice cloning + gender/pitch/speed control)
#@markdown - Code: Apache 2.0. Weights: CC BY-NC-SA 4.0 (non-commercial only) due to training data license.
SPARK_HF_MODEL = "SparkAudio/Spark-TTS-0.5B"  #@param {type:"string"}
SPARK_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
SPARK_DEFAULT_GENDER = "female"  #@param ["male", "female"]
SPARK_DEFAULT_PITCH = "moderate"  #@param ["very_low", "low", "moderate", "high", "very_high"]
SPARK_DEFAULT_SPEED = "moderate"  #@param ["very_low", "low", "moderate", "high", "very_high"]
SPARK_PROMPT_WAV = ""  #@param {type:"string"}
SPARK_PROMPT_TEXT = ""  #@param {type:"string"}

#@markdown ---
#@markdown Orpheus-TTS (currently not working — HF-gated weights)
#@markdown - Code: Apache 2.0. Weights: Apache 2.0 + Llama 3.2 Community License (base model).
#@markdown - Pinned to vllm==0.7.3 due to a known regression in newer vLLM 0.7.x.
#@markdown - **Before running**: request access to canopylabs/orpheus-3b-0.1-ft AND
#@markdown   meta-llama/Llama-3.2-3B-Instruct on HF, accept the Llama 3.2 license,
#@markdown   then set the `HF_TOKEN` environment variable before this cell (a Colab Secret alone is not enough).
#@markdown   See "Engines that need a Hugging Face token" in the README.
ORPHEUS_HF_MODEL = "canopylabs/orpheus-tts-0.1-finetune-prod"  #@param {type:"string"}
ORPHEUS_DEFAULT_VOICE = "tara"  #@param ["tara", "leah", "jess", "leo", "dan", "mia", "zac", "zoe"]
ORPHEUS_MAX_MODEL_LEN = 2048  #@param {type:"integer"}

#@markdown ---
#@markdown VibeVoice-Realtime (GPU required, 0.5B, single speaker, ~10 min)
#@markdown - English is the supported language; Japanese and eight other languages have experimental preset voices.
#@markdown - Code/weights: MIT, but the model card limits intended use to research and development. No custom voice cloning.
VIBEVOICE_HF_MODEL = "microsoft/VibeVoice-Realtime-0.5B"  #@param {type:"string"}
VIBEVOICE_DEFAULT_SPEAKER = "jp-Spk1_woman"  #@param {type:"string"}
VIBEVOICE_DDPM_STEPS = 5  #@param {type:"integer"}
VIBEVOICE_CFG_SCALE = 1.5  #@param {type:"number"}

#@markdown ---
#@markdown OmniVoice (GPU recommended; CPU possible but slow; 0.6B; 600+ languages)
#@markdown - `auto` needs no reference. `design` needs `OMNIVOICE_INSTRUCT`; `clone` needs both prompt fields.
#@markdown - Code: Apache-2.0. Main weights: **CC-BY-NC** (non-commercial). The bundled Higgs Audio 2 tokenizer uses the Boson Community License (>100k annual users need an expanded license).
OMNIVOICE_HF_MODEL = "k2-fsa/OmniVoice"  #@param {type:"string"}
OMNIVOICE_LANGUAGE = "ja"  #@param {type:"string"}
OMNIVOICE_DEFAULT_VOICE = "auto"  #@param ["auto", "design", "clone"]
OMNIVOICE_PROMPT_WAV = ""  #@param {type:"string"}
OMNIVOICE_PROMPT_TEXT = ""  #@param {type:"string"}
OMNIVOICE_INSTRUCT = ""  #@param {type:"string"}
OMNIVOICE_NUM_STEPS = 32  #@param {type:"integer"}
OMNIVOICE_GUIDANCE_SCALE = 2.0  #@param {type:"number"}

#@markdown ---
#@markdown FireRedTTS2 (CUDA GPU required, 1.5B, 7 languages incl JP, long-form dialogue)
#@markdown - `monologue`: random speaker or clone. `dialogue`: random speakers with `[S1]`...`[S4]` input.
#@markdown - Code/weights/Qwen tokenizer: Apache-2.0. Upstream restricts zero-shot cloning to academic research.
FIREREDTTS2_HF_MODEL = "FireRedTeam/FireRedTTS2"  #@param {type:"string"}
FIREREDTTS2_GENERATION_MODE = "monologue"  #@param ["monologue", "dialogue"]
FIREREDTTS2_DEFAULT_VOICE = "random"  #@param ["random", "clone"]
FIREREDTTS2_PROMPT_WAV = ""  #@param {type:"string"}
FIREREDTTS2_PROMPT_TEXT = ""  #@param {type:"string"}
FIREREDTTS2_TEMPERATURE = 0.75  #@param {type:"number"}
FIREREDTTS2_TOPK = 20  #@param {type:"integer"}
FIREREDTTS2_USE_BF16 = True  #@param {type:"boolean"}

#@markdown ---
#@markdown IndexTTS2 (GPU recommended; CPU possible but slow; EN/ZH; zero-shot cloning + emotion control)
#@markdown - `default` uses the official demo reference; set `INDEXTTS2_PROMPT_WAV` and use `clone` for your own speaker.
#@markdown - Emotion can come from a separate audio reference, natural-language description, or an 8-value vector ordered as happy, angry, sad, afraid, disgusted, melancholic, surprised, calm.
#@markdown - The advertised precise duration control is explicitly not enabled in the public release, so `speed` remains 1.0.
#@markdown - License: Bilibili Model Use License (separate permission above 100M monthly users or RMB 1B annual revenue). The required MaskGCT semantic codec is CC-BY-NC-4.0, making the effective stack non-commercial.
INDEXTTS2_HF_MODEL = "IndexTeam/IndexTTS-2"  #@param {type:"string"}
INDEXTTS2_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
INDEXTTS2_PROMPT_WAV = ""  #@param {type:"string"}
INDEXTTS2_EMOTION_WAV = ""  #@param {type:"string"}
INDEXTTS2_EMOTION_TEXT = ""  #@param {type:"string"}
INDEXTTS2_EMOTION_VECTOR = ""  #@param {type:"string"}
INDEXTTS2_EMOTION_ALPHA = 0.6  #@param {type:"number"}
INDEXTTS2_USE_RANDOM = False  #@param {type:"boolean"}
INDEXTTS2_USE_FP16 = True  #@param {type:"boolean"}

#@markdown ---
#@markdown IndexTTS-2.5 (L4 recommended, Japanese / English / Chinese / Spanish / Arabic)
#@markdown - `default` uses the official demo reference. For `clone`, set `INDEXTTS25_PROMPT_WAV` to a recording you have permission to use.
#@markdown - Write out numbers and dates as they should be spoken in Japanese. The API accepts `speed` from 0.5 to 2.0.
#@markdown - Code and weights use the bilibili Model Use License Agreement. Commercial use is subject to its terms.
INDEXTTS25_LANGUAGE = "ja"  #@param ["ja", "en", "zh", "es", "ar"]
INDEXTTS25_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
INDEXTTS25_PROMPT_WAV = ""  #@param {type:"string"}

#@markdown ---
#@markdown Bark (GPU recommended, 13 languages, MIT)
#@markdown - License: code & weights both MIT. Generative audio (laughter, sound effects).
BARK_DEFAULT_VOICE = "v2/en_speaker_6"  #@param ["v2/en_speaker_0", "v2/en_speaker_6", "v2/en_speaker_9", "v2/ja_speaker_0", "v2/ja_speaker_6", "v2/ja_speaker_9", "v2/zh_speaker_0", "v2/zh_speaker_6", "v2/de_speaker_0", "v2/es_speaker_0", "v2/fr_speaker_0", "v2/hi_speaker_0", "v2/it_speaker_0", "v2/ko_speaker_0", "v2/pt_speaker_0", "v2/ru_speaker_0"]
BARK_USE_SMALL_MODELS = False  #@param {type:"boolean"}

#@markdown ---
#@markdown ChatTTS (GPU recommended, EN/ZH, AGPL-3.0+ code / CC-BY-NC-4.0 weights)
#@markdown - **Non-commercial only.** Weights contain intentional high-frequency noise to deter misuse.
CHATTTS_DEFAULT_VOICE = "default"  #@param ["default", "random"]
CHATTTS_SEED = 2  #@param {type:"integer"}
CHATTTS_TEMPERATURE = 0.3  #@param {type:"number"}

#@markdown ---
#@markdown Sesame CSM-1B (GPU required, English-only, Apache 2.0)
#@markdown - **HF gated**: accept terms for `sesame/csm-1b` AND `meta-llama/Llama-3.2-1B`, then set the `HF_TOKEN` environment variable (see "Engines that need a Hugging Face token" in the README).
#@markdown - License: CSM weights ([sesame/csm-1b](https://huggingface.co/sesame/csm-1b)) and code ([SesameAILabs/csm](https://github.com/SesameAILabs/csm)) are Apache 2.0, but the **effective stack is governed by the Llama 3.2 Community License** because of the meta-llama/Llama-3.2-1B backbone. Commercial use is OK below ~700M MAU and requires "Built with Llama" attribution + Meta's Acceptable Use Policy compliance.
CSM_HF_MODEL = "sesame/csm-1b"  #@param {type:"string"}
CSM_LLAMA_MODEL = "meta-llama/Llama-3.2-1B"  #@param {type:"string"}
CSM_DEFAULT_VOICE = "default"  #@param {type:"string"}
CSM_DEFAULT_SPEAKER = 0  #@param {type:"integer"}
CSM_MAX_AUDIO_LENGTH_MS = 10000  #@param {type:"integer"}
CSM_TEMPERATURE = 0.9  #@param {type:"number"}

#@markdown ---
#@markdown MisoTTS (A100 required — Sesame CSM fork, 8B, English-centric, Modified MIT)
#@markdown - **No HF_TOKEN needed**: `generator.py` hardcodes the gated `meta-llama/Llama-3.2-1B` tokenizer, so the wrapper redirects it to the ungated, byte-identical `MISOTTS_TOKENIZER_REPO` (default `unsloth/Llama-3.2-1B`). Set it to `meta-llama/Llama-3.2-1B` (with `HF_TOKEN` + license acceptance) to use the official source instead.
#@markdown - License: MisoTTS code & weights are **Modified MIT** ([MisoLabsAI/MisoTTS](https://github.com/MisoLabsAI/MisoTTS), [MisoLabs/MisoTTS](https://huggingface.co/MisoLabs/MisoTTS)) — commercial use OK, but products with >50M MAU or >$10M/month revenue must display "Miso Labs" in the UI. The Llama 3.2 tokenizer (ungated mirror or official) is governed by the **Llama 3.2 Community License**. Output carries an inaudible SilentCipher watermark applied inside `generate()` (do not remove).
#@markdown - The ~32GB F32 checkpoint loads as bf16 (~16GB on GPU). `voice="clone"` needs `MISOTTS_PROMPT_WAV` (optionally `MISOTTS_PROMPT_TEXT`); otherwise use `voice="default"` / `speaker_<int>`.
MISOTTS_HF_MODEL = "MisoLabs/MisoTTS"  #@param {type:"string"}
MISOTTS_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
MISOTTS_DEFAULT_SPEAKER = 0  #@param {type:"integer"}
MISOTTS_PROMPT_WAV = ""  #@param {type:"string"}
MISOTTS_PROMPT_TEXT = ""  #@param {type:"string"}
MISOTTS_MAX_AUDIO_LENGTH_MS = 30000  #@param {type:"integer"}
MISOTTS_TEMPERATURE = 0.9  #@param {type:"number"}
MISOTTS_TOPK = 50  #@param {type:"integer"}
MISOTTS_TOKENIZER_REPO = "unsloth/Llama-3.2-1B"  #@param {type:"string"}

#@markdown MioTTS (GPU recommended ~4-6GB VRAM, T4 OK, Japanese/English, voice cloning)
#@markdown - Aratako's LLM-based TTS: a Qwen3-1.7B-Base backbone generates MioCodec tokens (25 Hz) that decode to 44.1 kHz audio. We host the GGUF (`MIOTTS_GGUF_REPO`/`MIOTTS_GGUF_FILE`) with a prebuilt **llama-cpp-python CUDA wheel** (no Linux CUDA `llama-server` binary exists), run `run_server.py` as the synthesis backend, and proxy its `/v1/tts` as OpenAI-compatible `/v1/audio/speech`. Match `MIOTTS_LLAMA_CUDA` to Colab's CUDA (cu121..cu125).
#@markdown - `default` uses the shipped preset `MIOTTS_DEFAULT_PRESET`; you can also pass a preset name directly as the voice (`jp_female` / `jp_male` / `en_female` / `en_male`). Set `MIOTTS_PROMPT_WAV` and use `voice="clone"` for your own reference audio.
#@markdown - License: code is **MIT**, **MioTTS-1.7B** weights are **Apache-2.0** ([HF](https://huggingface.co/Aratako/MioTTS-1.7B)), **MioCodec** is **Apache-2.0**. ⚠️ The bundled default presets are derived from T5Gemma-TTS / Gemini 2.5 Pro TTS and **cannot be used commercially** — clone your own voice for commercial use.
MIOTTS_GGUF_REPO = "Aratako/MioTTS-GGUF"  #@param {type:"string"}
MIOTTS_GGUF_FILE = "MioTTS-1.7B-Q8_0.gguf"  #@param ["MioTTS-1.7B-BF16.gguf", "MioTTS-1.7B-Q8_0.gguf", "MioTTS-1.7B-Q6_K.gguf", "MioTTS-1.7B-Q4_K_M.gguf", "MioTTS-0.6B-Q8_0.gguf", "MioTTS-1.2B-Q8_0.gguf", "MioTTS-2.6B-Q8_0.gguf"]
MIOTTS_CODEC_MODEL = "Aratako/MioCodec-25Hz-44.1kHz-v2"  #@param {type:"string"}
MIOTTS_LLAMA_CUDA = "cu124"  #@param ["cu121", "cu122", "cu123", "cu124", "cu125"]
MIOTTS_N_CTX = 8192  #@param {type:"integer"}
MIOTTS_DEFAULT_PRESET = "jp_female"  #@param ["jp_female", "jp_male", "en_female", "en_male"]
MIOTTS_DEFAULT_VOICE = "default"  #@param ["default", "clone", "jp_female", "jp_male", "en_female", "en_male"]
MIOTTS_PROMPT_WAV = ""  #@param {type:"string"}
MIOTTS_TEMPERATURE = 0.8  #@param {type:"number"}
MIOTTS_TOP_P = 1.0  #@param {type:"number"}
MIOTTS_REPETITION_PENALTY = 1.0  #@param {type:"number"}
MIOTTS_MAX_TOKENS = 700  #@param {type:"integer"}

#@markdown ---
#@markdown StyleTTS 2 (GPU recommended, English-only, MIT code / Custom weights)
#@markdown - Uses sidharthrajaram/StyleTTS2 (MIT, gruut-based — GPL-free).
#@markdown - Weights from yl4579/StyleTTS2-LibriTTS require disclosing that audio is synthesized.
STYLETTS2_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
STYLETTS2_PROMPT_WAV = ""  #@param {type:"string"}
STYLETTS2_ALPHA = 0.3  #@param {type:"number"}
STYLETTS2_BETA = 0.7  #@param {type:"number"}
STYLETTS2_DIFFUSION_STEPS = 5  #@param {type:"integer"}
STYLETTS2_EMBEDDING_SCALE = 1.0  #@param {type:"number"}

#@markdown ---
#@markdown MaskGCT (GPU required, EN/ZH, MIT code / CC-BY-NC-4.0 weights)
#@markdown - **Non-commercial only.** Zero-shot voice cloning — always uses a reference audio.
MASKGCT_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
MASKGCT_PROMPT_WAV = ""  #@param {type:"string"}
MASKGCT_PROMPT_TEXT = ""  #@param {type:"string"}
MASKGCT_PROMPT_LANG = "en"  #@param ["en", "zh", "ja", "ko", "fr", "de"]
MASKGCT_TARGET_LANG = "en"  #@param ["en", "zh", "ja", "ko", "fr", "de"]

#@markdown ---
#@markdown GPT-SoVITS (GPU recommended, ZH/EN/JA/KO/YUE, MIT)
#@markdown - Few-shot voice cloning (5-second reference). Reference audio + transcript required.
#@markdown - License: MIT for both code ([RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)) and pretrained weights (`lj1995/GPT-SoVITS`). Commercial use OK. Per-version (v1/v2/v3/v4) licenses are not individually attested upstream — verify before shipping a commercial product.
GPT_SOVITS_VERSION = "v2"  #@param ["v1", "v2", "v2Pro", "v2ProPlus", "v3", "v4"]
GPT_SOVITS_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
GPT_SOVITS_PROMPT_WAV = ""  #@param {type:"string"}
GPT_SOVITS_PROMPT_TEXT = ""  #@param {type:"string"}
GPT_SOVITS_PROMPT_LANG = "en"  #@param ["en", "zh", "ja", "ko", "yue", "auto"]
GPT_SOVITS_TARGET_LANG = "en"  #@param ["en", "zh", "ja", "ko", "yue", "auto"]

#@markdown ---
#@markdown Higgs Audio v2 (A100/L4 required, VRAM 24GB+, voice cloning)
#@markdown - Code: Apache-2.0. **Weights: Boson Higgs Audio 2 Community License** (Llama-derived).
#@markdown - Restrictions: >100k MAU requires extra license; outputs cannot be used to train other LLMs.
HIGGS_HF_MODEL = "bosonai/higgs-audio-v2-generation-3B-base"  #@param {type:"string"}
HIGGS_HF_TOKENIZER = "bosonai/higgs-audio-v2-tokenizer"  #@param {type:"string"}
HIGGS_DEFAULT_VOICE = "default"  #@param {type:"string"}
HIGGS_DEFAULT_REF_VOICE = "belinda"  #@param {type:"string"}
HIGGS_PROMPT_WAV = ""  #@param {type:"string"}
HIGGS_PROMPT_TEXT = ""  #@param {type:"string"}
HIGGS_MAX_NEW_TOKENS = 1024  #@param {type:"integer"}
HIGGS_TEMPERATURE = 0.7  #@param {type:"number"}

#@markdown ---
#@markdown Higgs Audio v3 (A100/L4 required, 100+ languages incl. Japanese, voice cloning)
#@markdown - Separate 4B chat-native TTS (Qwen3-4B backbone) served by **SGLang-Omni**, which natively exposes `/v1/audio/speech`. Distinct from Higgs Audio v2.
#@markdown - **No HF_TOKEN needed**: weights ([bosonai/higgs-audio-v3-tts-4b](https://huggingface.co/bosonai/higgs-audio-v3-tts-4b)) are ungated.
#@markdown - L4 (24GB) verified (~19.9GB at load). T4 unsupported (sgl-kernel/flash-attn need sm_80+). First launch is slow (~10-12 min: download + torch.compile / CUDA-graph capture). Python 3.12 venv builds sglang-omni from source.
#@markdown - License: GitHub code is Apache-2.0, but **weights are under the Boson Higgs Audio v3 Research and Non-Commercial License** ([LICENSE](https://huggingface.co/bosonai/higgs-audio-v3-tts-4b/blob/main/LICENSE)). Personal use / short-term evaluation is permitted; hosted API, production, or revenue-generating use needs a separate commercial license. `voice="clone"` needs `HIGGS_V3_PROMPT_WAV` (optionally `HIGGS_V3_PROMPT_TEXT`); otherwise use `voice="default"`.
HIGGS_V3_HF_MODEL = "bosonai/higgs-audio-v3-tts-4b"  #@param {type:"string"}
HIGGS_V3_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
HIGGS_V3_PROMPT_WAV = ""  #@param {type:"string"}
HIGGS_V3_PROMPT_TEXT = ""  #@param {type:"string"}
HIGGS_V3_TEMPERATURE = 0.7  #@param {type:"number"}
HIGGS_V3_TOP_K = 50  #@param {type:"integer"}
HIGGS_V3_MAX_NEW_TOKENS = 2048  #@param {type:"integer"}

#@markdown ---
#@markdown dots.tts (L4 required, 24 languages incl. Japanese, voice cloning)
#@markdown - rednote-hilab's 2B fully continuous, end-to-end autoregressive TTS (Qwen2.5-1.5B backbone + flow-matching head over a 48 kHz AudioVAE). Runs in-process (no separate backend).
#@markdown - **No HF_TOKEN needed**: weights ([rednote-hilab/dots.tts-base](https://huggingface.co/rednote-hilab/dots.tts-base), ~9.5GB) are ungated. Python 3.12 venv installs torch==2.8.0.
#@markdown - Fundamentally a zero-shot cloning model: `default` = no reference (random-voice sampling; a stable single speaker is only meaningful on a fine-tuned checkpoint). Set `DOTS_TTS_PROMPT_WAV` (optionally `DOTS_TTS_PROMPT_TEXT` for continuation cloning) and use `voice="clone"` for a stable voice.
#@markdown - Checkpoints (all 2B / Apache-2.0): `rednote-hilab/dots.tts-base` (Pretrain), `rednote-hilab/dots.tts-soar` (Self-Corrective Alignment, higher SIM), `rednote-hilab/dots.tts-mf` (MeanFlow distilled, NFE=4, fastest).
#@markdown - License: code and weights are both **Apache-2.0** (commercial use OK). Misuse for impersonation/fraud/disinformation is prohibited by the upstream terms.
DOTS_TTS_HF_MODEL = "rednote-hilab/dots.tts-base"  #@param ["rednote-hilab/dots.tts-base", "rednote-hilab/dots.tts-soar", "rednote-hilab/dots.tts-mf"]
DOTS_TTS_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
DOTS_TTS_PROMPT_WAV = ""  #@param {type:"string"}
DOTS_TTS_PROMPT_TEXT = ""  #@param {type:"string"}
DOTS_TTS_LANGUAGE = "auto_detect"  #@param {type:"string"}
DOTS_TTS_NUM_STEPS = 10  #@param {type:"integer"}
DOTS_TTS_GUIDANCE_SCALE = 1.2  #@param {type:"number"}
DOTS_TTS_SPEAKER_SCALE = 1.5  #@param {type:"number"}

#@markdown ---
#@markdown LFM2.5-Audio-JP (L4 required, Japanese-only, no voice cloning)
#@markdown - Liquid AI's end-to-end speech-text model (1.5B): speech-to-speech / ASR / TTS. This JP checkpoint is Japanese-only with a single built-in voice (no reference / cloning). Runs in-process via the `liquid-audio` library; output is 24 kHz.
#@markdown - **No HF_TOKEN needed**: weights ([LiquidAI/LFM2.5-Audio-1.5B-JP](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP)) are ungated. Python 3.12 venv installs liquid-audio + torch>=2.8 (flash-attn optional, falls back to torch SDPA).
#@markdown - TTS uses sequential generation with the system prompt below. Tune length with `LFM2_AUDIO_JP_MAX_NEW_TOKENS` (counts text+audio tokens; audio is ~12.5 frames/sec).
#@markdown - License: code and weights are **LFM Open License v1.0** (commercial OK for orgs under $10M annual revenue; above that needs a separate commercial license). Audio encoder is Apache-2.0 (NVIDIA NeMo); audio codec (Mimi) is CC-BY-4.0 (Kyutai).
LFM2_AUDIO_JP_HF_MODEL = "LiquidAI/LFM2.5-Audio-1.5B-JP"  #@param {type:"string"}
LFM2_AUDIO_JP_SYSTEM_PROMPT = "Perform TTS in japanese."  #@param {type:"string"}
LFM2_AUDIO_JP_MAX_NEW_TOKENS = 1024  #@param {type:"integer"}
LFM2_AUDIO_JP_AUDIO_TEMPERATURE = 0.8  #@param {type:"number"}
LFM2_AUDIO_JP_AUDIO_TOP_K = 64  #@param {type:"integer"}

#@markdown ---
#@markdown Magpie-TTS (NVIDIA GPU required, 12 languages including Japanese)
#@markdown - Select a built-in speaker with `voice`: `aria`, `jason`, `john`, `leo`, or `sofia`. The public checkpoint has no voice cloning.
#@markdown - Magpie v2607 and NanoCodec weights use the NVIDIA Open Model License. Commercial use is permitted under its terms.
MAGPIE_TTS_LANGUAGE = "ja"  #@param ["ar", "de", "en", "es", "fr", "hi", "it", "ja", "ko", "pt", "vi", "zh"]
MAGPIE_TTS_DEFAULT_VOICE = "sofia"  #@param ["aria", "jason", "john", "leo", "sofia"]
MAGPIE_TTS_TEXT_NORMALIZATION = True  #@param {type:"boolean"}

#@markdown ---
#@markdown Ming-3.0-TTS (0.5B, CUDA GPU with BF16 support)
#@markdown - Japanese by default. Choose ja, ko, de, fr, es, zh or en. Set TEST_TEXT in the selected language. WAV only, 44.1 kHz, speed 1.0.
#@markdown - default uses no reference. For clone, set both a WAV path on Colab and its transcript. Text normalization with pynini is disabled.
#@markdown - MIT license for both the inference code and weights.
MING3_TTS_LANGUAGE_ID = "ja"  #@param ["ja", "ko", "de", "fr", "es", "zh", "en"]
MING3_TTS_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
MING3_TTS_PROMPT_WAV = ""  #@param {type:"string"}
MING3_TTS_PROMPT_TEXT = ""  #@param {type:"string"}

#@markdown ---
#@markdown Ming-omni-TTS (A100 required, ~34GB weights, Chinese/English-centric, voice cloning)
#@markdown - inclusionAI's 16.8B-A3B MoE audio LM (~3B active params) with a 12.5 Hz continuous tokenizer + DiT head. Runs in-process (no separate backend).
#@markdown - **A100 40GB required**: the 16.8B checkpoint is ~34GB in bf16 and will not fit on an L4 (24GB). Python 3.10 venv installs torch==2.6.0 + grouped_gemm (MoE kernel, built from source) + a FlashAttention wheel.
#@markdown - **No HF_TOKEN needed**: weights ([inclusionAI/Ming-omni-tts-16.8B-A3B](https://huggingface.co/inclusionAI/Ming-omni-tts-16.8B-A3B), ~34GB) are ungated.
#@markdown - `default` = the built-in voice (zero speaker-embedding, no reference). Set `MING_OMNI_TTS_PROMPT_WAV` (optionally `MING_OMNI_TTS_PROMPT_TEXT`) and use `voice="clone"` for zero-shot cloning. Output is 44.1 kHz.
#@markdown - License: code is **MIT** ([GitHub](https://github.com/inclusionAI/Ming-omni-tts)), weights are **Apache-2.0** (HF model card). Both allow commercial use. Misuse for impersonation/fraud/disinformation is prohibited by the upstream terms.
#@markdown - **Prompt-driven control**: `MING_OMNI_TTS_TASK` switches what to generate — `speech`, `music`, or `tta` (sound events); for `music`/`tta` the input text is a description. `MING_OMNI_TTS_STYLE` / `_EMOTION` / `_DIALECT` are natural-language voice design (mapped to the Chinese instruction keys 风格 / 情感 / 方言; best written in Chinese, e.g. style=`温柔自然的年轻女性声音` for a gentle female voice). All optional — empty keeps the plain `default`/`clone` behavior. They can also be overridden per request via the `task`/`style`/`emotion`/`dialect` body fields.
MING_OMNI_TTS_HF_MODEL = "inclusionAI/Ming-omni-tts-16.8B-A3B"  #@param {type:"string"}
MING_OMNI_TTS_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
MING_OMNI_TTS_PROMPT_WAV = ""  #@param {type:"string"}
MING_OMNI_TTS_PROMPT_TEXT = ""  #@param {type:"string"}
MING_OMNI_TTS_TASK = "speech"  #@param ["speech", "music", "tta"]
MING_OMNI_TTS_STYLE = ""  #@param {type:"string"}
MING_OMNI_TTS_EMOTION = ""  #@param {type:"string"}
MING_OMNI_TTS_DIALECT = ""  #@param {type:"string"}
MING_OMNI_TTS_MAX_DECODE_STEPS = 200  #@param {type:"integer"}
MING_OMNI_TTS_CFG = 2.0  #@param {type:"number"}
MING_OMNI_TTS_SIGMA = 0.25  #@param {type:"number"}
MING_OMNI_TTS_TEMPERATURE = 0.0  #@param {type:"number"}

#@markdown ---
#@markdown DramaBox (A100 required, VRAM ~24GB, English-only, voice cloning)
#@markdown - Resemble AI's directable / expressive TTS (IC-LoRA fine-tune of LTX-2.3, paralinguistic cues like laughs/sighs).
#@markdown - **License: LTX-2 Community License** (Lightricks). Non-compete clause; commercial license required for org revenue $10M+.
#@markdown - Generated audio is **always watermarked** with Resemble Perth (imperceptible, non-removable per upstream).
#@markdown - First-run downloads ~8.5GB (DramaBox) + Gemma 3 12B snapshot.
DRAMABOX_HF_MODEL = "ResembleAI/Dramabox"  #@param {type:"string"}
DRAMABOX_GEMMA_REPO = "unsloth/gemma-3-12b-it-bnb-4bit"  #@param {type:"string"}
DRAMABOX_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
DRAMABOX_DEFAULT_REF_VOICE = "female_american"  #@param ["female_american", "female_shadowheart", "male_arnie", "male_conan", "male_harvey_keitel", "male_old_movie", "male_petergriffin", "male_samuel_j"]
DRAMABOX_PROMPT_WAV = ""  #@param {type:"string"}
DRAMABOX_DTYPE = "bf16"  #@param ["bf16", "fp16"]
DRAMABOX_CFG_SCALE = 2.5  #@param {type:"number"}
DRAMABOX_STG_SCALE = 1.5  #@param {type:"number"}
DRAMABOX_DURATION_MULTIPLIER = 1.1  #@param {type:"number"}
DRAMABOX_SEED = 42  #@param {type:"integer"}
DRAMABOX_COMPILE = False  #@param {type:"boolean"}
DRAMABOX_NO_BNB_4BIT = False  #@param {type:"boolean"}

#@markdown ---
#@markdown Scenema (A100 required, 40GB VRAM, English-centric multilingual, voice cloning)
#@markdown - Zero-shot expressive voice cloning + speech generation (Scenema AI).
#@markdown - Audio model is derived from LTX-2.3 → **LTX-2 Community License** (Lightricks, same as DramaBox).
#@markdown - Uses Gemma 3 12B IT (gated): accept https://huggingface.co/google/gemma-3-12b-it and set the `HF_TOKEN` environment variable (see "Engines that need a Hugging Face token" in the README).
#@markdown - First-run downloads ~38GB (audio transformer + pipeline + Gemma 3 12B + SeedVC + BigVGAN + Whisper).
#@markdown - Pass plain text → wrapped in `<speak voice="..." gender="...">` automatically.
#@markdown   Or write the full `<speak>...<action>...</action>...</speak>` XML yourself for emotion control.
SCENEMA_DEFAULT_VOICE = "default"  #@param ["default", "warm_male", "smoky_female", "child_girl", "elderly_male", "elderly_female", "clone"]
SCENEMA_DEFAULT_GENDER = "male"  #@param ["male", "female"]
SCENEMA_PROMPT_WAV = ""  #@param {type:"string"}
SCENEMA_GEMMA_QUANTIZE = "nf4"  #@param ["nf4", ""]
SCENEMA_SEED = -1  #@param {type:"integer"}
SCENEMA_PACE = 1.5  #@param {type:"number"}
SCENEMA_NO_VALIDATE = False  #@param {type:"boolean"}
SCENEMA_MIN_MATCH_RATIO = 0.90  #@param {type:"number"}
SCENEMA_SKIP_VC = False  #@param {type:"boolean"}
SCENEMA_VC_STEPS = 25  #@param {type:"integer"}
SCENEMA_VC_CFG_RATE = 0.5  #@param {type:"number"}
SCENEMA_BACKGROUND_SFX = False  #@param {type:"boolean"}

#@markdown ---
#@markdown KittenTTS (CPU only, English, ONNX, 15M–80M params)
#@markdown - Eight preset voices and adjustable speed; native output is 24 kHz WAV.
#@markdown - Code and official v0.8 weights: Apache-2.0. No GPU or `HF_TOKEN` required.
#@markdown - Developer preview: pinning the v0.8.1 wheel because upstream APIs may change.
KITTEN_TTS_HF_MODEL = "KittenML/kitten-tts-mini-0.8"  #@param ["KittenML/kitten-tts-mini-0.8", "KittenML/kitten-tts-micro-0.8", "KittenML/kitten-tts-nano-0.8-fp32", "KittenML/kitten-tts-nano-0.8-int8"]
KITTEN_TTS_DEFAULT_VOICE = "Jasper"  #@param ["Bella", "Jasper", "Luna", "Bruno", "Rosie", "Hugo", "Kiki", "Leo"]

#@markdown ---
#@markdown KittenTTS-2-Mini (CPU, ONNX, 16 languages, 82M)
#@markdown - Apache-2.0 covers code, weights, voice packs and bundled G2P files.
#@markdown - Japanese: Yuki, Sakura, Haruka, Aoi, Haruto. Built-in voices only, no cloning.
#@markdown - Choose int8 (default) or int4. WAV only, 24 kHz, speed 0.5 to 2.0.
KITTEN_TTS2_MINI_WEIGHTS = "int8"  #@param ["int8", "int4"]
KITTEN_TTS2_MINI_DEFAULT_VOICE = "Yuki"  #@param ["Yuki", "Sakura", "Haruka", "Aoi", "Haruto", "Eleanor", "Martha", "Serena", "Iris", "Grace", "Edith", "Diana", "Otis", "Vincent", "Max", "Danny", "Lena", "Greta", "Jonas", "Felix", "Lucia", "Carmen", "Javier", "Diego", "Giulia", "Chiara", "Marco", "Luca", "Beatriz", "Camila", "Rafael", "Thiago", "Anastasia", "Natasha", "Dmitri", "Ivan", "Priya", "Ananya", "Arjun", "Vikram", "Freja", "Mads", "Rasmus", "Aino", "Helmi", "Eero", "Juho", "Ville", "Camille", "Chloe", "Manon", "Louis", "Antoine", "Julien", "Mathis", "Etienne", "Seoyeon", "Minjun", "Jihoon", "Sanne", "Fenna", "Daan", "Bram", "Joris", "Astrid", "Elsa", "Oskar", "Zawadi", "Neema", "Baraka", "Juma", "Elif", "Zeynep"]
#@markdown ---

#@markdown KittenTTS-2 (GPU recommended, 16 languages incl JP, 1.7B speech LM, voice clone)
#@markdown - 115 built-in voices; any name from `/v1/voices` can be sent as `voice`. `clone` uses the prompt wav below.
#@markdown - Leave the prompt text empty only if you accept a Whisper large-v3 download to transcribe the reference.
#@markdown - Code: Apache-2.0. Weights: Stellon Labs Community License (commercial use needs registration and ends above USD 1M revenue or funding; show "Powered by KittenML").
KITTEN_TTS2_HF_MODEL = "KittenML/kitten-tts-2"  #@param {type:"string"}
KITTEN_TTS2_WEIGHTS = "packed"  #@param ["packed", "emb4", "full"]
KITTEN_TTS2_DECODER = "default"  #@param ["default", "student_w4"]
KITTEN_TTS2_DEFAULT_VOICE = "JapaneseAnimeHeroine"  #@param ["JapaneseAnimeHeroine", "JapaneseGrandma", "JapaneseSalarymanApology", "JapaneseTrainConductor", "Bruno", "Bella", "Jasper", "Luna", "Claire", "Victoria", "clone"]
KITTEN_TTS2_PROMPT_WAV = ""  #@param {type:"string"}
KITTEN_TTS2_PROMPT_TEXT = ""  #@param {type:"string"}
KITTEN_TTS2_PRESET = "stable"  #@param ["stable", "expressive"]
KITTEN_TTS2_SEED = -1  #@param {type:"integer"}

#@markdown ---
#@markdown Serifu-TTS (Japanese, CPU, ONNX, 6 built-in voices)
#@markdown - Serifu TTS by erlidev, https://huggingface.co/erlidev/serifu-tts, CC BY-SA 4.0
#@markdown - Unmodified upstream files. Only models/decoder.onnx is MIT (Aratako). See the [licence](https://huggingface.co/erlidev/serifu-tts/blob/543ccd5c647bf3d3bd1caba38d334b9536131ab6/LICENSE).
#@markdown - Automatic readings and pitch accents. No cloning or emotion control. Non-negative seed, speed 0.5 to 2.0.
SERIFU_TTS_DEFAULT_VOICE = "Shiori"  #@param ["Shiori", "Nagi", "Koharu", "Rin", "Toya", "Gen"]
SERIFU_TTS_SEED = 0  #@param {type:"integer"}

#@markdown ---
#@markdown Supertonic (CPU OK, 31 languages incl JP/KO/EN, ONNX)
#@markdown - Code: MIT. Weights: OpenRAIL-M (commercial OK, use-based ethical restrictions).
#@markdown - Voice presets only (no voice cloning). Language is auto-detected for CJK text.
SUPERTONIC_MODEL = "supertonic-3"  #@param ["supertonic-3", "supertonic-2", "supertonic"]
SUPERTONIC_DEFAULT_VOICE = "M1"  #@param ["M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"]
SUPERTONIC_DEFAULT_LANG = "en"  #@param ["en", "ja", "ko", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu", "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi", "na"]
SUPERTONIC_TOTAL_STEPS = 5  #@param {type:"integer"}

#@markdown ---
#@markdown Sine-Wave-TTS (CPU only, Japanese electronic vocalization, MIT)
#@markdown - Converts Japanese text into deterministic beeping sine-wave tones for robots, mascots, and game characters.
#@markdown - This is **not intelligible human speech**: the words cannot be understood from the audio alone.
#@markdown - `voice` combines speaker and emotion as `speaker:emotion` (for example `chirpy:joy`).
#@markdown - No model weights or GPU required. Code: MIT; commercial use OK.
SINE_WAVE_TTS_REF = "v0.1.0"  #@param {type:"string"}
SINE_WAVE_TTS_DEFAULT_SPEAKER = "default"  #@param ["default", "chirpy", "deep", "robotic", "songful"]
SINE_WAVE_TTS_DEFAULT_EMOTION = "neutral"  #@param ["neutral", "joy", "sad", "angry", "surprise", "calm", "fear"]
SINE_WAVE_TTS_BACKEND_PORT = 5006  #@param {type:"integer"}

#@markdown ---
#@markdown Vyvo-Multilingual (GPU recommended ~2-4GB VRAM, voice cloning required)
#@markdown - Vyvo's 0.9B LLM-based TTS (Qwen3-0.6B backbone) that autoregressively emits kyutai/mimi audio tokens (32 codebooks, 24 kHz). Runs in-process via plain transformers — there is no upstream repo, the inference is the model-card snippet. Python 3.12 venv installs torch==2.9.1+cu128 / transformers==5.0.0.
#@markdown - **No HF_TOKEN needed**: all checkpoints are ungated. Pick `VYVO_HF_MODEL`:
#@markdown   - `Vyvo/Vyvo-Multilingual-v0.1` — **English + Japanese**, weights **Apache-2.0** (Japanese quality is limited).
#@markdown   - `Vyvo/Vyvo-Multilingual-EN-FT-v0.1` — **English-only** fine-tune (single expressive speaker, higher EN quality), weights **MIT**. A derivative of the multilingual base — not a newer generation.
#@markdown   - `Vyvo/Vyvo-Multilingual-JA-FT-v0.1` — **Japanese-only** fine-tune (single speaker), weights **MIT**. A derivative of the multilingual base — not a newer generation. **Note: we were not able to verify normal-quality Japanese generation with this checkpoint in our own testing; we recommend the base checkpoint for Japanese.**
#@markdown - Fundamentally a zero-shot cloning model with **no built-in speaker** (all checkpoints): every request needs a reference audio *and* its transcript. Set both `VYVO_PROMPT_WAV` and `VYVO_PROMPT_TEXT` and call with `voice="clone"` (`default` maps to the same path). Without them the wrapper returns a 4xx — same contract as GPT-SoVITS. The transcript must match the clip (upstream: transcript-free cloning collapses).
#@markdown - License: code is **Apache-2.0**; weights are **Apache-2.0** (base) / **MIT** (EN-FT, JA-FT) — all allow commercial use. The **kyutai/mimi** codec is **CC-BY-4.0** — attribution required. For voice cloning, only use reference audio you have rights to (consent of the speaker).
VYVO_HF_MODEL = "Vyvo/Vyvo-Multilingual-v0.1"  #@param ["Vyvo/Vyvo-Multilingual-v0.1", "Vyvo/Vyvo-Multilingual-EN-FT-v0.1", "Vyvo/Vyvo-Multilingual-JA-FT-v0.1"]
VYVO_MIMI_REPO = "kyutai/mimi"  #@param {type:"string"}
VYVO_PROMPT_WAV = ""  #@param {type:"string"}
VYVO_PROMPT_TEXT = ""  #@param {type:"string"}
VYVO_DEFAULT_VOICE = "clone"  #@param ["clone", "default"]
VYVO_TEMPERATURE = 0.7  #@param {type:"number"}
VYVO_TOP_P = 0.9  #@param {type:"number"}
VYVO_REPETITION_PENALTY = 1.1  #@param {type:"number"}
VYVO_MAX_NEW_TOKENS = 9600  #@param {type:"integer"}
VYVO_MIN_NEW_TOKENS = 960  #@param {type:"integer"}

#@markdown ---
#@markdown speech.cpp (Qwen3-TTS / Irodori-TTS GGUF, one C++ executable, Vulkan or CPU)
#@markdown - [nyosegawa/speech.cpp](https://github.com/nyosegawa/speech.cpp) serves GGUF ports of Qwen3-TTS and Irodori-TTS v4.1 over OpenAI's `/v1/audio/speech` from a single prebuilt binary — no Python, PyTorch or CUDA install. On a GPU runtime the wrapper installs `libvulkan1` and registers NVIDIA's Vulkan ICD so the Vulkan build runs on the GPU; otherwise it uses the CPU build.
#@markdown - `SPEECH_CPP_MODEL`: `qwen3-tts-0.6b` (1.21 GB) / `qwen3-tts-1.7b` (2.29 GB) speak 10 languages with nine named speakers (`default` = `SPEECH_CPP_QWEN3_SPEAKER`; no cloning; only 1.7B takes `instructions`). `irodori-tts-mf` (fast, 4 steps) / `irodori-tts` (40 steps unless `SPEECH_CPP_STEPS`) speak Japanese: `default` lets the model pick a voice, steered by `instructions` (VoiceDesign) such as `SPEECH_CPP_INSTRUCTIONS`; set `SPEECH_CPP_PROMPT_WAV` and use `voice="clone"` for a reference voice.
#@markdown - **The speech.cpp port of Irodori-TTS does not apply the SilentCipher watermark** (unlike the Irodori-TTS engines above). Only clone voices with the speaker's consent; no deepfakes or misinformation (Irodori-TTS model card).
#@markdown - License: speech.cpp code MIT. Weights: Qwen3-TTS Apache-2.0; Irodori-TTS v4.1-Small / Small-MF and the Semantic-DACVAE codec MIT (with the model card's ethical restrictions).
SPEECH_CPP_VERSION = "0.8.6"  #@param {type:"string"}
SPEECH_CPP_MODEL = "qwen3-tts-0.6b"  #@param ["qwen3-tts-0.6b", "qwen3-tts-1.7b", "irodori-tts-mf", "irodori-tts"]
SPEECH_CPP_DEFAULT_VOICE = "default"  #@param ["default", "clone", "aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian"]
SPEECH_CPP_QWEN3_SPEAKER = "ono_anna"  #@param ["aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian"]
SPEECH_CPP_PROMPT_WAV = ""  #@param {type:"string"}
SPEECH_CPP_INSTRUCTIONS = ""  #@param {type:"string"}
SPEECH_CPP_LANGUAGE = "ja"  #@param {type:"string"}
SPEECH_CPP_STEPS = 0  #@param {type:"integer"}
SPEECH_CPP_DEVICE = "auto"  #@param ["auto", "gpu", "cpu"]
SPEECH_CPP_USE_VULKAN = True  #@param {type:"boolean"}

#@markdown ---
#@markdown Drama-3-Japanese-v2 (Japanese, L4 GPU)
#@markdown - Built with Fish Audio. Fish Audio Community License 1.0. Keep the URL private. Offering a Hosted Service to third parties requires a separate written license.
#@markdown - First launch builds patched speech.cpp with CUDA. Upstream VRAM: PRQ2_G16 16.05 GiB, PRQ3_G16 20.40 GiB (little headroom on L4).
#@markdown - For clone, set a local WAV and its transcript and leave the voice caption blank. Style works with either voice. No brackets or line breaks in captions.
#@markdown - 500 characters including captions. MAX_SECONDS applies per chunk (1–90). Use TEST_SPEED = 1.0.
DRAMA3_V2_MODEL = "PRQ2_G16"  #@param ["PRQ2_G16", "PRQ3_G16"]
DRAMA3_V2_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
DRAMA3_V2_PROMPT_WAV = ""  #@param {type:"string"}
DRAMA3_V2_PROMPT_TEXT = ""  #@param {type:"string"}
DRAMA3_V2_VOICE_CAPTION = ""  #@param {type:"string"}
DRAMA3_V2_STYLE_CAPTION = ""  #@param {type:"string"}
DRAMA3_V2_TEMPERATURE = 0.7  #@param {type:"number"}
DRAMA3_V2_TOP_P = 0.7  #@param {type:"number"}
DRAMA3_V2_TOP_K = 30  #@param {type:"integer"}
DRAMA3_V2_MAX_SECONDS = 30  #@param {type:"integer"}

#@markdown ---
#@markdown drama3-small (Fish Audio Drama 3 derivative GGUF on audio.cpp, Japanese / English, L4 GPU required)
#@markdown - [pentacoxian-dev/drama3-small-GGUF](https://huggingface.co/pentacoxian-dev/drama3-small-GGUF) is a pruned, IQ3_XXS-quantized derivative of [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) (about 10.5 GB). It runs on [audio.cpp](https://github.com/JarodMica/audio.cpp) at a pinned commit plus the patch from the model repo; the first launch builds audio.cpp with CUDA, which takes a while. VRAM about 11 GB for short lines, 13-15 GB for 30-40 s outputs.
#@markdown - `default` uses no reference voice; steer delivery with English directions in square brackets such as `[softly, whispering]`, inline tags such as `[laughs]`, or `DRAMA3_INSTRUCTIONS` (prepended as a direction). Set `DRAMA3_PROMPT_WAV` (10-30 s) and its transcript `DRAMA3_PROMPT_TEXT` (required) for `voice="clone"`.
#@markdown - License: audio.cpp code Apache-2.0. Weights: **Fish Audio Community License v1.0** (free for research / non-commercial use; limited commercial use under USD 500k annual revenue; offering a Hosted Service to third parties needs a separate license from Fish Audio, so keep the public URL to yourself). Do not imitate an identifiable person's voice without consent or remove watermarks / provenance signals. Built with Fish Audio.
#@markdown - `DRAMA3_MODEL = "japanese"` swaps in [StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf](https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf) (the audio.cpp-layout IQ3_XXS GGUF of [Aratako/Drama-3-Japanese](https://huggingface.co/Aratako/Drama-3-Japanese), a Japanese fine-tune of Drama 3; about 10 GB, Japanese only, same license). The audio.cpp build is shared, so switching only downloads the other GGUF.
DRAMA3_MODEL = "small"  #@param ["small", "japanese"]
DRAMA3_DEFAULT_VOICE = "default"  #@param ["default", "clone"]
DRAMA3_PROMPT_WAV = ""  #@param {type:"string"}
DRAMA3_PROMPT_TEXT = ""  #@param {type:"string"}
DRAMA3_INSTRUCTIONS = ""  #@param {type:"string"}
DRAMA3_TEMPERATURE = 0.7  #@param {type:"number"}
DRAMA3_TOP_P = 0.7  #@param {type:"number"}
DRAMA3_TOP_K = 30  #@param {type:"integer"}
DRAMA3_MAX_TOKENS = 1024  #@param {type:"integer"}
DRAMA3_MAX_PAUSE_FRAMES = 10  #@param {type:"integer"}

#@markdown ---
#@markdown ACE-Music-V1-Flash (text-to-music, not TTS; songs in 30 languages or instrumental, L4 GPU)
#@markdown - [ACE Music](https://acemusic.ai) v1 Flash generates 48 kHz stereo songs. `input` (and `TEST_TEXT`) is a **description of the song** such as `Upbeat J-pop, bright female vocal, 128 BPM`, not text to read aloud. Put the words to sing in `ACE_MUSIC_LYRICS` with section tags (type `\n` for a line break: `[Verse]\n...`); empty means instrumental.
#@markdown - An L4 takes roughly as long as the song lasts (about 36 s for 30 s, 59-73 s for 60 s, 119 s for 120 s), and the public URL drops requests after about 100 s, so `ACE_MUSIC_MAX_DURATION` defaults to 60. First launch downloads about 10 GB; warm-up takes 4-5 minutes on a fresh runtime and about 80 s on a relaunch. About 15 GB VRAM on an L4.
#@markdown - `ACE_MUSIC_ABC` writes an ABC-notation score first (upstream default; turning it off is faster). Fetch it from `/v1/audio/scores/{song_id}` (`x-ace-music-song-id` response header), edit it, and send it back as `score`. Request `response_format: "mp3"` through the public URL; songs are large as WAV.
#@markdown - License: code Apache-2.0. Weights: **ACE Music v1 Flash Community License** (commercial use free up to USD 500k annual revenue). **Offering music generation to others as a service or API needs a separate license whatever your revenue, so keep the public URL to yourself.** Do not imitate a real singer's voice without consent.
ACE_MUSIC_LYRICS = ""  #@param {type:"string"}
ACE_MUSIC_DURATION = 30  #@param {type:"number"}
ACE_MUSIC_MAX_DURATION = 60  #@param {type:"number"}
ACE_MUSIC_ABC = True  #@param {type:"boolean"}
ACE_MUSIC_PRECISION = "auto"  #@param ["auto", "bf16", "int8", "int4", "fp8"]

import shlex
import subprocess
from pathlib import Path


def run(cmd, *, cwd=None, env=None):
    print("$", shlex.join(cmd))
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
    ret = proc.wait()
    if ret != 0:
        raise subprocess.CalledProcessError(ret, cmd)


def ensure_repo(repo_url: str, repo_ref: str, workdir: Path):
    if not workdir.exists():
        run(["git", "clone", repo_url, str(workdir)])
    else:
        print(f"reuse: {workdir}")

    run(["git", "fetch", "--all", "--tags", "--prune"], cwd=str(workdir))
    run(["git", "checkout", repo_ref], cwd=str(workdir))

    if repo_ref in {"main", "master"}:
        run(["git", "pull", "--ff-only", "origin", repo_ref], cwd=str(workdir))


def build_bootstrap_command(workdir: Path) -> list[str]:
    cmd = [
        "python",
        "colab/bootstrap.py",
        "--engine",
        ENGINE,
        "--root-dir",
        "/content/openai-compatible-local-tts",
        "--test-text",
        TEST_TEXT,
        "--test-speed",
        str(TEST_SPEED),
        "--test-voice",
        TEST_VOICE,
        "--openai-model-id",
        OPENAI_MODEL_ID,
        "--audio8-hf-model",
        AUDIO8_HF_MODEL,
        "--audio8-prompt-wav",
        AUDIO8_PROMPT_WAV,
        "--audio8-prompt-text",
        AUDIO8_PROMPT_TEXT,
        "--audio8-default-voice",
        AUDIO8_DEFAULT_VOICE,
        "--audio8-device",
        AUDIO8_DEVICE,
        "--audio8-dtype",
        AUDIO8_DTYPE,
        "--audio8-max-new-tokens",
        str(AUDIO8_MAX_NEW_TOKENS),
        "--audio8-temperature",
        str(AUDIO8_TEMPERATURE),
        "--audio8-top-p",
        str(AUDIO8_TOP_P),
        "--audio8-top-k",
        str(AUDIO8_TOP_K),
        "--breeze-tts2-hf-model",
        BREEZE_TTS2_HF_MODEL,
        "--breeze-tts2-prompt-wav",
        BREEZE_TTS2_PROMPT_WAV,
        "--breeze-tts2-prompt-text",
        BREEZE_TTS2_PROMPT_TEXT,
        "--breeze-tts2-default-voice",
        BREEZE_TTS2_DEFAULT_VOICE,
        "--breeze-tts2-default-instructions",
        BREEZE_TTS2_DEFAULT_INSTRUCTIONS,
        "--breeze-tts2-seed",
        str(BREEZE_TTS2_SEED),
        "--breeze-tts2-instruction-cfg-scale",
        str(BREEZE_TTS2_INSTRUCTION_CFG_SCALE),
        "--breeze-tts2-backend-port",
        str(BREEZE_TTS2_BACKEND_PORT),
        "--zerotts-hf-model",
        ZEROTTS_HF_MODEL,
        "--zerotts-default-voice",
        ZEROTTS_DEFAULT_VOICE,
        "--zerotts-cfg-scale",
        str(ZEROTTS_CFG_SCALE),
        "--zerotts-audio-temperature",
        str(ZEROTTS_AUDIO_TEMPERATURE),
        "--zerotts-audio-topk",
        str(ZEROTTS_AUDIO_TOPK),
        "--zerotts-audio-topp",
        str(ZEROTTS_AUDIO_TOPP),
        "--zerotts-audio-repetition-penalty",
        str(ZEROTTS_AUDIO_REPETITION_PENALTY),
        "--f5tts-model",
        F5TTS_MODEL,
        "--f5tts-ckpt-file",
        F5TTS_CKPT_FILE,
        "--f5tts-vocab-file",
        F5TTS_VOCAB_FILE,
        "--fish-speech-model",
        FISH_SPEECH_MODEL,
        "--irodori-hf-checkpoint",
        IRODORI_HF_CHECKPOINT,
        "--irodori-codec-repo",
        IRODORI_CODEC_REPO,
        "--irodori-model-precision",
        IRODORI_MODEL_PRECISION,
        "--irodori-codec-precision",
        IRODORI_CODEC_PRECISION,
        "--irodori-prompt-wav",
        IRODORI_PROMPT_WAV,
        "--irodori-default-voice",
        IRODORI_DEFAULT_VOICE,
        "--irodori-large-hf-checkpoint",
        IRODORI_LARGE_HF_CHECKPOINT,
        "--irodori-large-codec-repo",
        IRODORI_LARGE_CODEC_REPO,
        "--irodori-large-model-precision",
        IRODORI_LARGE_MODEL_PRECISION,
        "--irodori-large-codec-precision",
        IRODORI_LARGE_CODEC_PRECISION,
        "--irodori-large-prompt-wav",
        IRODORI_LARGE_PROMPT_WAV,
        "--irodori-large-default-voice",
        IRODORI_LARGE_DEFAULT_VOICE,
        "--irodori-large-default-instructions",
        IRODORI_LARGE_DEFAULT_INSTRUCTIONS,
        "--irodori-mf-hf-checkpoint",
        IRODORI_MF_HF_CHECKPOINT,
        "--irodori-mf-codec-repo",
        IRODORI_MF_CODEC_REPO,
        "--irodori-mf-model-precision",
        IRODORI_MF_MODEL_PRECISION,
        "--irodori-mf-codec-precision",
        IRODORI_MF_CODEC_PRECISION,
        "--irodori-mf-prompt-wav",
        IRODORI_MF_PROMPT_WAV,
        "--irodori-mf-default-voice",
        IRODORI_MF_DEFAULT_VOICE,
        "--irodori-v5-hf-checkpoint",
        IRODORI_V5_HF_CHECKPOINT,
        "--irodori-v5-codec-repo",
        IRODORI_V5_CODEC_REPO,
        "--irodori-v5-model-precision",
        IRODORI_V5_MODEL_PRECISION,
        "--irodori-v5-codec-precision",
        IRODORI_V5_CODEC_PRECISION,
        "--irodori-v5-num-steps",
        str(IRODORI_V5_NUM_STEPS),
        "--irodori-v5-prompt-wav",
        IRODORI_V5_PROMPT_WAV,
        "--irodori-v5-default-voice",
        IRODORI_V5_DEFAULT_VOICE,
        "--irodori-v5-voice-caption",
        IRODORI_V5_VOICE_CAPTION,
        "--irodori-v5-default-instructions",
        IRODORI_V5_DEFAULT_INSTRUCTIONS,
        "--irodori-v5-pdd-hf-checkpoint",
        IRODORI_V5_PDD_HF_CHECKPOINT,
        "--irodori-v5-pdd-codec-repo",
        IRODORI_V5_PDD_CODEC_REPO,
        "--irodori-v5-pdd-model-precision",
        IRODORI_V5_PDD_MODEL_PRECISION,
        "--irodori-v5-pdd-codec-precision",
        IRODORI_V5_PDD_CODEC_PRECISION,
        "--irodori-v5-pdd-decoder",
        IRODORI_V5_PDD_DECODER,
        "--irodori-v5-pdd-prompt-wav",
        IRODORI_V5_PDD_PROMPT_WAV,
        "--irodori-v5-pdd-default-voice",
        IRODORI_V5_PDD_DEFAULT_VOICE,
        "--irodori-v5-pdd-voice-caption",
        IRODORI_V5_PDD_VOICE_CAPTION,
        "--irodori-v5-pdd-default-instructions",
        IRODORI_V5_PDD_DEFAULT_INSTRUCTIONS,
        "--irodori-anime-hf-checkpoint",
        IRODORI_ANIME_HF_CHECKPOINT,
        "--irodori-anime-codec-repo",
        IRODORI_ANIME_CODEC_REPO,
        "--irodori-anime-model-precision",
        IRODORI_ANIME_MODEL_PRECISION,
        "--irodori-anime-codec-precision",
        IRODORI_ANIME_CODEC_PRECISION,
        "--irodori-lite-hf-checkpoint",
        IRODORI_LITE_HF_CHECKPOINT,
        "--irodori-lite-checkpoint-file",
        IRODORI_LITE_CHECKPOINT_FILE,
        "--irodori-lite-codec-repo",
        IRODORI_LITE_CODEC_REPO,
        "--kokoro-default-voice",
        KOKORO_DEFAULT_VOICE,
        "--kokoro-default-lang-code",
        KOKORO_DEFAULT_LANG_CODE,
        "--kokoro-onnx-hf-model",
        KOKORO_ONNX_HF_MODEL,
        "--kokoro-onnx-default-voice",
        KOKORO_ONNX_DEFAULT_VOICE,
        "--kokoro-onnx-default-lang-code",
        KOKORO_ONNX_DEFAULT_LANG_CODE,
        "--kokoro-onnx-provider",
        KOKORO_ONNX_PROVIDER,
        "--kyutai-hf-repo",
        KYUTAI_HF_REPO,
        "--kyutai-voice-repo",
        KYUTAI_VOICE_REPO,
        "--kyutai-voice",
        KYUTAI_VOICE,
        "--kyutai-prompt-wav",
        KYUTAI_PROMPT_WAV,
        "--kyutai-default-voice",
        KYUTAI_DEFAULT_VOICE,
        "--pokka-variant",
        POKKA_VARIANT,
        "--pokka-language",
        POKKA_LANGUAGE,
        "--pokka-default-voice",
        POKKA_DEFAULT_VOICE,
        "--pokka-prompt-wav",
        POKKA_PROMPT_WAV,
        "--pocket-language",
        POCKET_LANGUAGE,
        "--pocket-default-speaker",
        POCKET_DEFAULT_SPEAKER,
        "--pocket-prompt-wav",
        POCKET_PROMPT_WAV,
        "--pocket-default-voice",
        POCKET_DEFAULT_VOICE,
        "--phonon-temperature",
        str(PHONON_TEMPERATURE),
        "--awa-tts-voice-model",
        AWA_TTS_VOICE_MODEL,
        "--awa-tts-g2p-model",
        AWA_TTS_G2P_MODEL,
        "--chibi-tts-model",
        CHIBI_TTS_MODEL,
        "--chibi-tts-default-voice",
        CHIBI_TTS_DEFAULT_VOICE,
        "--tsubu-tts-pitch",
        str(TSUBU_TTS_PITCH),
        "--kome-tts-default-voice",
        KOME_TTS_DEFAULT_VOICE,
        "--mame-tts-default-voice",
        MAME_TTS_DEFAULT_VOICE,
        "--tiny-voca-default-voice",
        TINY_VOCA_DEFAULT_VOICE,
        "--melo-language",
        MELO_LANGUAGE,
        "--melo-default-voice",
        MELO_DEFAULT_VOICE,
        "--style-bert-model-repo",
        STYLE_BERT_MODEL_REPO,
        "--style-bert-model-subdir",
        STYLE_BERT_MODEL_SUBDIR,
        "--style-bert-model-name",
        STYLE_BERT_MODEL_NAME,
        "--style-bert-speaker-id",
        str(STYLE_BERT_SPEAKER_ID),
        "--style-bert-style",
        STYLE_BERT_STYLE,
        "--piper-voice",
        PIPER_VOICE,
        "--piper-speaker-id",
        str(PIPER_SPEAKER_ID),
        "--piper-plus-model",
        PIPER_PLUS_MODEL,
        "--longtail-tts-seed",
        str(LONGTAIL_TTS_SEED),
        "--longtail-tts-max-new-tokens",
        str(LONGTAIL_TTS_MAX_NEW_TOKENS),
        "--qwen3-hf-model",
        QWEN3_HF_MODEL,
        "--qwen3-language",
        QWEN3_LANGUAGE,
        "--qwen3-default-speaker",
        QWEN3_DEFAULT_SPEAKER,
        "--voxtream3-language",
        VOXTREAM3_LANGUAGE,
        "--voxtream3-default-voice",
        VOXTREAM3_DEFAULT_VOICE,
        "--voxtream3-prompt-wav",
        VOXTREAM3_PROMPT_WAV,
        "--voxcpm-hf-model",
        VOXCPM_HF_MODEL,
        "--voxcpm-cfg-value",
        str(VOXCPM_CFG_VALUE),
        "--voxcpm-inference-timesteps",
        str(VOXCPM_INFERENCE_TIMESTEPS),
        "--moss-tts-nano-hf-model",
        MOSS_TTS_NANO_HF_MODEL,
        "--moss-tts-nano-mode",
        MOSS_TTS_NANO_MODE,
        "--moss-tts-v1-5-hf-model",
        MOSS_TTS_V1_5_HF_MODEL,
        "--moss-tts-v1-5-language",
        MOSS_TTS_V1_5_LANGUAGE,
        "--moss-tts-v1-5-prompt-wav",
        MOSS_TTS_V1_5_PROMPT_WAV,
        "--moss-tts-v1-5-default-voice",
        MOSS_TTS_V1_5_DEFAULT_VOICE,
        "--moss-tts-v1-5-attn-impl",
        MOSS_TTS_V1_5_ATTN_IMPL,
        "--moss-tts-v1-5-max-new-tokens",
        str(MOSS_TTS_V1_5_MAX_NEW_TOKENS),
        "--moss-local-v1-5-hf-model",
        MOSS_LOCAL_V1_5_HF_MODEL,
        "--moss-local-v1-5-language",
        MOSS_LOCAL_V1_5_LANGUAGE,
        "--moss-local-v1-5-prompt-wav",
        MOSS_LOCAL_V1_5_PROMPT_WAV,
        "--moss-local-v1-5-default-voice",
        MOSS_LOCAL_V1_5_DEFAULT_VOICE,
        "--moss-local-v1-5-attn-impl",
        MOSS_LOCAL_V1_5_ATTN_IMPL,
        "--moss-local-v1-5-max-new-tokens",
        str(MOSS_LOCAL_V1_5_MAX_NEW_TOKENS),
        "--neutts-mini-language",
        NEUTTS_MINI_LANGUAGE,
        "--neutts-mini-default-voice",
        NEUTTS_MINI_DEFAULT_VOICE,
        "--neutts-mini-prompt-wav",
        NEUTTS_MINI_PROMPT_WAV,
        "--neutts-mini-prompt-text",
        NEUTTS_MINI_PROMPT_TEXT,
        "--neutts-backbone-repo",
        NEUTTS_BACKBONE_REPO,
        "--neutts-codec-repo",
        NEUTTS_CODEC_REPO,
        "--neutts-default-voice",
        NEUTTS_DEFAULT_VOICE,
        "--sarashina-hf-model",
        SARASHINA_HF_MODEL,
        "--sarashina-prompt-wav",
        SARASHINA_PROMPT_WAV,
        "--sarashina-prompt-text",
        SARASHINA_PROMPT_TEXT,
        "--sarashina-default-voice",
        SARASHINA_DEFAULT_VOICE,
        "--chatterbox-language",
        CHATTERBOX_LANGUAGE,
        "--chatterbox-t3-model",
        CHATTERBOX_T3_MODEL,
        "--chatterbox-prompt-wav",
        CHATTERBOX_PROMPT_WAV,
        "--chatterbox-default-voice",
        CHATTERBOX_DEFAULT_VOICE,
        "--zonos-hf-model",
        ZONOS_HF_MODEL,
        "--zonos-language",
        ZONOS_LANGUAGE,
        "--zonos-prompt-wav",
        ZONOS_PROMPT_WAV,
        "--zonos-default-voice",
        ZONOS_DEFAULT_VOICE,
        "--zonos2-hf-model",
        ZONOS2_HF_MODEL,
        "--zonos2-language",
        ZONOS2_LANGUAGE,
        "--zonos2-prompt-wav",
        ZONOS2_PROMPT_WAV,
        "--zonos2-default-voice",
        ZONOS2_DEFAULT_VOICE,
        "--zonos2-default-ref",
        ZONOS2_DEFAULT_REF,
        "--zonos2-seed",
        str(ZONOS2_SEED),
        "--zonos3-mini-language",
        ZONOS3_MINI_LANGUAGE,
        "--zonos3-mini-prompt-wav",
        ZONOS3_MINI_PROMPT_WAV,
        "--zonos3-mini-default-voice",
        ZONOS3_MINI_DEFAULT_VOICE,
        "--zonos3-mini-speaking-rate",
        str(ZONOS3_MINI_SPEAKING_RATE),
        "--zonos3-mini-speaker-cfg-scale",
        str(ZONOS3_MINI_SPEAKER_CFG_SCALE),
        "--outetts-model-size",
        OUTETTS_MODEL_SIZE,
        "--outetts-backend",
        OUTETTS_BACKEND,
        "--outetts-default-speaker",
        OUTETTS_DEFAULT_SPEAKER,
        "--outetts-prompt-wav",
        OUTETTS_PROMPT_WAV,
        "--outetts-prompt-text",
        OUTETTS_PROMPT_TEXT,
        "--outetts-default-voice",
        OUTETTS_DEFAULT_VOICE,
        "--dia-hf-model",
        DIA_HF_MODEL,
        "--dia-compute-dtype",
        DIA_COMPUTE_DTYPE,
        "--dia-prompt-wav",
        DIA_PROMPT_WAV,
        "--dia-prompt-text",
        DIA_PROMPT_TEXT,
        "--dia-default-voice",
        DIA_DEFAULT_VOICE,
        "--openvoice-language",
        OPENVOICE_LANGUAGE,
        "--openvoice-prompt-wav",
        OPENVOICE_PROMPT_WAV,
        "--openvoice-default-voice",
        OPENVOICE_DEFAULT_VOICE,
        "--cosyvoice-hf-model",
        COSYVOICE_HF_MODEL,
        "--cosyvoice-prompt-wav",
        COSYVOICE_PROMPT_WAV,
        "--cosyvoice-prompt-text",
        COSYVOICE_PROMPT_TEXT,
        "--cosyvoice-default-voice",
        COSYVOICE_DEFAULT_VOICE,
        "--cosyvoice3-hf-model",
        COSYVOICE3_HF_MODEL,
        "--cosyvoice3-prompt-wav",
        COSYVOICE3_PROMPT_WAV,
        "--cosyvoice3-prompt-text",
        COSYVOICE3_PROMPT_TEXT,
        "--cosyvoice3-instruct",
        COSYVOICE3_INSTRUCT,
        "--cosyvoice3-default-voice",
        COSYVOICE3_DEFAULT_VOICE,
        "--spark-hf-model",
        SPARK_HF_MODEL,
        "--spark-default-voice",
        SPARK_DEFAULT_VOICE,
        "--spark-default-gender",
        SPARK_DEFAULT_GENDER,
        "--spark-default-pitch",
        SPARK_DEFAULT_PITCH,
        "--spark-default-speed",
        SPARK_DEFAULT_SPEED,
        "--spark-prompt-wav",
        SPARK_PROMPT_WAV,
        "--spark-prompt-text",
        SPARK_PROMPT_TEXT,
        "--orpheus-hf-model",
        ORPHEUS_HF_MODEL,
        "--orpheus-default-voice",
        ORPHEUS_DEFAULT_VOICE,
        "--orpheus-max-model-len",
        str(ORPHEUS_MAX_MODEL_LEN),
        "--vibevoice-hf-model",
        VIBEVOICE_HF_MODEL,
        "--vibevoice-default-speaker",
        VIBEVOICE_DEFAULT_SPEAKER,
        "--vibevoice-ddpm-steps",
        str(VIBEVOICE_DDPM_STEPS),
        "--vibevoice-cfg-scale",
        str(VIBEVOICE_CFG_SCALE),
        "--omnivoice-hf-model",
        OMNIVOICE_HF_MODEL,
        "--omnivoice-language",
        OMNIVOICE_LANGUAGE,
        "--omnivoice-default-voice",
        OMNIVOICE_DEFAULT_VOICE,
        "--omnivoice-prompt-wav",
        OMNIVOICE_PROMPT_WAV,
        "--omnivoice-prompt-text",
        OMNIVOICE_PROMPT_TEXT,
        "--omnivoice-instruct",
        OMNIVOICE_INSTRUCT,
        "--omnivoice-num-steps",
        str(OMNIVOICE_NUM_STEPS),
        "--omnivoice-guidance-scale",
        str(OMNIVOICE_GUIDANCE_SCALE),
        "--fireredtts2-hf-model",
        FIREREDTTS2_HF_MODEL,
        "--fireredtts2-generation-mode",
        FIREREDTTS2_GENERATION_MODE,
        "--fireredtts2-default-voice",
        FIREREDTTS2_DEFAULT_VOICE,
        "--fireredtts2-prompt-wav",
        FIREREDTTS2_PROMPT_WAV,
        "--fireredtts2-prompt-text",
        FIREREDTTS2_PROMPT_TEXT,
        "--fireredtts2-temperature",
        str(FIREREDTTS2_TEMPERATURE),
        "--fireredtts2-topk",
        str(FIREREDTTS2_TOPK),
        "--indextts2-hf-model",
        INDEXTTS2_HF_MODEL,
        "--indextts2-default-voice",
        INDEXTTS2_DEFAULT_VOICE,
        "--indextts2-prompt-wav",
        INDEXTTS2_PROMPT_WAV,
        "--indextts2-emotion-wav",
        INDEXTTS2_EMOTION_WAV,
        "--indextts2-emotion-text",
        INDEXTTS2_EMOTION_TEXT,
        "--indextts2-emotion-vector",
        INDEXTTS2_EMOTION_VECTOR,
        "--indextts2-emotion-alpha",
        str(INDEXTTS2_EMOTION_ALPHA),
        "--indextts25-language",
        INDEXTTS25_LANGUAGE,
        "--indextts25-default-voice",
        INDEXTTS25_DEFAULT_VOICE,
        "--indextts25-prompt-wav",
        INDEXTTS25_PROMPT_WAV,
        "--bark-default-voice",
        BARK_DEFAULT_VOICE,
        "--chattts-default-voice",
        CHATTTS_DEFAULT_VOICE,
        "--chattts-seed",
        str(CHATTTS_SEED),
        "--chattts-temperature",
        str(CHATTTS_TEMPERATURE),
        "--csm-hf-model",
        CSM_HF_MODEL,
        "--csm-llama-model",
        CSM_LLAMA_MODEL,
        "--csm-default-voice",
        CSM_DEFAULT_VOICE,
        "--csm-default-speaker",
        str(CSM_DEFAULT_SPEAKER),
        "--csm-max-audio-length-ms",
        str(CSM_MAX_AUDIO_LENGTH_MS),
        "--csm-temperature",
        str(CSM_TEMPERATURE),
        "--misotts-hf-model",
        MISOTTS_HF_MODEL,
        "--misotts-default-voice",
        MISOTTS_DEFAULT_VOICE,
        "--misotts-default-speaker",
        str(MISOTTS_DEFAULT_SPEAKER),
        "--misotts-prompt-wav",
        MISOTTS_PROMPT_WAV,
        "--misotts-prompt-text",
        MISOTTS_PROMPT_TEXT,
        "--misotts-max-audio-length-ms",
        str(MISOTTS_MAX_AUDIO_LENGTH_MS),
        "--misotts-temperature",
        str(MISOTTS_TEMPERATURE),
        "--misotts-topk",
        str(MISOTTS_TOPK),
        "--misotts-tokenizer-repo",
        MISOTTS_TOKENIZER_REPO,
        "--miotts-gguf-repo",
        MIOTTS_GGUF_REPO,
        "--miotts-gguf-file",
        MIOTTS_GGUF_FILE,
        "--miotts-codec-model",
        MIOTTS_CODEC_MODEL,
        "--miotts-llama-cuda",
        MIOTTS_LLAMA_CUDA,
        "--miotts-n-ctx",
        str(MIOTTS_N_CTX),
        "--miotts-default-preset",
        MIOTTS_DEFAULT_PRESET,
        "--miotts-default-voice",
        MIOTTS_DEFAULT_VOICE,
        "--miotts-prompt-wav",
        MIOTTS_PROMPT_WAV,
        "--miotts-temperature",
        str(MIOTTS_TEMPERATURE),
        "--miotts-top-p",
        str(MIOTTS_TOP_P),
        "--miotts-repetition-penalty",
        str(MIOTTS_REPETITION_PENALTY),
        "--miotts-max-tokens",
        str(MIOTTS_MAX_TOKENS),
        "--styletts2-default-voice",
        STYLETTS2_DEFAULT_VOICE,
        "--styletts2-prompt-wav",
        STYLETTS2_PROMPT_WAV,
        "--styletts2-alpha",
        str(STYLETTS2_ALPHA),
        "--styletts2-beta",
        str(STYLETTS2_BETA),
        "--styletts2-diffusion-steps",
        str(STYLETTS2_DIFFUSION_STEPS),
        "--styletts2-embedding-scale",
        str(STYLETTS2_EMBEDDING_SCALE),
        "--maskgct-default-voice",
        MASKGCT_DEFAULT_VOICE,
        "--maskgct-prompt-wav",
        MASKGCT_PROMPT_WAV,
        "--maskgct-prompt-text",
        MASKGCT_PROMPT_TEXT,
        "--maskgct-prompt-lang",
        MASKGCT_PROMPT_LANG,
        "--maskgct-target-lang",
        MASKGCT_TARGET_LANG,
        "--gpt-sovits-version",
        GPT_SOVITS_VERSION,
        "--gpt-sovits-default-voice",
        GPT_SOVITS_DEFAULT_VOICE,
        "--gpt-sovits-prompt-wav",
        GPT_SOVITS_PROMPT_WAV,
        "--gpt-sovits-prompt-text",
        GPT_SOVITS_PROMPT_TEXT,
        "--gpt-sovits-prompt-lang",
        GPT_SOVITS_PROMPT_LANG,
        "--gpt-sovits-target-lang",
        GPT_SOVITS_TARGET_LANG,
        "--higgs-hf-model",
        HIGGS_HF_MODEL,
        "--higgs-hf-tokenizer",
        HIGGS_HF_TOKENIZER,
        "--higgs-default-voice",
        HIGGS_DEFAULT_VOICE,
        "--higgs-default-ref-voice",
        HIGGS_DEFAULT_REF_VOICE,
        "--higgs-prompt-wav",
        HIGGS_PROMPT_WAV,
        "--higgs-prompt-text",
        HIGGS_PROMPT_TEXT,
        "--higgs-max-new-tokens",
        str(HIGGS_MAX_NEW_TOKENS),
        "--higgs-temperature",
        str(HIGGS_TEMPERATURE),
        "--higgs-v3-hf-model",
        HIGGS_V3_HF_MODEL,
        "--higgs-v3-default-voice",
        HIGGS_V3_DEFAULT_VOICE,
        "--higgs-v3-prompt-wav",
        HIGGS_V3_PROMPT_WAV,
        "--higgs-v3-prompt-text",
        HIGGS_V3_PROMPT_TEXT,
        "--higgs-v3-temperature",
        str(HIGGS_V3_TEMPERATURE),
        "--higgs-v3-top-k",
        str(HIGGS_V3_TOP_K),
        "--higgs-v3-max-new-tokens",
        str(HIGGS_V3_MAX_NEW_TOKENS),
        "--dots-tts-hf-model",
        DOTS_TTS_HF_MODEL,
        "--dots-tts-default-voice",
        DOTS_TTS_DEFAULT_VOICE,
        "--dots-tts-prompt-wav",
        DOTS_TTS_PROMPT_WAV,
        "--dots-tts-prompt-text",
        DOTS_TTS_PROMPT_TEXT,
        "--dots-tts-language",
        DOTS_TTS_LANGUAGE,
        "--dots-tts-num-steps",
        str(DOTS_TTS_NUM_STEPS),
        "--dots-tts-guidance-scale",
        str(DOTS_TTS_GUIDANCE_SCALE),
        "--dots-tts-speaker-scale",
        str(DOTS_TTS_SPEAKER_SCALE),
        "--lfm2-audio-jp-hf-model",
        LFM2_AUDIO_JP_HF_MODEL,
        "--lfm2-audio-jp-system-prompt",
        LFM2_AUDIO_JP_SYSTEM_PROMPT,
        "--lfm2-audio-jp-max-new-tokens",
        str(LFM2_AUDIO_JP_MAX_NEW_TOKENS),
        "--lfm2-audio-jp-audio-temperature",
        str(LFM2_AUDIO_JP_AUDIO_TEMPERATURE),
        "--lfm2-audio-jp-audio-top-k",
        str(LFM2_AUDIO_JP_AUDIO_TOP_K),
        "--magpie-tts-language",
        MAGPIE_TTS_LANGUAGE,
        "--magpie-tts-default-voice",
        MAGPIE_TTS_DEFAULT_VOICE,
        "--ming3-tts-language-id",
        MING3_TTS_LANGUAGE_ID,
        "--ming3-tts-default-voice",
        MING3_TTS_DEFAULT_VOICE,
        "--ming3-tts-prompt-wav",
        MING3_TTS_PROMPT_WAV,
        "--ming3-tts-prompt-text",
        MING3_TTS_PROMPT_TEXT,
        "--ming-omni-tts-hf-model",
        MING_OMNI_TTS_HF_MODEL,
        "--ming-omni-tts-default-voice",
        MING_OMNI_TTS_DEFAULT_VOICE,
        "--ming-omni-tts-prompt-wav",
        MING_OMNI_TTS_PROMPT_WAV,
        "--ming-omni-tts-prompt-text",
        MING_OMNI_TTS_PROMPT_TEXT,
        "--ming-omni-tts-task",
        MING_OMNI_TTS_TASK,
        "--ming-omni-tts-style",
        MING_OMNI_TTS_STYLE,
        "--ming-omni-tts-emotion",
        MING_OMNI_TTS_EMOTION,
        "--ming-omni-tts-dialect",
        MING_OMNI_TTS_DIALECT,
        "--ming-omni-tts-max-decode-steps",
        str(MING_OMNI_TTS_MAX_DECODE_STEPS),
        "--ming-omni-tts-cfg",
        str(MING_OMNI_TTS_CFG),
        "--ming-omni-tts-sigma",
        str(MING_OMNI_TTS_SIGMA),
        "--ming-omni-tts-temperature",
        str(MING_OMNI_TTS_TEMPERATURE),
        "--serifu-tts-default-voice",
        SERIFU_TTS_DEFAULT_VOICE,
        "--serifu-tts-seed",
        str(SERIFU_TTS_SEED),
        "--supertonic-model",
        SUPERTONIC_MODEL,
        "--supertonic-default-voice",
        SUPERTONIC_DEFAULT_VOICE,
        "--supertonic-default-lang",
        SUPERTONIC_DEFAULT_LANG,
        "--supertonic-total-steps",
        str(SUPERTONIC_TOTAL_STEPS),
        "--kitten-tts-hf-model",
        KITTEN_TTS_HF_MODEL,
        "--kitten-tts-default-voice",
        KITTEN_TTS_DEFAULT_VOICE,
        "--kitten-tts2-mini-weights",
        KITTEN_TTS2_MINI_WEIGHTS,
        "--kitten-tts2-mini-default-voice",
        KITTEN_TTS2_MINI_DEFAULT_VOICE,
        "--kitten-tts2-hf-model",
        KITTEN_TTS2_HF_MODEL,
        "--kitten-tts2-weights",
        KITTEN_TTS2_WEIGHTS,
        "--kitten-tts2-decoder",
        KITTEN_TTS2_DECODER,
        "--kitten-tts2-default-voice",
        KITTEN_TTS2_DEFAULT_VOICE,
        "--kitten-tts2-prompt-wav",
        KITTEN_TTS2_PROMPT_WAV,
        "--kitten-tts2-prompt-text",
        KITTEN_TTS2_PROMPT_TEXT,
        "--kitten-tts2-preset",
        KITTEN_TTS2_PRESET,
        "--kitten-tts2-seed",
        str(KITTEN_TTS2_SEED),
        "--sine-wave-tts-ref",
        SINE_WAVE_TTS_REF,
        "--sine-wave-tts-default-speaker",
        SINE_WAVE_TTS_DEFAULT_SPEAKER,
        "--sine-wave-tts-default-emotion",
        SINE_WAVE_TTS_DEFAULT_EMOTION,
        "--sine-wave-tts-backend-port",
        str(SINE_WAVE_TTS_BACKEND_PORT),
        "--dramabox-hf-model",
        DRAMABOX_HF_MODEL,
        "--dramabox-gemma-repo",
        DRAMABOX_GEMMA_REPO,
        "--dramabox-default-voice",
        DRAMABOX_DEFAULT_VOICE,
        "--dramabox-default-ref-voice",
        DRAMABOX_DEFAULT_REF_VOICE,
        "--dramabox-prompt-wav",
        DRAMABOX_PROMPT_WAV,
        "--dramabox-dtype",
        DRAMABOX_DTYPE,
        "--dramabox-cfg-scale",
        str(DRAMABOX_CFG_SCALE),
        "--dramabox-stg-scale",
        str(DRAMABOX_STG_SCALE),
        "--dramabox-duration-multiplier",
        str(DRAMABOX_DURATION_MULTIPLIER),
        "--dramabox-seed",
        str(DRAMABOX_SEED),
        "--scenema-default-voice",
        SCENEMA_DEFAULT_VOICE,
        "--scenema-default-gender",
        SCENEMA_DEFAULT_GENDER,
        "--scenema-prompt-wav",
        SCENEMA_PROMPT_WAV,
        "--scenema-gemma-quantize",
        SCENEMA_GEMMA_QUANTIZE,
        "--scenema-seed",
        str(SCENEMA_SEED),
        "--scenema-pace",
        str(SCENEMA_PACE),
        "--scenema-min-match-ratio",
        str(SCENEMA_MIN_MATCH_RATIO),
        "--scenema-vc-steps",
        str(SCENEMA_VC_STEPS),
        "--scenema-vc-cfg-rate",
        str(SCENEMA_VC_CFG_RATE),
        "--vyvo-hf-model",
        VYVO_HF_MODEL,
        "--vyvo-mimi-repo",
        VYVO_MIMI_REPO,
        "--vyvo-prompt-wav",
        VYVO_PROMPT_WAV,
        "--vyvo-prompt-text",
        VYVO_PROMPT_TEXT,
        "--vyvo-default-voice",
        VYVO_DEFAULT_VOICE,
        "--vyvo-temperature",
        str(VYVO_TEMPERATURE),
        "--vyvo-top-p",
        str(VYVO_TOP_P),
        "--vyvo-repetition-penalty",
        str(VYVO_REPETITION_PENALTY),
        "--vyvo-max-new-tokens",
        str(VYVO_MAX_NEW_TOKENS),
        "--vyvo-min-new-tokens",
        str(VYVO_MIN_NEW_TOKENS),
        "--speech-cpp-version",
        SPEECH_CPP_VERSION,
        "--speech-cpp-model",
        SPEECH_CPP_MODEL,
        "--speech-cpp-default-voice",
        SPEECH_CPP_DEFAULT_VOICE,
        "--speech-cpp-qwen3-speaker",
        SPEECH_CPP_QWEN3_SPEAKER,
        "--speech-cpp-prompt-wav",
        SPEECH_CPP_PROMPT_WAV,
        "--speech-cpp-instructions",
        SPEECH_CPP_INSTRUCTIONS,
        "--speech-cpp-language",
        SPEECH_CPP_LANGUAGE,
        "--speech-cpp-steps",
        str(SPEECH_CPP_STEPS),
        "--speech-cpp-device",
        SPEECH_CPP_DEVICE,
        "--drama3-v2-model",
        DRAMA3_V2_MODEL,
        "--drama3-v2-default-voice",
        DRAMA3_V2_DEFAULT_VOICE,
        "--drama3-v2-prompt-wav",
        DRAMA3_V2_PROMPT_WAV,
        "--drama3-v2-prompt-text",
        DRAMA3_V2_PROMPT_TEXT,
        "--drama3-v2-voice-caption",
        DRAMA3_V2_VOICE_CAPTION,
        "--drama3-v2-style-caption",
        DRAMA3_V2_STYLE_CAPTION,
        "--drama3-v2-temperature",
        str(DRAMA3_V2_TEMPERATURE),
        "--drama3-v2-top-p",
        str(DRAMA3_V2_TOP_P),
        "--drama3-v2-top-k",
        str(DRAMA3_V2_TOP_K),
        "--drama3-v2-max-seconds",
        str(DRAMA3_V2_MAX_SECONDS),
        "--drama3-model",
        DRAMA3_MODEL,
        "--drama3-default-voice",
        DRAMA3_DEFAULT_VOICE,
        "--drama3-prompt-wav",
        DRAMA3_PROMPT_WAV,
        "--drama3-prompt-text",
        DRAMA3_PROMPT_TEXT,
        "--drama3-instructions",
        DRAMA3_INSTRUCTIONS,
        "--drama3-temperature",
        str(DRAMA3_TEMPERATURE),
        "--drama3-top-p",
        str(DRAMA3_TOP_P),
        "--drama3-top-k",
        str(DRAMA3_TOP_K),
        "--drama3-max-tokens",
        str(DRAMA3_MAX_TOKENS),
        "--drama3-max-pause-frames",
        str(DRAMA3_MAX_PAUSE_FRAMES),
        "--ace-music-lyrics",
        ACE_MUSIC_LYRICS,
        "--ace-music-duration",
        str(ACE_MUSIC_DURATION),
        "--ace-music-max-duration",
        str(ACE_MUSIC_MAX_DURATION),
        "--ace-music-precision",
        ACE_MUSIC_PRECISION,
    ]
    if IRODORI_LITE_CODEC_INT4:
        cmd.append("--irodori-lite-codec-int4")
    if SARASHINA_USE_VLLM:
        cmd.append("--sarashina-use-vllm")
    if BARK_USE_SMALL_MODELS:
        cmd.append("--bark-use-small-models")
    if not FIREREDTTS2_USE_BF16:
        cmd.append("--fireredtts2-no-bf16")
    if INDEXTTS2_USE_RANDOM:
        cmd.append("--indextts2-use-random")
    if not INDEXTTS2_USE_FP16:
        cmd.append("--indextts2-no-fp16")
    if DRAMABOX_COMPILE:
        cmd.append("--dramabox-compile")
    if DRAMABOX_NO_BNB_4BIT:
        cmd.append("--dramabox-no-bnb-4bit")
    if SCENEMA_NO_VALIDATE:
        cmd.append("--scenema-no-validate")
    if SCENEMA_SKIP_VC:
        cmd.append("--scenema-skip-vc")
    if SCENEMA_BACKGROUND_SFX:
        cmd.append("--scenema-background-sfx")
    if not ZONOS2_ACCURATE_MODE:
        cmd.append("--zonos2-no-accurate-mode")
    if not SPEECH_CPP_USE_VULKAN:
        cmd.append("--speech-cpp-no-vulkan")
    cmd.append("--magpie-tts-text-normalization" if MAGPIE_TTS_TEXT_NORMALIZATION else "--no-magpie-tts-text-normalization")
    cmd.append("--ace-music-abc" if ACE_MUSIC_ABC else "--no-ace-music-abc")
    cmd.append("--expose-public-url" if EXPOSE_PUBLIC_URL else "--no-expose-public-url")
    return cmd


def neutts_mini_env():
    import os

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("HF_TOKEN").strip()
        except Exception:
            token = ""
    if not token:
        raise RuntimeError(
            "Accept the terms at https://huggingface.co/neuphonic/neutts-mini-1 and set HF_TOKEN "
            "to a read token in Colab Secrets (allow notebook access) or the environment."
        )
    return {**os.environ, "HF_TOKEN": token}


def main():
    workdir = Path(WORKDIR)
    ensure_repo(REPO_URL, REPO_REF, workdir)
    env = neutts_mini_env() if ENGINE == "NeuTTS-Mini-1" else None
    run(build_bootstrap_command(workdir), cwd=str(workdir), env=env)


main()
