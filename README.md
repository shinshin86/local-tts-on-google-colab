# local-tts-on-google-colab

![Logo](./images/logo.png)

**English** | [日本語](README.ja.md)

A sample project that temporarily launches a selected local TTS engine on Google Colab as an OpenAI-compatible `/v1/audio/speech` endpoint for quick evaluation.

Supported engines:

| Engine | Colab Status | Languages | Commercial use |
|---|---|---|---|
| ACE-Music-V1-Flash | Works on Colab L4 (verified through the public URL; GPU required, ~15 GB VRAM; **text-to-music, not TTS**: `input` describes the song, `lyrics` holds the words to sing; songs up to 60 s by default; T4 not tested; **no music generation service for third parties without a separate license**) | Songs in 30 languages incl. Japanese / English, or instrumental | Conditional (separate license above USD 500k annual revenue, or to offer music generation as a service) |
| Audio8-TTS | Preview and Realistic Air verified on Colab L4 (GPU, Realistic Air ~2.6 GB VRAM) | Preview: 11 languages. Realistic Air: 23 languages. Both include Japanese | OK |
| Breeze-TTS-2 | Works on L4 (eager path, ~8.9GB VRAM observed; all four modes verified) | English / Chinese | Not allowed for self-hosted use |
| Kokoro | Works | Japanese / English / Chinese and more | OK |
| Kokoro-ONNX | Works | Japanese / English / Chinese and more | OK |
| Irodori-TTS | Works on L4 (GPU required; v4.1-Small default, v4-Small selectable) | Japanese | OK |
| Irodori-TTS-Anime | Works on L4 (GPU required, v4.1 Anime) | Japanese | OK |
| Irodori-TTS-Large | Works on L4 (3.29B; INT8 weight-only default; all four modes verified; ~7.3 GiB VRAM observed) | Japanese | Conditional (Gemma Terms) |
| Irodori-TTS-Lite | Works (GPU required, ~1GB VRAM, int4-quantized) | Japanese | OK |
| Irodori-TTS-MF | Works on L4 (GPU required, 4-step generation) | Japanese | OK |
| Irodori-TTS-v5 | Works on T4 (GPU required; official v5-Small, 1.19B; ~7.5 GiB VRAM observed) | Japanese | OK |
| Irodori-TTS-v5-PDD | Works on T4 (GPU required; DeNA's 4/2-step distillation of v5-Small; ~7.4 GiB VRAM observed) | Japanese | OK |
| Piper | Works | English (default) / multilingual | Not with defaults (default voice is research-only) |
| Piper-Plus | Works | Japanese / English / Chinese and 6 languages | OK |
| LongTail-TTS | Verified on Colab L4 (BF16 GPU required, ~4.6 GiB VRAM) | Japanese | Not allowed |
| Qwen3-TTS | Works (GPU required) | Japanese / English / Chinese and 10 languages | OK |
| VoXtream3 | Verified on Colab L4 (GPU required, ~2.5 GiB VRAM) | 80 languages including Japanese | No (noncommercial weights) |
| VoxCPM2 | Works (GPU required) | Japanese / English / Chinese and 30 languages | OK |
| MOSS-TTS-Nano | Works (output truncated to ~2s) | Japanese / English / Chinese and 20 languages | OK |
| MOSS-TTS-v1.5 | Works on A100 (L4 22GB is insufficient — model + activations + audio tokenizer exceed 22GB) | Japanese / English / Chinese / Korean and 31 languages | OK |
| MOSS-TTS-Local-v1.5 | Works on L4 (~4B MossTTSLocal, ~12.4GB VRAM — fits where the 8B v1.5 OOMs) | Japanese / English / Chinese / Korean and 31 languages | OK |
| NeuTTS-Mini-1 | Colab verification pending | Japanese / English / French / German / Spanish / Portuguese / Italian / Korean / Chinese | Conditional (includes outputs, check terms at USD 1M annual revenue or above) |
| NeuTTS | Works (CPU OK, voice cloning) | English / Spanish / German / French | Conditional (default Air OK; Nano below $5M revenue) |
| TinyTTS | Works | English | OK |
| awa-tts | Verified on a Colab CPU runtime (no GPU) | Japanese | OK (Apache-2.0) |
| chibi-tts | Verified in a Colab L4 runtime (CPU only, 0 GB VRAM) | Japanese | OK |
| tsubu-tts | Verified on a Colab CPU runtime (no GPU) | Japanese | Check terms (no separate voice license stated) |
| kome-tts | Verified in a Colab L4 runtime (CPU only, 0 GB VRAM) | Japanese | OK |
| mame-tts | Verified in a Colab L4 runtime (CPU only, 0 GB VRAM) | Japanese / English | OK |
| tiny-voca | Verified in a Colab L4 runtime (CPU only, 0 GB VRAM) | English | OK |
| KittenTTS | Works (CPU only, ONNX, 15M–80M params) | English | OK |
| KittenTTS-2-Mini | Verified in a Colab L4 runtime (CPU only, 0 GB VRAM) | 16 languages including Japanese | OK (Apache-2.0) |
| KittenTTS-2 | Works on L4 (1.7B speech LM, ~5.1GB VRAM, 115 built-in voices, voice cloning) | 16 languages incl. Japanese / English | Conditional (register for commercial use; ends above USD 1M revenue or funding) |
| Sine-Wave-TTS | Works on Colab (CPU only, no model weights, Node.js 20+) | Japanese electronic vocalization (not intelligible speech) | OK |
| Serifu-TTS | Verified in a Colab L4 runtime (CPU only, 0 GB VRAM) | Japanese | Conditional (CC BY-SA 4.0, MIT decoder) |
| Supertonic | Works (CPU OK, ONNX, ~99M params) | English / Japanese / Korean and 31 languages | OK |
| Voxtral-TTS | Works (GPU required, VRAM 16GB+) | English / French / Spanish and 9 languages | Not allowed |
| Orpheus-TTS | Not working (HF-gated weights, requires Llama 3.2 license acceptance + `HF_TOKEN`) | English (Llama-3.2-3B base, vLLM) | Conditional (Llama Community License) |
| CosyVoice2 | Works (GPU recommended, Python 3.10 venv) | Japanese / English / Chinese / Korean / German and 9 languages | OK |
| CosyVoice3 | Works (GPU recommended, Python 3.10 venv) | Japanese / English / Chinese / Korean / German and 9 languages + Chinese dialects | OK |
| Spark-TTS | Works (GPU recommended) | English / Chinese (non-commercial weights) | Not allowed |
| Sarashina-TTS | Works (GPU required, ~6GB VRAM) | Japanese / English | Not allowed |
| F5-TTS | Works (GPU required) | English / Chinese (Japanese via separate model) | Not allowed |
| Chatterbox Multilingual V3 | Works (GPU recommended, 0.5B) | Japanese / English / Chinese and 23 languages | OK |
| ZeroTTS | Works on Colab (CPU/ONNX, ~900MB download) | Vietnamese | OK |
| Zonos | Works (GPU required, ~6GB VRAM) | Japanese / English / Chinese / French / German | OK |
| ZONOS2 | Works (L4 verified, sm_80+ required) | 41 languages (tier-1: Japanese / English / Chinese) | OK |
| ZONOS3-Mini | Verified on Colab L4 (GPU, ~2.9 GB VRAM) | 43 languages, including Japanese | OK |
| OuteTTS | Works (CPU OK) | Japanese / English / Chinese and many languages | Conditional (default 0.6B OK; 1B not allowed) |
| Dia | Works (GPU recommended) | English (multi-speaker dialogue) | OK |
| Kyutai-TTS | Works (GPU recommended) | English / French | Conditional (attribution required) |
| Pokka | Verified in a Colab L4 runtime (CPU only, 0 GB VRAM) | 25 languages including Japanese (15 for Mini) | Conditional (check Mimi and voice attribution) |
| Pocket-TTS | Works (CPU OK, ~6x real-time) | English / French / German / Italian / Portuguese / Spanish | Conditional (attribution; voice licenses vary) |
| Phonon | Verified in a Colab L4 runtime (CPU only, 0 GB VRAM) | English | OK |
| OpenVoice-V2 | Not working (Python 3.13 / `av==10` build failure) | Japanese / English / Spanish / French / Chinese / Korean | OK |
| VibeVoice-Realtime | Works (GPU required, 0.5B, single speaker) | English; experimental Japanese / German / French / Italian / Korean / Dutch / Polish / Portuguese / Spanish | Not allowed (research/R&D only) |
| OmniVoice | Works on Colab L4 (GPU recommended, CPU possible but slow, 0.6B, ~2.35GB VRAM) | Japanese / English / Chinese and 600+ languages | Not allowed |
| FireRedTTS2 | Works on Colab L4 (CUDA GPU required, 1.5B, bf16, ~8.8GB VRAM) | Japanese / English / Chinese / Korean / French / German / Russian | Conditional (zero-shot cloning is academic-only) |
| IndexTTS2 | Works on Colab L4 (GPU recommended, CPU supported upstream but unverified, fp16, ~7.1GB VRAM) | English / Chinese | Not allowed |
| IndexTTS-2.5 | Verified on Colab L4 (GPU, ~5.9 GB VRAM) | Japanese / English / Chinese / Spanish / Arabic | Conditional |
| Fish-Speech | Not working | Japanese / English / Chinese and 80+ languages | OK |
| MeloTTS | Not working | - | OK |
| Style-Bert-VITS2 | Not working | - | Conditional (copyleft: AGPL-3.0 / CC-BY-SA-4.0) |
| Bark | Working on Colab (GPU recommended, ~12GB / 8GB small) | English / Japanese / Chinese and 13 languages | OK |
| ChatTTS | Working on Colab (GPU recommended, **non-commercial**) | English / Chinese | Not allowed |
| CSM-1B | Not working by default (HF-gated weights for `sesame/csm-1b` + `meta-llama/Llama-3.2-1B`, requires accepting both licenses + `HF_TOKEN`) | English (Llama-3.2-1B base + Mimi codec) | OK |
| MisoTTS | Works on A100, no `HF_TOKEN` needed (Llama 3.2 tokenizer sourced from the ungated `unsloth/Llama-3.2-1B` mirror; 8B Sesame-CSM fork, ~32GB F32 checkpoint → ~16GB bf16 on GPU; T4/L4 expected to OOM) | English-centric (Llama 8B base + Mimi codec; upstream does not document other languages) | OK |
| StyleTTS2 | Working on Colab (GPU recommended, Python 3.11 venv) | English | Conditional (disclosure required; cloning needs consent) |
| MaskGCT | Working on Colab (GPU required, ~10-12GB, **non-commercial weights**) | English / Chinese | Not allowed |
| GPT-SoVITS | Engine starts on Colab — reference audio required for synthesis (no default speaker mode; pass `--gpt-sovits-prompt-wav` + `--gpt-sovits-prompt-text`) | Chinese / English / Japanese / Korean / Cantonese | OK |
| Higgs-Audio-v2 | Not working by default (upstream HF checkpoint requires unreleased `boson_multimodal` / transformers 5.x; engine starts but inference fails inside the audio tokenizer loader) | English | Conditional (>100k MAU needs extra license) |
| Higgs-Audio-v3 | Works on Colab L4 / A100 (GPU required, ~19.9GB at load; T4 unsupported, slow first launch ~10-12 min via SGLang-Omni, **non-commercial weights — no hosted API**) | 100+ languages (incl. Japanese) | Not allowed (non-commercial weights) |
| dots.tts | Works on Colab L4 (GPU required, bf16 resident ~5.4GB, 48 kHz output; ungated weights, no `HF_TOKEN`; zero-shot cloning model — `default` is a random speaker, use `clone` for a stable voice) | 24 languages (incl. Japanese) | OK |
| LFM2.5-Audio-JP | Works on Colab L4 (GPU required, ~6.3GB VRAM resident; ungated weights, no `HF_TOKEN`; single built-in Japanese voice, no cloning; 24 kHz output) | Japanese | Conditional (revenue cap) |
| Magpie-TTS | Verified on Colab L4 (NVIDIA GPU required, ~3.9 GB VRAM) | 12 languages, including Japanese | OK under license terms |
| Ming-3.0-TTS | Verified on Colab L4 (BF16 GPU required, ~3.2 GiB VRAM) | Japanese / Korean / German / French / Spanish / Chinese / English | OK |
| Ming-omni-TTS | Works on Colab A100 (verified; **A100 40GB required** — 16.8B-A3B MoE, ~35GB VRAM at load, needs `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to fit and will not run on L4 24GB; ungated weights, no `HF_TOKEN`; zero-shot cloning; 44.1 kHz output) | Chinese / English-centric (dialect control incl. Cantonese) | OK |
| Drama-3-Japanese-v2 | Verified on Colab L4 with PRQ2_G16 (~15.7 GiB VRAM, ~12 min first launch) | Japanese | Conditional |
| drama3-small | Works on Colab L4 (verified through the public URL, default model and `--drama3-model japanese`; GPU required, ~10 GB VRAM resident; audio.cpp at a pinned commit + the model repo's patch is **built with CUDA on first launch (~10 min)**, later launches reuse the build; Fish Audio Drama 3 derivative, pruned + IQ3_XXS GGUF ~10.5 GB; `default` is a random speaker and sometimes leaves multi-second silences, use `clone` for a stable voice; **Fish Audio Community License — no Hosted Service for third parties**) | Japanese / English | Conditional (non-commercial, or under USD 500k annual revenue) |
| DramaBox | Works on Colab A100 (GPU required, VRAM ~24GB peak, **LTX-2 Community License — non-compete clause**) | English | Conditional (commercial license for $10M+ revenue) |
| Scenema | **Not verified on Colab** — text encoder is Gemma 3 12B IT (HF-gated), so running this engine requires accepting the Gemma Terms of Use on Hugging Face and setting the `HF_TOKEN` environment variable (see [Engines that need a Hugging Face token](#engines-that-need-a-hugging-face-token)). Code paths are in place but end-to-end Colab verification was deferred because `HF_TOKEN` setup is out of scope for this repo's default workflow. **Requires Colab A100 (40GB VRAM)**. First-run downloads ~38GB. Audio model derived from LTX-2.3 → **LTX-2 Community License** (same as DramaBox) | English-centric multilingual | Conditional (commercial license for $10M+ revenue; Gemma terms) |
| MioTTS | Works on Colab L4 (verified; GPU required, **~4.6GB VRAM** resident — LLM ~3.2GB + codec ~1.4GB, so T4 16GB has ample headroom; LLM-based — a Qwen3-1.7B-Base GGUF hosted via a prebuilt llama-cpp-python CUDA wheel generates MioCodec tokens at 25 Hz → 44.1 kHz; **~4× faster than real time, RTF ≈ 0.25**; ungated weights, no `HF_TOKEN`; preset voices or zero-shot cloning. **Default presets are non-commercial** — clone your own voice for commercial use) | Japanese / English | Not with defaults (clone your own voice instead) |
| Vyvo-Multilingual | Works on Colab T4 (verified end-to-end via the public URL; GPU recommended, ~2-4GB VRAM; 0.9B Qwen3-0.6B-backbone LLM-TTS that emits kyutai/mimi tokens → 24 kHz; runs in-process via plain transformers, no upstream repo; ungated weights, no `HF_TOKEN`). Three ungated checkpoints via `--vyvo-hf-model`: `Vyvo-Multilingual-v0.1` (EN/JA, Apache-2.0; Japanese quality is limited), `Vyvo-Multilingual-EN-FT-v0.1` (English-only fine-tune, MIT) and `Vyvo-Multilingual-JA-FT-v0.1` (Japanese-only fine-tune, MIT; ⚠️ we could not verify normal-quality Japanese generation on our side — prefer the base checkpoint for Japanese). **Zero-shot cloning only — no built-in speaker**: every request needs `--vyvo-prompt-wav` + `--vyvo-prompt-text` (otherwise 4xx). Code Apache-2.0; the kyutai/mimi codec is CC-BY-4.0 (attribution) | English / Japanese (base); English (EN-FT); Japanese (JA-FT) | Conditional (attribution required for the codec) |
| speech.cpp | Works on Colab L4 via Vulkan (verified through the public URL; one prebuilt C++ executable — no Python / PyTorch / CUDA install; Vulkan on the GPU via NVIDIA's ICD, CPU fallback; Qwen3-TTS 0.6B / 1.7B and Irodori-TTS v4.1 MF / Small GGUF selectable; **the Irodori-TTS models here carry no SilentCipher watermark**) | Japanese / English / Chinese and 10 languages (Qwen3-TTS), Japanese (Irodori-TTS) | OK |

> **Commercial use** above is the verdict for each engine's **default model / voice**. Switching model size or voice can change it (e.g. `OuteTTS` 1B, `MioTTS` presets). See [License](#license) for the per-model breakdown.


`MeloTTS` and `Style-Bert-VITS2` currently have dependency resolution issues under Colab's uv + venv environment and do not work.

`Fish-Speech` requires 24GB+ VRAM and targets A100/L4 GPUs. On Colab, the runtime crashes with OOM (out of memory) during model loading, so it currently does not work.

`VOICEVOX` is not included.

## Colab connection with AI agents

This repository includes [.mcp.json](.mcp.json) for use from AI agents. By default, it is configured to use [shinshin86/colab-mcp-go](https://github.com/shinshin86/colab-mcp-go).

`colab-mcp-go` is an unofficial Go port of the local bridge from [googlecolab/colab-mcp](https://github.com/googlecolab/colab-mcp). In this repository, it is intended for using Colab from agents such as Codex and Claude Code.  
(Official Colab MCP support for Codex may change over time, but this repository defaults to the Go version as an option that is also easy to use from Codex.)

However, this repository itself does not depend on a specific Colab connection method.

You can replace it with the official `colab-mcp` or another method. In that case, rewrite `.mcp.json` as needed.

## Usage

### Quickest path — WebUI cell generator

If you would rather not edit the `#@param` form fields by hand, use the
**Colab cell generator** on GitHub Pages:

👉 **<https://shinshin86.github.io/local-tts-on-google-colab/>**

Pick an engine, configure the options through a friendly form (only the
fields relevant to the selected engine are shown), and click **Copy cell**.
Then open a [Colab scratchpad](https://colab.research.google.com/notebooks/empty.ipynb)
(ephemeral — not saved to Drive unless you explicitly save), paste, and run. The page also surfaces each engine's Colab status, languages,
and license caveats so you know what to expect before you launch.

The WebUI is a static site (`docs/`) generated from
[multi_tts_openai_colab.py](multi_tts_openai_colab.py) via
`tools/sync_webui.py` — the cell it emits invokes the same `colab/bootstrap.py`
as the canonical cell below.

### Manual cell (canonical form)

On Colab, it is recommended to paste the following code into a single cell and run it.

The cell automatically does the following:

- Clones/checks out the specified `REPO_URL` / `REPO_REF`
- Calls `colab/bootstrap.py` to start the selected TTS
- Optionally creates a `trycloudflare` public URL

`REPO_REF` accepts `main`, a tag, or a commit SHA. For reproducibility, a tag or commit SHA is recommended for normal use.

Key points:

- Start by only touching `ENGINE` and `REPO_REF`
- Only adjust engine-specific parameters when you actually need to
- The same cell contents are available in [multi_tts_openai_colab.py](multi_tts_openai_colab.py)

```python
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
```

### Engines that need a Hugging Face token

Orpheus-TTS, CSM-1B and Scenema download gated models. MisoTTS does too if you switch it to the official tokenizer. These engines read the token from the `HF_TOKEN` environment variable. Adding it to Colab Secrets does not set that variable by itself.

1. Accept the terms on each model page listed in the engine's section.
2. Create a read token at <https://huggingface.co/settings/tokens>.
3. Add it to Colab Secrets as `HF_TOKEN` and enable notebook access.
4. Run this in a separate cell before the launch cell. Run it again whenever the runtime restarts.

```python
import os
from google.colab import userdata

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN").strip()
```

Do not paste the token itself into a cell. This procedure is based on the code and has not been tested on Colab with these engines. NeuTTS-Mini-1 reads the Colab Secret directly, so it does not need step 4.

### After running

On success, you will see the following in order:

- The local URL
- `/v1/models`
- `/v1/voices`
- The output path of the test WAV
- Optionally, the `trycloudflare` public URL

For your first try, `Kokoro` is recommended.

This setup assumes "one engine per runtime". To try a different engine, restart the runtime before re-running.

### For advanced users

If you want to launch directly from an already-cloned repository, you can call `colab/bootstrap.py`.

```python
!python colab/bootstrap.py --engine Kokoro --expose-public-url
```

If you just want to check the configuration without installing dependencies or starting the server, use `--dry-run`.

```python
!python colab/bootstrap.py --engine Kokoro --dry-run
```

### Keep samples locally for listening later

To re-listen to engines you have already tried without opening Colab again, you can save samples to your own machine. Nothing is saved unless you run the command yourself.

While the Colab cell is running and the `trycloudflare` URL is shown, run this on your local machine:

```bash
python3 tools/fetch_samples.py --url https://xxxx.trycloudflare.com
```

- The fixed lines in `tools/sample_texts.json` (5 Japanese + 5 English) are sent to `/v1/audio/speech`, and the returned WAV files are saved under `samples/<engine>/<date>_<voice>/`. `samples/` is git-ignored.
- `--lang ja` / `--lang en` limits the lines to one language (default: `all`). Use this for engines that only support one language.
- `--voice clone` and other `voice` values can be passed as-is. `--instructions` sends the OpenAI `instructions` field (for example an Irodori-TTS voice-design caption) to engines that support it. `--engine` is read from the server's `GET /` response when omitted. `--note` stores a memo shown in the viewer.
- This script only sends HTTP requests to the public URL. The engine itself keeps running on Colab.

To listen, start the viewer (localhost only, works offline):

```bash
python3 tools/serve_samples.py --open   # http://127.0.0.1:8000
```

The viewer shows a grid with lines as rows and engine runs as columns. You can filter by language and engine, and by default only the latest run per engine/voice is shown.

Samples generated with a `clone` voice contain the voice of your reference audio, and some model weights are non-commercial. Keep the library for local listening and do not redistribute it.

## OpenAI Compatibility Scope

Supported endpoints:

- `GET /`
- `GET /v1/models`
- `GET /v1/voices`
- `POST /v1/audio/speech`

Main compatible inputs:

- `model`
- `input`
- `voice`
- `instructions` (Breeze-TTS-2 Voice Design / Direction)
- `speed`
- `response_format`

This sample is fixed to `wav`. Conversion to formats like `mp3` is not performed (ACE-Music-V1-Flash also accepts `mp3` and `flac`, which its upstream service encodes itself).

## Engine-specific notes

### ACE-Music-V1-Flash

[ACE Music](https://acemusic.ai) v1 Flash ([code](https://github.com/ACE-Music/ACE-Music-V1-Flash), [weights](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)) is a **text-to-music** model, not a TTS model. It generates 48 kHz stereo songs, sung in 30 languages or instrumental. A looped 2B language model (derived from Qwen3.5-2B-Base) writes a plan, an ABC-notation score and music tokens, and a DiT plus an audio decoder turn them into audio.

`input` is a **description of the song** (style, instruments, mood, voice, tempo), not text to read aloud. The words to sing go in the `lyrics` extension field. The launch smoke test also uses `TEST_TEXT` as the description, so change it to something like `Warm jazz piano, brushed drums`.

```bash
curl -X POST "$BASE_URL/v1/audio/speech" \
  -H 'Content-Type: application/json' -D headers.txt -o song.wav \
  -d '{
    "model": "ACE-Music-V1-Flash",
    "input": "Upbeat J-pop, bright female vocal, electric guitar and synths, 128 BPM",
    "lyrics": "[Verse]\n夜明けの街を歩いてく\n\n[Chorus]\nどこまでも行こう",
    "duration": 30,
    "seed": 1
  }'
```

| Field | Meaning |
|---|---|
| `input` | Description of the song (required) |
| `lyrics` | Lyrics with section tags such as `[Verse]` / `[Chorus]`. Empty = instrumental. Default: `--ace-music-lyrics` |
| `duration` | Length in seconds. Default 30 (`--ace-music-duration`), limited by `--ace-music-max-duration` (60) |
| `seed` | Sampling seed. The seed used is returned in the `x-ace-music-seed` header |
| `abc` | Write an ABC score before the music. On by default, as upstream; turning it off (`--no-ace-music-abc`) is faster |
| `score` | An ABC score to follow instead of writing one |
| `bpm`, `keyscale`, `timesignature` | Override the tempo, the key (`"E major"`) and the beats per bar |

`voice` accepts only `default` (describe the singer in `input`), and `speed` must be 1.0. `response_format` is `wav` (24-bit, default), `flac` or `mp3`. **Prefer `mp3` through the public URL**: a 60 s song is 17 MB as WAV and 2.4 MB as MP3, and a quick tunnel can be slow (about 40-100 KB/s in our test).

**Editing the score.** The response header `x-ace-music-song-id` identifies the song. `GET /v1/audio/scores/{song_id}` returns its ABC score as text; edit it and send it back as `score`.

**Length limit.** Generation takes roughly as long as the song on an L4 (36 s for a 30 s song, 59-73 s for 60 s songs, 119 s for a 120 s song). The score's length does not follow the song's: one 10 s song spent 39 s on its score. Turn `abc` off when you need predictable times. Cloudflare drops a request that has had no response for about 100 s, so raise `--ace-music-max-duration` (the model's own limit is 600) only if you call the server from inside the Colab runtime.

**Setup.** The installer downloads the pinned `acemusic` v0.1.1 program, checks it against the published checksum, and runs its `setup` (vLLM + PyTorch) and `download` (about 10 GB). The service then loads and warms up the models on every launch, which takes 4-5 minutes on a fresh L4 runtime and about 80 s on a relaunch. `--ace-music-precision auto` lets upstream choose the language model precision from the GPU memory (BF16 on an L4).

**Colab verification (L4).**
- The canonical cell on a fresh runtime reached the public URL in about 7 minutes, and a relaunch in about 4 minutes. VRAM was about 15 GB.
- Through the public `trycloudflare` URL, 30 s songs (Japanese vocals, or instrumental without a score) took 37-45 s and a 60 s instrumental took 86 s, as MP3 including the download. Output was 48 kHz stereo.
- faster-whisper (small) transcribed the Japanese lyrics of both vocal songs correctly, except for one missing final particle in one of them.
- Changing `Q:1/4=129` to `Q:1/4=90` in a returned score and sending it back as `score` changed the estimated tempo from 129 to 89 BPM.
- `clone`, `speed` 1.3, `response_format` `opus`, `duration` 61 and an empty `input` returned HTTP 400.
- Not tested: T4 and other GPUs, precisions other than BF16, and `flac` output and the `bpm` / `keyscale` / `timesignature` fields through this wrapper.

**License.** The code is Apache-2.0. The weights are under the [ACE Music v1 Flash Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE), which is not an open-source license.
- Commercial use is allowed. Once your annual revenue exceeds USD 500,000 you must notify the licensor and obtain a separate license.
- **Offering the model to others as a service whose main purpose is generating music (an API, a website, hosting) needs a separate written license whatever your revenue.** Free, non-monetized research or demonstration services are exempt only if they are not presented as a production service or API. Keep the `trycloudflare` URL to yourself.
- A product or service built on the model must show "ACE Music" linked to https://acemusic.ai.
- Do not imitate a real singer or artist without consent, and do not train other AI models on the model or its outputs.

### Audio8-TTS

Audio8-TTS runs two 0.6B DualAR checkpoints through the same Transformers interface. Each bundles a 44.1 kHz neural codec. The default, [Audio8 TTS Preview 0.6B](https://huggingface.co/Audio8/Audio8-TTS-Preview-0.6b), supports 11 languages, including Japanese, English, Chinese, Cantonese, and Korean. [Audio8-TTS-Realistic-Air](https://huggingface.co/Edge0/Audio8-TTS-Realistic-Air) supports 23 languages, including all 11 from Preview.

To use Realistic Air, select `Audio8-TTS` and enter `Edge0/Audio8-TTS-Realistic-Air` in the Colab or WebUI model field (`AUDIO8_HF_MODEL`). For the CLI, pass `--audio8-hf-model Edge0/Audio8-TTS-Realistic-Air`. For Preview, upstream recommends keeping each input within 150 characters for best quality.

The OpenAI-compatible wrapper exposes `voice="default"` for reference-free generation and `voice="clone"` for zero-shot cloning. Clone mode is enabled only when both `AUDIO8_PROMPT_WAV` and its exact transcript in `AUDIO8_PROMPT_TEXT` are configured; otherwise it returns HTTP 400 instead of silently falling back. A CUDA GPU with BF16 is the default on Colab, while CPU mode uses FP32. The default path was verified on an NVIDIA L4 runtime: the public `trycloudflare` endpoint returned HTTP 200 with a valid 44.1 kHz mono WAV, and `/v1/voices` exposed `default` as expected.

On Colab L4, Realistic Air first launched in about 76 seconds and used about 2.6 GB of VRAM while serving. The public `trycloudflare` endpoint returned 44.1 kHz WAV for Japanese, English, and Vietnamese with `voice="default"`, and for `clone` with a reference WAV and transcript. A clone request without a reference returned HTTP 400. Startup logs confirmed the Realistic Air checkpoint. Performance and audio quality relative to Preview remain untested. T4 was untested.

Code and weights are Apache-2.0 and the upstream `NOTICE` must be retained where required. Obtain consent before cloning a voice and disclose synthetic audio where appropriate.

### Breeze-TTS-2

[Breeze TTS 2](https://github.com/breezeblue-ai/breeze-tts) is a bilingual English/Chinese model that combines ordinary TTS, text-described Voice Design, reference-audio Voice Clone, and instruction-controlled Voice Direction. This integration keeps the same `voice` convention used by the other local engines and adds the official OpenAI Speech API's optional `instructions` field:

| `voice` | `instructions` | Breeze mode |
|---|---|---|
| `default` | omitted/empty | Plain TTS |
| `default` | provided | Voice Design |
| `clone` | omitted/empty | Voice Clone |
| `clone` | provided | Voice Direction |

`voice="clone"` is exposed only when both `BREEZE_TTS2_PROMPT_WAV` and the exact reference transcript in `BREEZE_TTS2_PROMPT_TEXT` are configured. `BREEZE_TTS2_DEFAULT_INSTRUCTIONS` can set a startup default, while an explicit empty `instructions` value disables it for a request. The optional Breeze-specific JSON fields `seed` and `cfg_scale` are also accepted. This wrapper currently returns WAV only and accepts `speed=1.0`; describe the desired pace in `instructions` instead. Inline events supported by the upstream model, such as laughter, coughing, or sighing, can be included in the synthesis text according to the upstream syntax.

The installer pins both the upstream inference code and the default `BreezeBlue/Breeze-TTS-2` model revision, then uses the upstream eager-attention server. The eager path uses about 7.7GB of VRAM and upstream recommends a 12GB-or-larger NVIDIA GPU. The faster optimized path is not enabled because its VRAM requirement is substantially higher.

The integration was verified end to end on a Colab NVIDIA L4 through a public `trycloudflare` URL. Plain TTS, Voice Design, Voice Clone, and Voice Direction all returned HTTP 200 with valid 24kHz mono PCM16 WAV files; observed GPU memory after inference was approximately 8.9GB. Clone and Direction were tested with a generated, consent-safe reference clip and its exact transcript.

**License warning:** upstream source code is Apache-2.0, but the public model weights, derivatives, and audio generated through self-hosting are governed by the **BreezeBlue Research and Non-Commercial License v1.1**. Commercial use of the open weights or self-hosted outputs requires separate permission. Outputs generated through an active paid BreezeBlue hosted subscription are governed separately by the hosted service terms. Voice cloning must use audio for which the speaker has given consent.

### Kokoro

A lightweight TTS using [hexgrad/kokoro](https://github.com/hexgrad/kokoro), supporting Japanese, English, and Chinese. The default voice is the Japanese `jf_alpha`, and 9 voices can be selected from the form.

### Kokoro-ONNX

NVIDIA's ONNX build of Kokoro-82M ([nvidia/kokoro-82M-onnx-opt](https://huggingface.co/nvidia/kokoro-82M-onnx-opt)), run through `onnxruntime` instead of PyTorch. It exposes all 53 preset voices from the model's `voices.bin` and supports the same 9 languages as Kokoro (American/British English, Spanish, French, Hindi, Italian, Japanese, Brazilian Portuguese, Mandarin Chinese). The language is inferred from the voice-name prefix (`a`/`b`=English, `e`=Spanish, `f`=French, `h`=Hindi, `i`=Italian, `j`=Japanese, `p`=Portuguese, `z`=Chinese).

Phonemization uses [misaki](https://github.com/hexgrad/misaki) — the official Kokoro G2P (`ja` for Japanese, `zh` for Chinese, `en` + espeak-ng fallback for English, and espeak-ng for Spanish/French/Hindi/Italian/Portuguese). NVIDIA ships the model with its own self-contained phonemizer assets aimed at a Windows/ONNXRuntime-EP runtime, so this wrapper drives the ONNX graph directly (`tokens` / `style` / `speed` → `audio`) and supplies phonemes via misaki, keeping the Colab path Linux-friendly.

`KOKORO_ONNX_PROVIDER` selects the execution provider: `auto` (default) and `cuda` prefer the GPU and fall back to CPU, while `cpu` forces CPU-only. The model is only 82M parameters, so it runs comfortably on CPU as well as GPU. The default voice is the Japanese `jf_alpha`; the full voice list is available at `/v1/voices`. Voice cloning is not supported (presets only). This is a separate engine from `Kokoro` (the PyTorch build), so both can be selected independently.

### Irodori-TTS

A Japanese TTS using [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS). The default is the approximately 766M-parameter `Aratako/Irodori-TTS-v4.1-Small`, a compatible update to v4-Small that replaces and retrains only the Duration Predictor to improve automatic duration estimates and reduce generation errors from overestimated lengths. The original v4-Small and the released v3, v2, and v1 checkpoints remain selectable. Output is high-quality 48 kHz. Set `IRODORI_PROMPT_WAV` and select `voice="clone"` to use a reference voice; Irodori does not require a transcript of the reference recording. Without a reference, `voice="default"` keeps the existing text-only behavior.

The wrapper handles these version differences automatically:

- **Duration Predictor**: the wrapper reads the checkpoint metadata instead of guessing from the repository name. V4.1, V4, and V3 therefore use automatic duration prediction, while legacy fixed-duration checkpoints retain their 30-second slot.
- **Integrated SilentCipher watermark**: V4.1, V4, and V3 use [SilentCipher](https://github.com/sony/silentcipher), initialized inside the upstream `InferenceRuntime`. Generated audio is watermarked whenever the SilentCipher weights are available. **Do not strip the watermark**; it is part of the model release.

V4.1-Small retains v4-Small's VoiceDesign captions, style-controlled voice cloning, and support for up to 120 seconds of combined reference audio in the upstream runtime. The wrapper maps the OpenAI Speech API's optional `instructions` field to Irodori's caption: `default` without instructions is plain TTS, `default` with instructions is Voice Design, `clone` without instructions is Voice Clone, and `clone` with instructions is style-controlled cloning. `/v1/voices` lists `clone` only when a reference WAV is configured, and invalid clone requests return HTTP 400 rather than silently using the default voice. The FP32 checkpoint is about 3 GB, so GPU use is recommended. The v4.1-Small default was verified end to end on an NVIDIA L4 Colab runtime: installation and startup completed successfully, and the OpenAI-compatible `/v1/audio/speech` endpoint returned a valid 48 kHz mono WAV through both local and public `trycloudflare` access. The original v4-Small remains selectable and was verified previously, including caption-only VoiceDesign exercised separately through the upstream runtime.

### Irodori-TTS-Anime

A separate engine for [`phasefield-audio/Irodori-TTS-v4.1-Anime`](https://huggingface.co/phasefield-audio/Irodori-TTS-v4.1-Anime), an anime-style fine-tune of `Aratako/Irodori-TTS-v4.1-Small`. This checkpoint is distributed by the third-party `phasefield-audio` account and is not an official Aratako release, so it is kept separate from the official `Irodori-TTS` checkpoint selector. It reuses the upstream Irodori-TTS inference runtime and the `Aratako/Semantic-DACVAE-Japanese-32dim` codec.

The OpenAI-compatible wrapper currently provides text-only, no-reference inference and accepts only `voice="default"`. Caption conditioning, reference-audio Voice cloning, and emoji-based delivery controls are not exposed. The model card notes that its training data was annotated independently, so caption and emoji behavior may differ from the base model even when used directly through the upstream runtime.

The full-precision checkpoint is approximately 3.06 GB. GPU execution is required for this Colab wrapper. The default configuration was verified end to end on an NVIDIA L4 Colab runtime: installation and startup completed successfully, both local and public `trycloudflare` requests returned a valid 48 kHz mono WAV, and an unsupported voice returned HTTP 400 as expected. The upstream code, model weights, and codec are MIT-licensed. The model inherits the base model's ethical restrictions against unauthorized impersonation and misleading deepfakes, and generated audio retains the upstream SilentCipher watermarking path.

### Irodori-TTS-Large

An independent engine for the official [`Aratako/Irodori-TTS-v4-Large`](https://huggingface.co/Aratako/Irodori-TTS-v4-Large). It scales the v4 architecture from approximately 766M to 3.29B parameters and uses a T5Gemma 2 text/caption encoder. The model supports Japanese plain TTS, text-described Voice Design, zero-shot Voice Clone, style-controlled cloning, emoji delivery controls, and up to 120 seconds of combined reference audio. A reference transcript is not required.

The OpenAI-compatible interface follows the same `voice` and `instructions` convention as Breeze-TTS-2: `default` without instructions selects plain TTS, `default` with instructions selects Voice Design, `clone` without instructions selects Voice Clone, and `clone` with instructions applies caption-based style control to the cloned speaker. `speed` from 0.25 to 4.0 is converted to Irodori's inverse duration scale. Generated audio remains 48 kHz and retains the upstream SilentCipher watermark.

The default INT8 configuration was verified end to end on an NVIDIA L4 Colab runtime through a public `trycloudflare` endpoint. Plain TTS, Voice Design, Voice Clone, and style-controlled cloning all returned HTTP 200 with valid 48 kHz mono WAV files. The four requests took 10.52, 18.85, 11.30, and 11.52 seconds respectively, including network transit, and GPU memory usage after generation was approximately 7.3 GiB. The Voice Design sample used an original synthetic anime-style voice as the cloning reference; no real person's voice was used.

The default checkpoint is the official `int8-weight-only` variant from [`Aratako/Irodori-TTS-v4-Large-Quantized`](https://huggingface.co/Aratako/Irodori-TTS-v4-Large-Quantized). Its checkpoint is about 3.66 GiB and uses BF16 computation; INT4, FP8, and the approximately 12.25 GiB full checkpoint remain selectable. The code and DACVAE codec are MIT-licensed. The model weights are governed by the Gemma Terms of Use because the shared encoder derives from T5Gemma 2. Commercial use is not prohibited, but redistribution or operation as a hosted service must follow those terms. The model card separately prohibits unauthorized impersonation and misleading synthetic speech.

### Irodori-TTS-MF

An independent engine entry for the official [`Aratako/Irodori-TTS-v4.1-Small-MF`](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-MF), a faster variant of v4.1-Small that normally generates speech in four processing steps. Set `IRODORI_MF_PROMPT_WAV` and select `voice="clone"` to use a reference voice; no transcript is required. Without a reference, `voice="default"` keeps text-only generation. `/v1/voices` lists `clone` only when a reference WAV is configured. The optional `instructions` field is mapped to the checkpoint's caption condition for Voice Design or style-controlled cloning.

The code, model weights, and default DACVAE codec are MIT-licensed. SilentCipher watermarking and the upstream restrictions against unauthorized impersonation and misleading deepfakes remain in effect. The default path was verified on an NVIDIA L4 runtime: the public `trycloudflare` endpoint returned HTTP 200 with a valid 48 kHz mono WAV.

### Irodori-TTS-v5

An independent engine for the official [`Aratako/Irodori-TTS-v5-Small`](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) (about 1.19B parameters, 48 kHz). v5 reworks the conditioning: the single v4 caption is split into a **Voice caption** (who speaks: age, gender, pitch, timbre) and a **Style caption** (how the utterance is delivered), emoji controls are replaced by **tags written inside the text**, and one generation can be up to 60 seconds long. Upstream reports better reading accuracy and voice-cloning similarity than v4.1-Small and v4-Large.

Upstream `main` now loads v5 checkpoints only, so this engine pins the v5 release commit of [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS), while the v4.1-and-earlier engines (`Irodori-TTS`, `Irodori-TTS-MF`, `Irodori-TTS-Anime`, `Irodori-TTS-Lite`) are pinned to the upstream `v4` tag.

How the OpenAI request maps to v5:

- `voice="default"`: no reference audio. If a Voice caption is set (startup `IRODORI_V5_VOICE_CAPTION`, or the non-OpenAI request field `voice_caption`), the voice is designed from that description; otherwise the voice is unconstrained and changes from run to run. A caption does not pin one speaker either; to keep a designed voice, save a result you like and use it as the clone reference.
- `voice="clone"`: clones `IRODORI_V5_PROMPT_WAV`. No transcript is needed; upstream recommends about 30 seconds of clean speech. A Voice caption cannot be combined with a reference (HTTP 400).
- `instructions`: the Style caption (falls back to `IRODORI_V5_DEFAULT_INSTRUCTIONS`; send `""` to suppress the default).
- Tags in `input`: free-form English tags such as `[calm, measured narration]`, `[soft sigh]`, `[brief pause]`, and the scoped tags `<soft>`, `<whisper>`, `<slow>`, `<fast>`, `<forceful>`, `<emphasis>`, `<stress>`. Upstream notes that untagged text tends to come out flat; see its [inference guide](https://github.com/Aratako/Irodori-TTS/blob/main/docs/inference.md).
- `speed` (0.25–4.0) becomes the inverse duration scale; `seed` (non-OpenAI) makes a result reproducible.

Guidance scales use the upstream defaults (text 3, reference 5, Voice 3, Style 5, tags 5) and 40 sampling steps (`IRODORI_V5_NUM_STEPS`). The FP32 checkpoint is about 4.75 GB. Lower-memory torchao variants are published at [`Aratako/Irodori-TTS-v5-Small-Quantized`](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-Quantized) (for example `Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only`); this wrapper has not verified them. The upstream runtime applies the SilentCipher watermark to the output, and this wrapper does not disable it. Code, weights, and the default codec are MIT-licensed; the model card prohibits impersonating real people without consent, deepfakes, and misinformation.

The default configuration was verified end to end on a Colab Tesla T4 runtime through a public `trycloudflare` endpoint. Plain TTS, tagged text, Voice Design with a Style caption, `speed=1.5` (5.24 s → 3.48 s), Voice Clone, and Clone with a Style caption all returned HTTP 200 with valid 48 kHz mono WAV files, and Whisper transcripts matched the input text without the tags being read aloud. Unconfigured `clone`, an unknown voice, and `clone` combined with `voice_caption` returned HTTP 400. Requests took about 4–10 seconds after the model was loaded, and GPU memory usage was about 7.5 GiB. The clone reference was an original synthetic voice produced by Voice Design; no real person's voice was used.

### Irodori-TTS-v5-PDD

A few-step version of Irodori-TTS v5-Small published by DeNA: [`dena-ai/Irodori-TTS-v5-Small-PDD-4step`](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-4step) (default) and [`dena-ai/Irodori-TTS-v5-Small-PDD-2step`](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step). Only the DiT was distilled with [Parallel Decoding Distillation](https://arxiv.org/abs/2607.26004); the text/caption encoders, duration predictor, and codec are the v5-Small ones. Classifier-free guidance is distilled into the weights, so each step is a single forward pass. The publisher reports, on an RTX 6000 Ada, end-to-end times 3.8–5.6x (4-step) and 4.5–7.4x (2-step) shorter than the 40-step original, with reading accuracy close to the original (target CER 4.57% / 4.70% vs. 4.53%) and slightly lower speaker similarity. See the [DeNA engineering blog post](https://engineering.dena.com/blog/2026/12/irodori-tts-pdd-distillation/).

The upstream runtime has no PDD sampler, so this engine follows the model card: it pins [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS) to the revision the card was tested with (`671c62b`), replaces the DiT class with one whose output layer has one velocity head per step, and replaces the Euler sampler with the PDD sampler. The step count is read from the checkpoint (4 or 2). `num_steps` and guidance scales are not used.

The OpenAI request mapping is the same as `Irodori-TTS-v5` (`voice="default"` with an optional Voice caption, `voice="clone"` with `IRODORI_V5_PDD_PROMPT_WAV`, `instructions` as the Style caption, tags in `input`, `speed`, `seed`). `GET /v1/pdd` reports the loaded checkpoint, step count, and decoder.

`IRODORI_V5_PDD_DECODER` optionally replaces the codec decoder with one of DeNA's [distilled decoders](https://huggingface.co/dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder) ([blog post](https://engineering.dena.com/blog/2026/12/irodori-decoder-distill/)):

- `none` (default): the original Semantic-DACVAE decoder.
- `w768-48k`: 19.1M parameters, about 1/4 of the original decoder's compute; UTMOS on par with the original.
- `w384-48k`: 6.2M parameters, about 1/16 of the compute; UTMOS about 0.07 lower.

The 24 kHz variants are not offered because the runtime outputs 48 kHz. The distilled decoders were trained and evaluated only on latents from Irodori-TTS v4.1-Small; the publisher has not evaluated them with v5 latents, so listen to the output before relying on them. The decoder matters most with few-step models: the publisher reports a 30–41% shorter end-to-end time for a 4-step model and only 4–6% for the 40-step original.

The upstream runtime applies the SilentCipher watermark after decoding, including with a distilled decoder, and this wrapper does not disable it. Code, PDD weights, codec, and distilled decoders are MIT-licensed (the codec is derived from `facebook/dacvae-watermarked`, Apache-2.0). The model cards prohibit impersonating real people without consent, deepfakes, and misinformation.

Verified on a Colab Tesla T4 runtime (FP32) through public `trycloudflare` endpoints: every configuration below returned HTTP 200 with a 48 kHz mono WAV, Voice Design with a female Voice caption, a Style caption with tags, and `<whisper>` all worked, and `voice="clone"` without a reference returned HTTP 400. Whisper transcripts matched the input text for every configuration. Server-side time per request (median of 3, same Voice caption and seed) for a 5.7 s and a 15.5 s utterance:

| Configuration | 5.7 s | 15.5 s |
|---|---|---|
| `Irodori-TTS-v5` (40 steps, for comparison) | 3.33 s | 9.04 s |
| PDD 4-step, `none` | 0.75 s | 1.64 s |
| PDD 4-step, `w768-48k` | 0.53 s | 1.11 s |
| PDD 4-step, `w384-48k` | 0.50 s | 0.99 s |
| PDD 2-step, `none` | 0.63 s | 1.35 s |
| PDD 2-step, `w384-48k` | 0.41 s | 0.80 s |

GPU memory in use was about 7.2–7.5 GiB. Over the public URL, transferring the WAV took most of the request time (about 6 s and 14 s for these lengths), so the gap between configurations is smaller from a remote client.

### Irodori-TTS-Lite

An int4-quantized inference runtime for Irodori-TTS using [kizuna-intelligence/Irodori-TTS-Lite](https://github.com/kizuna-intelligence/Irodori-TTS-Lite). The runtime monkey-patches `irodori_tts.inference_runtime.InferenceRuntime.from_key` so the standard Irodori-TTS pipeline can load 4-bit safetensors with a Triton `FusedInt4Linear` kernel. End-to-end peak VRAM is ~1 GB (vs. ~2 GB for the fp32 path) at essentially unchanged audio quality.

Two checkpoint repositories are available:

- **`kizuna-intelligence/Irodori-TTS-Lite-int4`** (default): voice-design int4 (speaker baked in, no Duration Predictor). The wrapper derives `seconds` from phoneme count via `pyopenjtalk`.
- **`kizuna-intelligence/Irodori-TTS-500M-v3-int4`** (v3 int4): includes the Duration Predictor. Switch by setting `IRODORI_LITE_HF_CHECKPOINT=kizuna-intelligence/Irodori-TTS-500M-v3-int4` **and** `IRODORI_LITE_CHECKPOINT_FILE=model.safetensors`.

Voice switching is not exposed because the speaker is baked into the Lite checkpoint. The DACVAE codec defaults to `Aratako/Semantic-DACVAE-Japanese-32dim` (fp16). Set `IRODORI_LITE_CODEC_INT4=1` to additionally int4-quantize the codec, which trades ~150 ms of decode latency for ~500 MB less peak VRAM.

GPU is required: the int4 path relies on the Triton kernel, so this engine must run on Linux + CUDA (i.e. Colab GPU runtime).

### Piper

Launches the [piper-tts](https://github.com/OHF-Voice/piper1-gpl) built-in HTTP server as a backend and puts an OpenAI-compatible wrapper in front of it. The default is the English `en_US-lessac-medium`. Dependencies are light and setup is stable.

### Piper-Plus

A lightweight, Japanese-capable TTS based on [ayutaz/piper-plus](https://github.com/ayutaz/piper-plus). It enhances the original Piper with better Japanese quality (OpenJTalk + prosody) and a GPL-free (MIT) license. No GPU required, runs quickly on CPU. The default model is `tsukuyomi` (Japanese female).

### LongTail-TTS

[LongTail-TTS by Sakana AI](https://huggingface.co/SakanaAI/longtail-tts/blob/3b3882787e4ca1bf8ee3d2768d42c7f34fcd37b2/README.md) is a Japanese model based on Qwen3-TTS 1.7B for reading rare and literary kanji. Its only speaker is `ref_audio`. Omitting `voice` or choosing `default` selects the same speaker. Reference recordings and voice cloning are unavailable. Output is 24 kHz mono WAV (16-bit PCM) at `speed=1.0`.

**Do not share the public URL.** The [license](https://huggingface.co/SakanaAI/longtail-tts/blob/3b3882787e4ca1bf8ee3d2768d42c7f34fcd37b2/LICENSE) (§§1.5(e), 4.2) prohibits providing inference to third parties through an API, website or hosted service, even for free. Set `EXPOSE_PUBLIC_URL=False` if you do not need remote access.

- The weights, speaker assets, derivatives and outputs, including generated audio, are for non-commercial use only. Commercial use, including internal business operations, commercial prototypes and later monetization of videos, requires a separate written agreement with Sakana AI in advance. Do not use the model or outputs to develop or improve other models, even for research.
- Credit **LongTail-TTS by Sakana AI** when publishing or sharing outputs, redistributing the model or derivatives, or publishing or presenting research results. Clearly and prominently identify shared audio as AI-generated speech. See §5.3 for limited exceptions during controlled blind evaluations and confidential double-blind review.
- Public release of speech replicating a specific person’s voice requires prior permission covering both generation and release from that person or an authorized representative. Model redistribution also requires the same license, its full text, applicable [notices](https://huggingface.co/SakanaAI/longtail-tts/blob/3b3882787e4ca1bf8ee3d2768d42c7f34fcd37b2/NOTICE) and prominent disclosure of changes.

[Sakana AI’s inference code](https://github.com/SakanaAI/longtail-tts/blob/e64d128e071ade6980b260755713e7fcbeebb3e9/longtail_tts/inference.py) uses vLLM-Omni. This wrapper uses Python 3.12 and CustomVoice in `qwen-tts==0.1.1`. It preserves full-width digits and uses `Auto` language mode with non-streaming generation. Defaults are `LONGTAIL_TTS_SEED=42` and `LONGTAIL_TTS_MAX_NEW_TOKENS=2048` (range 1–2048). A BF16-capable CUDA GPU is required. The weights and speech tokenizer total about 4.52 GB on disk.

Verified on Colab L4 through the public `trycloudflare` URL, used only by the tester. The server used about 4.6 GiB of VRAM and launch took about 94 seconds. Requests returned 24 kHz WAV and took about 2.5 seconds per second of audio. Whisper large-v3-turbo transcripts matched sentences with rare kanji (躊躇い, 懐) and full-width digits. `clone`, reference fields and other speeds returned HTTP 400.

### Qwen3-TTS

A high-quality multilingual TTS using [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS). It includes 9 speakers and supports 10 languages including Japanese. A GPU runtime (T4 or higher) is required. The default is the 0.6B model (lightweight), and the 1.7B model can also be selected from the form. Apache 2.0 licensed.

### VoXtream3

[VoXtream3](https://huggingface.co/herimor/voxtream3/blob/85b52c66842b2b6547455be1c258a25d306b09b4/README.md) speaks 80 languages including Japanese. **Noncommercial use only.** The [weights](https://huggingface.co/herimor/voxtream3/blob/85b52c66842b2b6547455be1c258a25d306b09b4/README.md) by Nikita Torgashov, Gustav Eje Henter and Gabriel Skantze are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The [inference code](https://github.com/herimor/voxtream/blob/5035127fae089522327a28834be59c49495d85fc/LICENSE-MIT) is MIT. The Apache-2.0 notice for the SesameAI component concerns [versions before 2.5](https://github.com/herimor/voxtream/blob/5035127fae089522327a28834be59c49495d85fc/README.md#license).

- Every request needs a reference voice. `VOXTREAM3_DEFAULT_VOICE` selects `ja-female` (default), `ja-male` or `clone`. Omitting `voice` or sending `default` uses that selection. The installer downloads both Japanese clips from [herimor/voxtream3-prompts](https://huggingface.co/datasets/herimor/voxtream3-prompts/blob/4a5ec4e45db13c1f0c27c9b406fbe7f96dcc82e4/README.md). The dataset authors resampled Google FLEURS-R recordings by M. Ma et al. to 24 kHz and normalized their loudness. The installer uses those clips unchanged ([source IDs and credits](https://huggingface.co/datasets/herimor/voxtream3-prompts/blob/4a5ec4e45db13c1f0c27c9b406fbe7f96dcc82e4/metadata.jsonl), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- For `clone`, set `VOXTREAM3_PROMPT_WAV` at startup to a local WAV you have permission to use. No transcript is needed. Use 3–15 seconds of clear speech in any language. The model card says 20 seconds, but the [0.3.1 configuration](https://github.com/herimor/voxtream/blob/5035127fae089522327a28834be59c49495d85fc/configs/generator.json) accepts at least one second and trims after 30 seconds. An unconfigured clone returns HTTP 400 or stops startup if selected as default. Anyone with the public URL can use the voice. Set `EXPOSE_PUBLIC_URL=False` if you do not need a tunnel.
- Set `VOXTREAM3_LANGUAGE` or request `language` to the [text language](https://huggingface.co/herimor/voxtream3/blob/85b52c66842b2b6547455be1c258a25d306b09b4/config.json) (default `ja`). The API collects the frames into one 24 kHz mono WAV. Use `speed=1.0`. Upstream controls rate in syllables per second.
- Select a Colab GPU runtime. This integration uses Python 3.12, voxtream 0.3.1 and PyTorch 2.8.0 (CUDA 12.8). [Upstream](https://github.com/herimor/voxtream/blob/5035127fae089522327a28834be59c49495d85fc/README.md) lists 3 GB VRAM plus 2 GB for optional prompt enhancement. Enhancement and `torch.compile` are off here. Initial downloads, a possible llama-cpp-python build and CUDA graph warm-up can delay the first result. Upstream gives no fixed warm-up time. Its CPU GGUF mode is outside this integration.
- The installer runs `apt-get install espeak-ng libespeak-ng1` for English. Other languages also use the library supplied by `espeakng-loader`. Japanese uses `pyopenjtalk-plus`. [eSpeak NG](https://github.com/espeak-ng/espeak-ng/blob/1.52.0/README.md#license-information) is GPL-3.0-or-later. The libraries are installed at runtime and loaded through ctypes. Check GPL obligations before redistributing a bundled runtime.

Verified on Colab L4 through the public `trycloudflare` URL. The server used about 2.5 GiB of VRAM and the first launch took about 4 minutes. `ja-female`, `ja-male` and `clone` returned 24 kHz WAV, and requests for 3–6 seconds of audio took 2–4 seconds. Whisper large-v3-turbo transcripts of the Japanese-only inputs matched apart from homophones. In a Japanese sentence containing “Google Colab”, the name and one Japanese word were transcribed differently. In English, only the final word “Colab” was. Languages other than Japanese and English have not been tested.

### VoxCPM2

A high-quality TTS using [OpenBMB/VoxCPM](https://github.com/OpenBMB/VoxCPM). A 2B-parameter model that supports 30 languages including Japanese, with automatic language detection. Features include zero-shot TTS, voice design (generate voice from text description), and voice cloning. A GPU runtime (T4 or higher, ~8GB VRAM) is required. License: Apache 2.0.

### MOSS-TTS-Nano

A lightweight multilingual TTS using [OpenMOSS/MOSS-TTS-Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano). Only 0.1B (100M) parameters, supports 20 languages including Japanese / English / Chinese, and runs on CPU without a GPU. Default Hugging Face model: `OpenMOSS-Team/MOSS-TTS-Nano-100M`. Launched in `continuation` mode (plain TTS without a prompt audio). Output is 48 kHz stereo. License: Apache-2.0. Note: audio is generated successfully, but output is currently truncated to roughly the first ~2 seconds regardless of input length. The wrapper delegates generation to MOSS-TTS-Nano's `model.inference()`; exposing a length parameter on the upstream `inference()` API is likely needed to fix this.

### MOSS-TTS-v1.5

An 8B-parameter LLM-based multilingual TTS using [OpenMOSS/MOSS-TTS](https://github.com/OpenMOSS/MOSS-TTS) with the `OpenMOSS-Team/MOSS-TTS-v1.5` weights on Hugging Face. Supports **31 languages** (Chinese, Cantonese, English, Arabic, Czech, Danish, Dutch, Finnish, French, German, Greek, Hebrew, Hindi, Hungarian, Italian, **Japanese**, Korean, Macedonian, Malay, Persian, Polish, Portuguese, Romanian, Russian, Spanish, Swahili, Swedish, Tagalog, Thai, Turkish, Vietnamese) with explicit language tagging via the `MOSS_TTS_V1_5_LANGUAGE` form field. Zero-shot voice cloning is supported by pointing `MOSS_TTS_V1_5_PROMPT_WAV` at a reference audio file and selecting `voice="clone"`. **Colab A100 is required** — although the bf16 weights are nominally ~16 GB, transformers' `device_map=` path pre-allocates KV cache and attention buffers that push the resident GPU footprint to ~22 GB *before* the audio tokenizer is moved to GPU, which exceeds L4's 22 GB total VRAM (verified end-to-end on Colab A100, OOM-confirmed on Colab L4). On A100 the full pipeline loads and synth completes in ~4 s per request at 24 kHz mono. The installer creates a dedicated Python 3.12 venv and installs the upstream `[torch-runtime]` extra (`torch==2.9.1+cu128`, `transformers==5.0.0`) plus `accelerate` (required by `device_map=`). Default `attn_implementation` is `sdpa`; switch to `flash_attention_2` only if you've installed `flash-attn` first. License: code and weights are both **Apache 2.0** (commercial use OK).

### MOSS-TTS-Local-v1.5

A ~4B-parameter `MossTTSLocal` checkpoint from [OpenMOSS/MOSS-TTS](https://github.com/OpenMOSS/MOSS-TTS) using the `OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5` weights on Hugging Face. It shares the same OpenAI-compatible wrapper and the same **31 languages** (Chinese, Cantonese, English, Arabic, Czech, Danish, Dutch, Finnish, French, German, Greek, Hebrew, Hindi, Hungarian, Italian, **Japanese**, Korean, Macedonian, Malay, Persian, Polish, Portuguese, Romanian, Russian, Spanish, Swahili, Swedish, Tagalog, Thai, Turkish, Vietnamese) and zero-shot voice cloning as the 8B `MOSS-TTS-v1.5`, controlled by the `MOSS_LOCAL_V1_5_LANGUAGE` form field and `MOSS_LOCAL_V1_5_PROMPT_WAV` + `voice="clone"`. The key difference is architecture and size: it uses the time-synchronous `MossTTSLocal` design (RVQ depth transformer) at ~4B parameters instead of the 8B `MossTTSDelay`, and decodes through MOSS-Audio-Tokenizer-v2 for native 48 kHz stereo output. Because it is roughly half the size of the 8B v1.5, it fits comfortably within Colab L4's 22 GB VRAM — verified end-to-end on Colab L4 at ~12.4 GB resident, where the 8B v1.5 OOMs (synth emits native 48 kHz stereo WAV, ~6 s for a one-sentence clip). The installer mirrors the v1.5 setup: a dedicated Python 3.12 venv with the upstream `[torch-runtime]` extra (`torch==2.9.1+cu128`, `transformers==5.0.0`) plus `accelerate` (required by `device_map=`). Default `attn_implementation` is `sdpa`; switch to `flash_attention_2` only if you've installed `flash-attn` first. License: code and weights are both **Apache 2.0** (commercial use OK).

### NeuTTS-Mini-1

[NeuTTS Mini 1](https://huggingface.co/neuphonic/neutts-mini-1) runs on CPU with 22 built-in voices across nine languages. Japanese defaults to `haruka` and also supports `kenji`.

1. Accept the terms and obtain access on the model page. Add a read token from the same account to Colab Secrets as `HF_TOKEN` and enable notebook access, or set the environment variable `HF_TOKEN`. Keep the value out of the cell.
2. Set `NEUTTS_MINI_LANGUAGE` to `ja`, `en`, `fr`, `de`, `es`, `pt`, `it`, `ko` or `zh`. Override it per request with `language`. Omitting `voice` or sending `default` uses `NEUTTS_MINI_DEFAULT_VOICE`. Leaving that at `default` selects the first voice for the requested language. See `GET /v1/voices` for the list.
3. To enable `clone`, select the recording language and provide a local `NEUTTS_MINI_PROMPT_WAV` and matching `NEUTTS_MINI_PROMPT_TEXT` at startup. Use clear speech you have permission to clone. Upstream recommends 5–8 seconds and limits recordings to 20 seconds. Anyone with the public URL can use the voice. Set `EXPOSE_PUBLIC_URL=False` if you do not need a tunnel.

The installer uses Python 3.12 on Linux x86-64 (AVX2), `neutts[watermark]` 2.0.1 and CPU PyTorch / torchaudio 2.10.0. It includes the Japanese dictionary (~107 MB) and downloads the voice encoder only for cloning. This integration enables the optional Perth watermark. Output is 24 kHz mono WAV at `speed=1.0`. Split long passages to avoid clipping speech at the upstream 30-second limit.

The published [NeuTTS Open License 1.1](https://github.com/neuphonic/neutts/blob/508ae30ef672c0c523365d1671fbbd29851ada4d/LICENSE) covers code and weights. It permits noncommercial and research use. Commercial use, including use of outputs, is permitted below USD 1 million in annual revenue for the legal entity including affiliates under common control. Above that amount a separate license is required. At exactly USD 1 million, check with Neuphonic because sections 1 and 5 use different wording. The public text lists no separate hosting ban or blanket output attribution requirement. The revenue condition applies to commercial hosting. Under section 4, redistribute with the license, mark modified files and retain applicable rights notices and NOTICE attributions. The gated LICENSE has not been compared with the public text. Check the model terms before use.

See the [third-party notices](https://github.com/neuphonic/neutts/blob/508ae30ef672c0c523365d1671fbbd29851ada4d/THIRD_PARTY_NOTICES.md) for the voice encoder (Apache-2.0), Japanese dictionary (BSD-3-Clause), 20 Google FLEURS recordings (CC BY 4.0, underlying FLoRes texts CC BY-SA 4.0) and Common Voice recordings for `amelia` and `oscar` (CC0 1.0).

### NeuTTS

An on-device TTS using [neuphonic/neutts](https://github.com/neuphonic/neutts). Uses **instant voice cloning** — every request is rendered in the voice of a reference audio file, so there is no preset speaker concept. Five reference voices bundled in the upstream repo are exposed via the OpenAI `voice` parameter:

| voice | language | sex |
|---|---|---|
| `dave`     | English | male   |
| `jo`       | English | female |
| `mateo`    | Spanish | male   |
| `greta`    | German  | female |
| `juliette` | French  | female |

Default backbone: `neuphonic/neutts-air` (~360M params, English only, Apache 2.0). Other languages have separate Nano backbones (`neuphonic/neutts-nano-french` / `-german` / `-spanish`, NeuTTS Open License 1.0). **Use a reference voice whose language matches the backbone** — mixing languages produces accented or garbled output. The wrapper lazy-encodes each reference on first use and caches it in memory. Japanese is **not** supported. License: code Apache-2.0; weights vary per backbone (see Licenses below). Adding your own reference voice is technically possible but should only be done with audio you have rights to (consent of the speaker).

### TinyTTS

An ultra-lightweight English TTS using [ecyht2/tiny-tts](https://github.com/ecyht2/tiny-tts). The model has only 1.6M parameters (~3.4 MB), no GPU required, and can synthesize speech at 53× real-time on CPU alone. Audio is output at 44.1 kHz. There is no voice switching. License: Apache 2.0.

### awa-tts

[awa-tts](https://github.com/sizumita/awa-tts/blob/af1a0b2173c25994cdaa5096a0d455ed5d60714e/README.md) synthesizes Japanese on CPU. The installer builds only `awa-g2p` (standalone) and `awa-tts` from a pinned revision and reuses the binaries for that revision. It tries Clang first, then g++ with C++20 and `-Oz` support. If needed, it installs Clang and build tools on Colab.

- Choose `awa-voice-2kb` (default) or `awa-voice-2kb-s1` with `AWA_TTS_VOICE_MODEL`. Omit `voice` or use `default`. Voice cloning is unavailable. Output is 24 kHz mono WAV at `speed=1.0`.
- `AWA_TTS_G2P_MODEL` selects `5kb` (default, 1,050 kanji) or `6kb` (1,200 kanji). Upstream reports 90.65% and 92.00% respectively for unseen sentences without defining the evaluation metric.
- The [reading converter](https://github.com/sizumita/awa-tts/blob/af1a0b2173c25994cdaa5096a0d455ed5d60714e/src/awa_g2p.cpp) handles ASCII and full-width letters and digits. It converts letters to katakana and reads multi-digit numbers with a leading zero or more than 12 digits one digit at a time. Spaces and line breaks do not reliably produce pauses. Use Japanese punctuation for pauses and kana for unfamiliar kanji that might be skipped.
- The [synthesizer](https://github.com/sizumita/awa-tts/blob/af1a0b2173c25994cdaa5096a0d455ed5d60714e/src/awa_tts.cpp) allocates buffers for the whole utterance. This API limits requests to 500 characters to bound memory use. It rejects runs of more than 127 ASCII or full-width Latin letters because the converter can truncate a word in its 128-byte buffer. NUL characters and text that produces no reading also return HTTP 400.

The repository includes the code and models under [Apache-2.0](https://github.com/sizumita/awa-tts/blob/af1a0b2173c25994cdaa5096a0d455ed5d60714e/LICENSE). The upstream README credits kome-tts and chibi-tts as inspirations and does not identify the training audio.

Verified on a Colab CPU runtime (no GPU, built with g++ 13.3) through the public `trycloudflare` URL. All four combinations of voice and G2P models returned 24 kHz WAV. The first launch, including the build, took about 17 seconds. Synthesis took about 0.02 seconds per second of audio on the runtime, but transfer through the tunnel dominated the response time: a 10-second clip took about 4.5 seconds, and 500-character inputs took 34–47 seconds. `clone`, other speeds, non-WAV formats and over-length input returned HTTP 400.

Intelligibility is limited. Whisper large-v3-turbo matched a short greeting and most of a sentence with a date and time, but misheard words in every other test sentence, including one written only in kana. "Google Colab" was also misheard.

### chibi-tts

[chibi-tts](https://github.com/simulacra-inc/chibi-tts) synthesizes Japanese speech on CPU. It uses chibi-yomi for readings and pitch accents and returns 24 kHz mono WAV (16-bit PCM).

Choose a model at startup with `CHIBI_TTS_MODEL` (`--chibi-tts-model`). The first row is the default model. Requests that omit `voice` or use `default` follow `CHIBI_TTS_DEFAULT_VOICE` (`--chibi-tts-default-voice`). Leave that setting at `default` to use the voice in the last column.

| Model | Available voices | Default voice |
|---|---|---|
| `simulacra-inc/chibi-tts` | `yamato`, `mio` | `yamato` |
| `tlano/chibi-tts-torano` | `torano` | `torano` |
| `pipolll/chibi-tts-shitora` | `yamato`, `mio`, `shitora` | `shitora` |
| `AILogDev/chibi-tts-ailog` | `あいろぐ` | `あいろぐ` |

The API accepts `speed` from 0.25 to 4.0. Voice cloning is unavailable. Requesting `clone` or a voice outside the selected model returns HTTP 400.

The base model learned from speech generated by Irodori-TTS v4.1-Small. The official Irodori-TTS runtime adds a SilentCipher watermark. We found no step that adds a watermark in the pinned chibi-tts inference code.

Verified in a Colab L4 runtime on CPU through the public `trycloudflare` URL. All four models returned 24 kHz WAV, and every voice was tested except `mio` in `chibi-tts-shitora`. The first launch took about 34 seconds. Requests for 5–6 seconds of audio took 2–4 seconds. Whisper large-v3-turbo transcripts matched the input apart from homophones. `clone`, an empty `voice`, an out-of-range `speed` and `mp3` returned HTTP 400.

### tsubu-tts

[tsubu-tts](https://github.com/852wa/tsubu-tts/blob/aff8c6dca8f4094919c431901ad62fe468e97e73/README.md) reads Japanese on CPU with a single whisper voice. Its voice file, `sasayaki.tsubu`, is 505 bytes. A persistent Node.js worker loads the voice and the bundled awa-tts reader once at startup.

- Set `TSUBU_TTS_PITCH` between −6 and +6 semitones (default 0). The whisper voice is almost entirely breath noise, so the setting changes the sound very little. Omit `voice` or send `default`. Voice cloning is unavailable. The API accepts `speed` from 0.6 to 1.6 and returns 24 kHz mono 16-bit WAV.
- The API limits input to 500 characters because the worker processes one request at a time and holds all the audio until synthesis finishes. It splits on `。`, `！`, `？`, `!`, `?` and line breaks. Commas keep their role as pauses. If a sentence reaches 7,000 frames (about 75 seconds), the API returns HTTP 400. Split that sentence with a Japanese full stop or a line break.
- The author reports that the reader got every reading right in about 46% of 900 sentences they tested. Write misread words in hiragana. This integration uses the bundled reader only.

The [program](https://github.com/852wa/tsubu-tts/blob/aff8c6dca8f4094919c431901ad62fe468e97e73/LICENSE) is Apache-2.0. The upstream README does not state a separate license for `sasayaki.tsubu`. Check the voice terms before commercial use. Retain [NOTICE.txt](https://github.com/852wa/tsubu-tts/blob/aff8c6dca8f4094919c431901ad62fe468e97e73/NOTICE.txt) when redistributing. The notice credits awa-tts for the unmodified kanji reader and dictionary and for the kana processing ported to JavaScript and modified for tsubu-tts. The phoneme set and accent handling follow chibi-tts. VoxCPM2 generated the training audio and is not included.

Verified on a Colab CPU runtime (2 cores, no GPU, Node.js 22) through the public `trycloudflare` URL. Kanji, kana, mixed Latin text, numbers and multi-line input returned 24 kHz WAV, as did `speed` 0.6 and 1.6 and pitch −6 and +6. Launch took about 16 seconds. A 10-second clip took about 1.3 seconds on the runtime and about 5 seconds through the tunnel. A 500-character input produced 74 seconds of audio and took about 37 seconds through the tunnel. The server recovered after its Node.js worker was killed. `clone`, out-of-range speeds, non-WAV formats and over-length input returned HTTP 400.

Intelligibility is limited. Whisper large-v3-turbo transcribed one short two-sentence input correctly but misheard words in every other sentence tested, including kana-only text. At `speed=1.6` the transcript was unrecognizable.

### kome-tts

[kome-tts](https://github.com/satoru-net/kome-tts/blob/244108d8cb5993b39b908f722d8a200032b3c92a/README.md) is an experimental Japanese TTS engine. The [standalone edition](https://github.com/satoru-net/kome-tts/blob/244108d8cb5993b39b908f722d8a200032b3c92a/standalone/README.md) uses mame-yomi for kanji readings and pitch accents without relying on an OS dictionary. It runs on CPU with Node.js 20.12+ and WebAssembly SIMD and returns 24 kHz mono WAV (16-bit PCM).

There is one speaker, mio. Use `voice` to choose the acoustic model size. The standalone edition ships with the smallest model. This wrapper also loads the two larger models from the same repository.

- `mio` (58.9 KB, default)
- `mio-30k` (30.4 KB)
- `mio-min` (15.8 KB)

Omitting `voice` or setting it to `default` uses `KOME_TTS_DEFAULT_VOICE` (`--kome-tts-default-voice`). The API accepts `speed` from 0.25 to 4.0. Voice cloning is unavailable.

On 1,000 JSUT sentences, the upstream project reports 79.6% sentence-level reading accuracy and 80.8% accent agreement for the standalone edition. Upstream tested Node.js 26 and Chrome on macOS.

Verified in a Colab L4 runtime on CPU (Linux, Node.js 22) through the public `trycloudflare` URL. All three model sizes and `speed=1.5` returned 24 kHz WAV. Launch took about 14 seconds. Requests for about 6 seconds of audio took around 3 seconds. Whisper large-v3-turbo transcripts matched the input apart from homophones. The server recovered after its Node.js worker was killed. `clone` returned HTTP 400.

### mame-tts

[mame-tts](https://github.com/shunmoridev/mame-tts/blob/f44c29d238e4d8ee122990a276c34e3d9fbbbfb8/README.md) synthesizes Japanese and English speech on CPU using an unofficial derivative of the chibi-tts acoustic model. It requires Node.js 20.12+ and returns 24 kHz mono WAV (16-bit PCM).

The engine detects the language of each sentence. It uses English pronunciation for English-only sentences and katakana readings for English words in Japanese sentences.

Choose `yamato`, `mio`, `heart` or `michael` with `voice`. The last two voices derive from English speech generated with Kokoro-82M’s `af_heart` and `am_michael`, respectively. Both can synthesize Japanese, although their [training data](https://github.com/shunmoridev/mame-tts/blob/f44c29d238e4d8ee122990a276c34e3d9fbbbfb8/docs/DATA.md) included no Japanese speech.

Omitting `voice` or setting it to `default` uses `MAME_TTS_DEFAULT_VOICE` (`--mame-tts-default-voice`, initially `yamato`). The API accepts `speed` from 0.25 to 4.0. Voice cloning is unavailable.

Upstream evaluated Japanese readings on 1,000 JSUT sentences. After normalizing long-vowel notation, mame-yomi matched the reference reading for the entire sentence in 79.6% of cases.

Verified in a Colab L4 runtime on CPU (Node.js 22) through the public `trycloudflare` URL. All four voices returned 24 kHz WAV in Japanese and English. Launch took about 13 seconds and requests for 4–6 seconds of audio took 2–3 seconds. Whisper large-v3-turbo transcripts matched the Japanese input apart from homophones. In English, only the final word “Colab” was transcribed differently for three of the voices. `clone` returned HTTP 400.

### tiny-voca

[tiny-voca](https://huggingface.co/n4ze3m/tiny-voca) is a 4.5M-parameter American English model. This integration uses the upstream PyTorch CPU inference path and the dizione phonemizer. It returns 24 kHz mono PCM WAV and splits long text into sentences before synthesis.

Set `voice` to `F2` or `M2`. Omitting it or choosing `default` uses `TINY_VOCA_DEFAULT_VOICE` or `--tiny-voca-default-voice` (F2 by default). The public model has two fixed voices and no voice cloning. The API accepts `speed` from 0.25 to 4.0. In the Colab form, set `TEST_TEXT` to an English sentence.

On Colab, first launch took about 22 seconds. The engine ran on CPU with no GPU process. The public `trycloudflare` endpoint returned 24 kHz WAV for English with the default F2 voice and with M2 at `speed=1.3`. A `clone` request returned HTTP 400.

### KittenTTS

[KittenML/KittenTTS](https://github.com/KittenML/KittenTTS) v0.8 is a lightweight English TTS that runs entirely on CPU through ONNX Runtime. The selectable official checkpoints range from 15M to 80M parameters (about 25–80 MB), require no `HF_TOKEN`, and produce 24 kHz WAV audio. The wrapper pins the upstream v0.8.1 wheel because KittenTTS is currently a developer preview whose APIs may change.

The OpenAI-compatible `voice` parameter exposes eight built-in presets: `Bella`, `Jasper`, `Luna`, `Bruno`, `Rosie`, `Hugo`, `Kiki`, and `Leo`; `default` maps to `--kitten-tts-default-voice` (`Jasper` by default). `speed` is passed through to the upstream synthesizer. The default checkpoint is `KittenML/kitten-tts-mini-0.8`; Micro, Nano FP32, and Nano INT8 are also selectable. Upstream notes that some users have reported issues with the INT8 checkpoint. English is the only supported language. Code and every selectable official v0.8 checkpoint are Apache 2.0.

### KittenTTS-2-Mini

[KittenTTS-2-Mini](https://huggingface.co/KittenML/kitten-tts-2-mini/blob/8e89ae2a718ee4bb893c67d67657e520e6112faf/README.md) is an 82M-parameter CPU model for 16 languages. Its five Japanese voices are `Yuki` (default), `Sakura`, `Haruka`, `Aoi` and `Haruto`. Mini uses built-in voices only. It has its own environment and settings, separate from the 1.7B KittenTTS-2.

- Choose `int8` (default) or `int4` with `KITTEN_TTS2_MINI_WEIGHTS`. Upstream lists the ONNX graphs at 82.7 MB and 47.5 MB respectively. These sizes exclude voice packs and dependencies. Both use ONNX Runtime on CPU. The installer includes CPU PyTorch for the English pronunciation model and `kittenml[ja]` 0.9.9 with Misaki and UniDic Lite for Japanese.
- Omitting `voice` or sending `default` uses `KITTEN_TTS2_MINI_DEFAULT_VOICE`. The [voice packs](https://huggingface.co/KittenML/kitten-tts-2-mini/blob/8e89ae2a718ee4bb893c67d67657e520e6112faf/config.json) contain 118 language and voice combinations. `GET /v1/voices` groups them by 73 distinct names and lists supported languages for each. A voice normally determines the language. For a shared name such as `Eleanor`, set `language` to `de` for German or omit it for English.
- The API returns 24 kHz mono WAV and accepts `speed` from 0.5 to 2.0. It rejects `clone`, reference audio and unsupported voice/language combinations with HTTP 400.

The [code](https://github.com/KittenML/KittenTTS/blob/7dbd28f8d5183a2c1657675977813c91fb6d2c0c/LICENSE), [model weights, voice packs and bundled G2P files](https://huggingface.co/KittenML/kitten-tts-2-mini/blob/8e89ae2a718ee4bb893c67d67657e520e6112faf/README.md#license) are Apache-2.0.

Verified in a Colab L4 runtime on CPU through the public `trycloudflare` URL. `int8` was tested with all five Japanese voices and `int4` with `Yuki` and `Haruto`; `Eleanor` was tested in English with both. The first launch took about 99 seconds. Requests for about 4 seconds of Japanese audio took 3–5 seconds, and the first English request took about 17 seconds. At `speed=1.0`, Whisper large-v3-turbo transcripts of the Japanese-only inputs matched apart from homophones. “Google Colab” inside a Japanese sentence was not intelligible, and at `speed=1.5` some words were transcribed differently. Other languages have not been tested.

### KittenTTS-2

[KittenML/kitten-tts-2](https://huggingface.co/KittenML/kitten-tts-2) is a 1.7B speech language model. It writes S3 codec tokens, and the Chatterbox-Turbo s3gen decoder (`ResembleAI/chatterbox-turbo`, MIT) turns them into 24 kHz audio. It ships 115 built-in voices in 16 languages, four of them Japanese, and can clone a voice from a 5–30 s reference clip. The wrapper installs `kittenml==0.9.7` (Apache 2.0) and pins the model repo to a fixed revision. It downloads only the files the selected weight packing and decoder need, not the repo's llama.cpp bundle. This engine is separate from `KittenTTS`, which runs the English-only v0.8 ONNX models.

Verified on Colab L4 through the trycloudflare URL. The server used about 5.1 GB of VRAM. A 43-character Japanese sentence (about 8 s of audio) took 11–13 s to generate, and a Whisper large-v3-turbo transcript of each of the four Japanese voices matched the input text. `clone` worked with and without `--kitten-tts2-prompt-text`. Without it, the first `clone` request took about 37 s because of the Whisper large-v3 download, and VRAM rose to about 9.4 GB.

- **`voice`**: `default` maps to `--kitten-tts2-default-voice`. The wrapper default is `JapaneseAnimeHeroine`; upstream's own default is `Bruno`. Any name listed by `/v1/voices` is accepted, for example `JapaneseGrandma`, `JapaneseSalarymanApology`, `JapaneseTrainConductor`, `Bruno`, or `Claire`. `clone` uses `--kitten-tts2-prompt-wav` and returns 400 when no reference clip is configured.
- **Reference transcript**: pass it with `--kitten-tts2-prompt-text`. When it is empty, upstream transcribes the clip with Whisper large-v3 on the first `clone` request, which adds a large download.
- **Text normalization**: the upstream normalizer is tuned for English, and the model card recommends turning it off for other languages. The wrapper applies it only when the input is plain ASCII. Send `"normalize": true` or `false` to override.
- **Request fields**: besides the OpenAI fields, `preset` (`stable` / `expressive`), `seed`, and `normalize` are accepted. `speed` other than 1.0 returns 400, and the output is WAV only.
- **Weights and decoder**: `--kitten-tts2-weights` selects the LM packing: `packed` (954 MB, lossless, default), `emb4` (469 MB, lossy embedding), or `full` (3.5 GB, bf16). `--kitten-tts2-decoder student_w4` uses a 39 MB quantized decoder that trades some fidelity for size.
- **Watermark**: the upstream `kittenml` runtime does not apply an audio watermark. It lists `resemble-perth` as a dependency but never calls it, and it uses only Chatterbox's s3gen decoder, not the Chatterbox generation path that applies Perth. This wrapper neither adds nor removes a watermark.
- **License**: the code is Apache 2.0 and the weights use the Stellon Labs Community License. Research and non-commercial use are free. Commercial use requires registering with Stellon Labs, and the license ends once you or your affiliates exceed USD 1M in annual revenue or in total funding. Distribution must include the license, the notice text, and a "Powered by KittenML" display. Outputs may not be used to train or distill other models. The `speaker/` embedding model is MIT.

### Sine-Wave-TTS

[shinshin86/sine-wave-tts](https://github.com/shinshin86/sine-wave-tts) turns Japanese text into deterministic beeping sine-wave tones for robots, mascots, and game characters. It follows Japanese readings and accents through Kuromoji and outputs 44.1 kHz mono 16-bit WAV. It runs entirely on CPU, downloads no model weights, and pins the upstream `v0.1.0` tag by default.

This engine is **electronic vocalization, not intelligible human speech**: listeners cannot recover the words from the audio alone. The OpenAI `voice` value combines one of five speakers (`default`, `chirpy`, `deep`, `robotic`, `songful`) with one of seven emotions (`neutral`, `joy`, `sad`, `angry`, `surprise`, `calm`, `fear`) as `speaker:emotion`, for example `chirpy:joy`. The same text and settings always produce the same sound.

The upstream Node.js server already implements `/v1/audio/speech`; this project adds a thin compatibility wrapper for the shared root and `/v1/voices` endpoints. WAV and raw 44.1 kHz mono 16-bit PCM are supported. License: MIT; there are no model weights.

### Serifu-TTS

[Serifu-TTS](https://huggingface.co/erlidev/serifu-tts/blob/543ccd5c647bf3d3bd1caba38d334b9536131ab6/README.md) reads Japanese on CPU with ONNX Runtime. No GPU is required. Choose `Shiori` (default), `Nagi`, `Koharu`, `Rin`, `Toya` or `Gen` with `SERIFU_TTS_DEFAULT_VOICE`. Omitting `voice` or sending `default` uses that setting.

- Set `SERIFU_TTS_SEED` to a non-negative integer (default 0). The API accepts `speed` from 0.5 to 2.0 and returns 24 kHz mono WAV. Voice cloning and emotion control are unavailable.
- The [reference implementation](https://huggingface.co/erlidev/serifu-tts/blob/543ccd5c647bf3d3bd1caba38d334b9536131ab6/reference/serifu_voice.py) estimates readings and pitch accents for sentences. Its separate Python `word()` method supports explicit readings and pitch accents for individual words. The speech endpoint uses `sentence()` and `say()`. Upstream notes that unfamiliar kanji and Latin words can be misread and lower voices may sound rough. A Latin word missing from the dictionary, such as “Colab”, returns HTTP 400 naming the word. Write it in kana instead. The wrapper reads spaces and line breaks as pauses because the upstream code rejects them.
- The reading and accent networks require **`haqumei==0.12.4`**. This installer uses Python 3.12, NumPy 2.3.5, ONNX Runtime 1.24.4 and huggingface-hub 1.7.2.

Serifu TTS by erlidev, https://huggingface.co/erlidev/serifu-tts, CC BY-SA 4.0

The installer downloads the [upstream files](https://huggingface.co/erlidev/serifu-tts/blob/543ccd5c647bf3d3bd1caba38d334b9536131ab6/LICENSE) unchanged. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) covers all files in that repository, including the reference code and weights, except `models/decoder.onnx`. Commercial use is allowed. Credit the source, indicate changes and share modified versions under the same license. The decoder by Aratako is MIT. Include its copyright and permission notices with copies or substantial portions. The upstream license and model card do not specify whether attribution or ShareAlike applies to every generated recording.

Verified in a Colab L4 runtime on CPU through the public `trycloudflare` URL. All six voices and `speed=1.5` returned 24 kHz WAV. The first launch took about 35 seconds and requests for 5–6 seconds of audio took 2–4 seconds. Whisper large-v3-turbo transcripts matched the input apart from homophones, including a date, a time, a decimal and “GoogleのAPI”. `clone`, an `emotion` field and unknown voices returned HTTP 400.

### Supertonic

An ultra-lightweight on-device TTS using [supertone-inc/supertonic](https://github.com/supertone-inc/supertonic) by Supertone Inc. The `supertonic-3` model (~99M params, ~305MB ONNX assets) supports 31 languages including English, Japanese, and Korean, plus a `na` fallback for unknown text. Runs entirely on CPU via ONNX Runtime (no GPU required). The wrapper loads the model on first request and caches voice styles between requests.

The `voice` parameter exposes the 10 built-in presets:

| voice | description |
|---|---|
| `M1` – `M5` | Male presets (M1: upbeat / M2: deep / M3: authoritative / M4: gentle / M5: warm storyteller) |
| `F1` – `F5` | Female presets (F1: calm / F2: cheerful / F3: announcer / F4: confident / F5: gentle) |
| `default` | Alias for `--supertonic-default-voice` (defaults to `M1`) |

Voice cloning is **not** supported by the public Python SDK — cloned voices are produced through Supertone's separate Voice Builder service. Requesting `voice=clone` returns a 4xx with a clear message.

Supertonic-3 needs a language hint at synthesis time. OpenAI's `/v1/audio/speech` schema has no `language` field, so the wrapper accepts an extra `language` field in the JSON body. When `language` is omitted, the wrapper auto-detects the script (Hiragana/Katakana/CJK → `ja`, Hangul → `ko`) and otherwise falls back to `--supertonic-default-lang` (`en`). Use `"na"` for text whose language is unknown.

License: **code MIT** (https://github.com/supertone-inc/supertonic), **weights OpenRAIL-M** (https://huggingface.co/Supertone/supertonic-3). Commercial use is permitted; use-based ethical restrictions apply (no impersonation, deepfakes, defamation, etc. — see the OpenRAIL-M license text for the full list).

### Voxtral-TTS

A multilingual TTS using [mistralai/Voxtral-4B-TTS-2603](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603). A 4B-parameter model supporting 9 languages: English, French, Spanish, German, Italian, Portuguese, Dutch, Arabic, and Hindi. It includes 20 preset voices and supports multiple formats such as wav / mp3 / flac / aac / opus. The backend uses vLLM + vllm-omni. A GPU runtime (VRAM 16GB or more) is required. Verified working on Colab A100 (40GB VRAM); may not work on the free-tier T4 (15GB) due to VRAM requirements. License: CC BY-NC 4.0 (non-commercial only).

### Sarashina-TTS

A Japanese-centric TTS using [sbintuitions/sarashina2.2-tts](https://huggingface.co/sbintuitions/sarashina2.2-tts) by SB Intuitions. An 0.8B-parameter LLM-based TTS supporting Japanese (primary) and English, with zero-shot voice cloning support. Default Hugging Face model: `sbintuitions/sarashina2.2-tts`. The HuggingFace transformers backend needs ~6GB VRAM (a Colab T4 fits); the optional vLLM backend (`--sarashina-use-vllm`) needs more VRAM but is faster. Generated audio is 24 kHz and contains an inaudible SilentCipher watermark by default — per the upstream model terms, do not remove it. **License: Sarashina Model NonCommercial License Agreement (commercial use prohibited).**

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | Plain TTS without any reference audio (no zero-shot cloning). |
| `clone` | Zero-shot voice cloning. Only available when both `--sarashina-prompt-wav` and `--sarashina-prompt-text` are configured. The transcript must match the reference audio. |

For voice cloning, only use reference audio you have rights to (consent of the speaker).

### F5-TTS

A zero-shot voice cloning TTS using [SWivid/F5-TTS](https://github.com/SWivid/F5-TTS). It mimics the voice quality of a reference audio to generate speech. Uses the default reference audio bundled with the package (English female). To use a Japanese model, specify a community-provided Japanese checkpoint with `--f5tts-ckpt-file` / `--f5tts-vocab-file`. A GPU runtime (T4 or higher) is required. License: code MIT / model CC-BY-NC.

### Chatterbox

This integration now defaults to Resemble AI's [Chatterbox Multilingual V3](https://github.com/resemble-ai/chatterbox), the current 0.5B general-purpose multilingual checkpoint. V3 retains the 23-language coverage (including Japanese, English, Chinese, French, German, Spanish, and Korean) while improving speaker similarity, naturalness, and stability and reducing unwanted continuation or repetition compared with V2. Set `CHATTERBOX_T3_MODEL="v2"` only when legacy comparison is needed. The V3 API is newer than PyPI `0.1.7`, so the installer pins a reviewed official GitHub commit instead of following `master`.

The default language is `ja` (Japanese). When `--chatterbox-prompt-wav` is provided, the `clone` voice becomes available and uses the reference audio. A GPU runtime is recommended. In our Colab L4 validation, the Chatterbox process used 3,606 MiB after a synthesis request; actual usage depends on the hardware, software stack, and input. Every generated file retains Resemble AI's imperceptible Perth watermark. License: MIT for both the code and V3 weights.

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | Plain TTS without any reference audio. |
| `clone` | Zero-shot voice cloning. Only available when `--chatterbox-prompt-wav` is configured. |

For voice cloning, only use reference audio you have rights to (consent of the speaker).

### ZeroTTS

[ZeroTTS](https://github.com/zeroweight-ai/ZeroTTS) is a lightweight Vietnamese TTS runtime built on ONNX Runtime and designed for real-time CPU inference. It downloads approximately 900 MB of FP32 weights and produces 48 kHz audio. The wrapper exposes the bundled speaker-latent presets through the OpenAI `voice` parameter; `maichi` is the default, and the current list is available from `/v1/voices`.

Despite the upstream project's zero-shot positioning, the public Python package cannot create a new voice from reference audio because its voice encoder is not released. It can only load shipped or separately obtained voice packs, so this integration intentionally provides no `clone` option. The model is built for Vietnamese and supports English words embedded in Vietnamese text, but it is not evaluated as a general English TTS system. Long paragraphs should be split into short utterances. The CPU/ONNX path was verified on Colab: the public `trycloudflare` endpoint returned HTTP 200 with a valid 48 kHz mono WAV, and `/v1/voices` returned all eight bundled presets.

Code and weights are MIT-licensed; the bundled MOSS-Audio-Tokenizer-Nano decoder is Apache-2.0. Do not use the model to impersonate someone or deceive listeners, and disclose synthetic speech where a listener could reasonably assume it is real.

### Zonos

A multilingual TTS using [Zyphra/Zonos](https://github.com/Zyphra/Zonos). Supports English, Japanese, Chinese, French, and German with zero-shot voice cloning. Default model: `Zyphra/Zonos-v0.1-transformer` (Apache 2.0). Phonemization is done by `espeak-ng`, which is installed automatically. The wrapper uses the bundled `assets/exampleaudio.mp3` as the default speaker reference; supplying `--zonos-prompt-wav` enables a `clone` voice with your own reference audio. A GPU runtime is required (VRAM 6GB+, T4 OK). The optional Hybrid backbone needs an Ampere or newer GPU and additional `mamba-ssm` deps; the Transformer backbone is used by default for portability. License: Apache 2.0 (code and weights).

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | Uses the bundled reference audio shipped in the upstream repo. |
| `clone` | Zero-shot voice cloning. Only available when `--zonos-prompt-wav` is configured. |

For voice cloning, only use reference audio you have rights to (consent of the speaker).

### ZONOS2

Zyphra's latest TTS, [Zyphra/ZONOS2](https://github.com/Zyphra/Zonos2). A Mixture-of-Experts backbone generates DAC tokens from NeMo-normalized UTF-8 bytes conditioned on an ECAPA-TDNN speaker embedding, trained on 6M+ hours of multilingual speech. It supports 41 languages across three tiers (tier-1: English, Mandarin Chinese, Japanese) with high-fidelity zero-shot voice cloning. Default model: `Zyphra/ZONOS2`.

Unlike the in-process Zonos v0.1 engine, ZONOS2 only ships a high-performance inference server built on [Mini-SGLang](https://github.com/sgl-project/mini-sglang). The installer clones the repo, runs `uv sync` to build the project environment, and launches `uv run python -m zonos2` as a backend on `--zonos2-backend-port` (default 5003). A thin OpenAI-compatible proxy then forwards `/v1/audio/speech` to the backend's `/tts/generate` endpoint and wraps its raw 44.1 kHz float32 PCM stream into WAV.

**A GPU with compute capability sm_80+ is required** (L4, A100). The backbone depends on `flashinfer` / `sgl_kernel` / `cutlass` kernels, so T4 (sm_75) does not work. The first launch is slow: `uv sync` fetches the GPU kernel wheels and the model weights download on first generation.

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | Uses a bundled reference voice (`default_voices/<--zonos2-default-ref>`, e.g. `AmericanFemale.mp3`). The model clones it cross-lingually, so it can speak Japanese with `--zonos2-language ja`. |
| `clone` | Zero-shot voice cloning. Only available when `--zonos2-prompt-wav` is configured. |

`--zonos2-accurate-mode` (default on) favors a closer voice match; disable it (`--zonos2-no-accurate-mode`) for a more expressive read. Set `--zonos2-seed` to a non-negative value for reproducible output. For voice cloning, only use reference audio you have rights to (consent of the speaker). License: code is MIT (pyproject), weights are Apache 2.0 (HF model card) — both allow commercial use.

### ZONOS3-Mini

Zyphra's ZONOS3-Mini supports 43 languages, including Japanese. This wrapper loads the official Transformers checkpoint with its bundled ZAC-1 decoder and MECT-B2 speaker encoder. Use a Colab L4 with native CUDA bfloat16 support. The first launch downloads about 2.4 GB of model weights. [Model card and language codes](https://huggingface.co/Zyphra/ZONOS3-Mini-hf)

`/v1/audio/speech` returns 44.1 kHz mono PCM WAV. Use `voice="default"` for the bundled Savannah voice. To clone a voice, set `--zonos3-mini-prompt-wav` to a reference file you have permission to use, then send `voice="clone"`. The speaker encoder uses up to the first 60 seconds of the clip. Requests for `clone` without a reference file return HTTP 400.

`--zonos3-mini-language` selects the text normalization language and defaults to `ja`. Use `--zonos3-mini-speaking-rate` to condition the pace in UTF-8 bytes per second (0 leaves it unset). Keep the request's `speed` at 1.0. Raising `--zonos3-mini-speaker-cfg-scale` above 1 strengthens voice conditioning at the cost of an extra model pass per step.

On Colab L4, first launch took about 71 seconds and the running engine used about 2.9 GB of VRAM. The public `trycloudflare` endpoint returned 44.1 kHz WAV for Japanese and English with `voice="default"` and for `clone` with a reference WAV. Requests for `clone` without a reference, an unknown voice, or a `speed` other than 1.0 returned HTTP 400. Non-default speaking-rate and speaker-CFG settings and T4 remain untested.

### OuteTTS

A lightweight multilingual TTS using [edwko/OuteTTS](https://github.com/edwko/OuteTTS). Supports many languages including Japanese, with two model sizes (`0.6B` and `1B`) and multiple backends (`HF` for transformers, `LLAMACPP` for GGUF). Voice cloning is exposed via `--outetts-prompt-wav` (and an optional `--outetts-prompt-text` transcript). The default voice uses one of the bundled built-in speaker profiles, configurable via `--outetts-default-speaker` (e.g., `EN-FEMALE-1-NEUTRAL`). For best Japanese results, create a Japanese speaker profile from a reference clip with `clone`. Runs on CPU or GPU.

**License (depends on model size):**

| Model | Code | Weights | Commercial use |
|---|---|---|---|
| `OuteAI/OuteTTS-1.0-0.6B` | Apache 2.0 | Apache 2.0 | OK |
| `OuteAI/Llama-OuteTTS-1.0-1B` | Apache 2.0 | CC-BY-NC-SA-4.0 + Llama 3.2 Community License | **Not allowed** |

The default model size in this wrapper is `0.6B` (Apache 2.0). If you switch to `1B`, the weights become non-commercial.

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | Plain TTS using the built-in speaker profile selected by `--outetts-default-speaker`. |
| `clone` | Voice cloning. Only available when `--outetts-prompt-wav` is configured. |

For voice cloning, only use reference audio you have rights to (consent of the speaker).

### Dia

A dialogue-oriented TTS using [nari-labs/dia](https://github.com/nari-labs/dia). The 1.6B-parameter model generates multi-speaker conversations in a single pass via `[S1]` / `[S2]` speaker tags directly in the prompt. English-only at the moment. The wrapper automatically prepends `[S1]` if your input has no speaker tag, so plain text still works for single-speaker TTS. Default model: `nari-labs/Dia-1.6B-0626`. With `--dia-prompt-wav` and `--dia-prompt-text`, the `clone` voice becomes available and conditions on a reference clip. A GPU runtime is recommended (VRAM ~4.4GB at float16/bfloat16, ~7.9GB at float32). License: Apache 2.0 (code and weights).

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | Plain TTS without any reference. Use `[S1]` / `[S2]` tags in `input` for multi-speaker dialogue. |
| `clone` | Voice cloning. Only available when both `--dia-prompt-wav` and `--dia-prompt-text` are configured. |

For voice cloning, only use reference audio you have rights to (consent of the speaker).

### Kyutai-TTS

A streaming TTS using [kyutai-labs/delayed-streams-modeling](https://github.com/kyutai-labs/delayed-streams-modeling) — Kyutai Labs' English / French TTS built on the Delayed Streams Modeling (DSM) framework. The default model is `kyutai/tts-1.6b-en_fr` (1.6B parameters, English + French). Voices are loaded from a separate Hugging Face voice repository (default `kyutai/tts-voices`); the wrapper looks up `KYUTAI_VOICE` (default `expresso/ex03-ex01_happy_001_channel1_334s.wav`) inside that repo for the `default` voice. When `--kyutai-prompt-wav` is provided (a local `.wav` or pre-extracted `.safetensors` voice cache), the `clone` voice becomes available; you can also pass any voice path inside the voice repo directly as the `voice` parameter. A GPU runtime is recommended (CUDA, VRAM ~6GB). Japanese is **not** supported. License: code is MIT (Python) / Apache 2.0 (Rust); model weights are CC-BY-4.0.

### Pokka

[Pokka](https://huggingface.co/bgub/pokka/blob/b446ce463298e0b45565b8885c6ab5d74b5e141e/README.md) runs on CPU with 25 languages and 40 built-in voices. Set `POKKA_VARIANT` to `pokka` (default) or `mini` (15 languages, 30 voices). Both support Japanese with `ja` (male, default) and `ja-f` (female).

- Set `POKKA_LANGUAGE` or pass `language` per request. The [language table](https://huggingface.co/bgub/pokka/blob/b446ce463298e0b45565b8885c6ab5d74b5e141e/docs/languages.md) lists the codes for each model. The final ten language and voice options (`tr` through `bn`) require the full model.
- Omitting `voice` or sending `default` uses `POKKA_DEFAULT_VOICE`. When that setting is also `default`, Pokka selects the preset for the requested language. `GET /v1/voices` lists presets, sources and licenses for the loaded model.
- For `clone`, set `POKKA_PROMPT_WAV` at startup to a local recording you have permission to use. Use 3–5 seconds of clear speech. No transcript is needed. Anyone with the public URL can use the cloned voice. Set `EXPOSE_PUBLIC_URL=False` if you do not need the tunnel.
- Output is 24 kHz mono WAV at `speed=1.0`. The installer uses Python 3.12 and `pokka-tts[cjk]` 1.0.8 with the Rust CPU backend. [Japanese pronunciation](https://github.com/bgub/pokka/blob/6a4f6f812abaf599062b551a53387ab70b23e760/pokka/frontend/cjk.py) uses Open JTalk full-context labels with a kana fallback. The `pyopenjtalk-plus` 0.4.1.post11 wheel includes its [custom dictionary based on mecab-naist-jdic](https://github.com/tsukumijima/pyopenjtalk-plus/tree/a55a62281b9e091cc3f7754747c5be36ef882040/pyopenjtalk/dictionary).

[Code](https://github.com/bgub/pokka/blob/6a4f6f812abaf599062b551a53387ab70b23e760/LICENSE) and [weights](https://huggingface.co/bgub/pokka/blob/b446ce463298e0b45565b8885c6ab5d74b5e141e/LICENSE) are Apache-2.0. [Kyutai Mimi](https://huggingface.co/kyutai/mimi) is CC-BY-4.0. For commercial use and redistribution, check the [preset credits and terms](https://huggingface.co/bgub/pokka/blob/b446ce463298e0b45565b8885c6ab5d74b5e141e/docs/voice-attribution.md) and retain the required notices and attribution. Presets use CC0-1.0, CC-BY-4.0 or Apache-2.0. Both Japanese sources are CC-BY-4.0, Google FLEURS-R (speaker 1615) for `ja` and Lami’s Lux Japanese Speech Corpus for `ja-f`.

Verified in a Colab L4 runtime on CPU through the public `trycloudflare` URL. The full model and Mini both returned 24 kHz WAV for `ja`, `ja-f`, the default English voice and `clone`. The full model launched in about 28 seconds. Requests for 5–6 seconds of audio took 3–5 seconds. Whisper large-v3-turbo transcripts matched the input apart from homophones. File paths as `voice`, other speeds and languages missing from Mini returned HTTP 400. Languages other than Japanese and English have not been tested.

### Pocket-TTS

An ultra-lightweight CPU TTS using [kyutai-labs/pocket-tts](https://github.com/kyutai-labs/pocket-tts) — Kyutai Labs' 100M-parameter on-device TTS that runs at ~6× real-time on a MacBook Air M4 using only 2 CPU cores. GPU is **not** required. Default Hugging Face model: `kyutai/pocket-tts`; voices are sourced from `kyutai/tts-voices`. Six language models are available (`english` / `english_2026-01` / `english_2026-04` / `french_24l` / `german_24l` / `italian` / `portuguese` / `spanish_24l`); pick one via `--pocket-language`. The default voice uses the `POCKET_DEFAULT_SPEAKER` preset (default: `alba`); supplying `--pocket-prompt-wav` enables a `clone` voice from your own audio file or a `.safetensors` voice cache. The 21 built-in preset names (`alba`, `anna`, `charles`, …) can also be passed directly as the `voice` parameter. License: code is MIT, model weights are CC-BY-4.0; **individual voice licenses vary** (see [kyutai/tts-voices](https://huggingface.co/kyutai/tts-voices)). **Prohibited use:** voice impersonation or cloning without explicit and lawful consent, and disinformation, are explicitly forbidden by the upstream terms.

### Phonon

Gradium's [Phonon 31M English](https://huggingface.co/gradium/phonon-31m-en) runs on CPU with the official `ptts` runtime. The pinned Q8 weights are about 64.5 MB and download on first use without a Hugging Face token. The engine returns 24 kHz mono PCM WAV.

Use `voice="default"` for the bundled speaker and keep `speed` at 1.0. Before launching the Colab cell, set `TEST_TEXT` to an English sentence for the smoke test. The sampling temperature defaults to `0.3` and can be set with `PHONON_TEMPERATURE` or `--phonon-temperature`.

On Colab, first launch took about 19 seconds. The engine ran on CPU with no GPU process. The public `trycloudflare` endpoint returned 24 kHz WAV for English with `voice="default"`. A `clone` request returned HTTP 400.

### Spark-TTS

A bilingual zero-shot voice cloning TTS using [SparkAudio/Spark-TTS](https://github.com/SparkAudio/Spark-TTS). The 0.5B-parameter Qwen2.5-based LLM-TTS supports **English and Chinese** (Japanese is **not** supported), with two generation modes: voice cloning from a reference clip, or controllable generation by gender / pitch / speed without any reference. Output is 16 kHz mono WAV. A GPU is recommended (VRAM ~4GB).

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | Plain TTS without any reference. Uses the configured `--spark-default-gender` (`male` / `female`), `--spark-default-pitch` (`very_low` / `low` / `moderate` / `high` / `very_high`), and `--spark-default-speed` (same five levels). |
| `clone` | Zero-shot voice cloning. Requires `--spark-prompt-wav`. `--spark-prompt-text` (optional transcript) improves quality when supplied. |

For voice cloning, only use reference audio you have rights to (consent of the speaker).

**License caveat:** code is Apache 2.0, but **the `Spark-TTS-0.5B` weights are CC BY-NC-SA 4.0 (non-commercial only)** because of training-data license constraints — the weights were previously Apache 2.0 and were re-licensed by upstream. Use the same way you would treat Sarashina-TTS / OuteTTS 1B / Voxtral-TTS in this repository: research and personal use are fine, commercial use is not allowed. The upstream model card also warns against unauthorized voice cloning, impersonation, fraud, and illegal use.

### Orpheus-TTS (currently not working — HF-gated weights)

Intended to use [canopyai/Orpheus-TTS](https://github.com/canopyai/Orpheus-TTS) by Canopy Labs — an English LLM-TTS built on `meta-llama/Llama-3.2-3B-Instruct` and served via vLLM through the `orpheus-speech` package. The default checkpoint `canopylabs/orpheus-tts-0.1-finetune-prod` ships with 8 English voices: `tara`, `leah`, `jess`, `leo`, `dan`, `mia`, `zac`, `zoe`. Output is 24 kHz mono WAV. Japanese is **not** supported.

**Why it does not work out-of-the-box on Colab:** the underlying weights repo `canopylabs/orpheus-3b-0.1-ft` is a **gated Hugging Face repository**, because the model is fine-tuned from Meta's `Llama-3.2-3B-Instruct` (Llama 3.2 Community License). With no token configured, vLLM fails at model load with:

```
OSError: You are trying to access a gated repo.
Access to model canopylabs/orpheus-3b-0.1-ft is restricted. You must have access to it and be authenticated to access it.
```

**To make it work, you must do all of the following before running the cell:**

1. Sign in to Hugging Face and request access to **both** repos. Acceptance is usually instant once you fill in the form:
   - <https://huggingface.co/canopylabs/orpheus-3b-0.1-ft>
   - <https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct>
2. Read and **agree to the Llama 3.2 Community License** on the Meta repo. The license restricts use cases (e.g. no use against Meta's Acceptable Use Policy) and applies regardless of the Apache-2.0 tag on the Orpheus repo itself.
3. Create a Hugging Face access token at <https://huggingface.co/settings/tokens> and set it as the `HF_TOKEN` environment variable. A Colab Secret alone is not enough; follow [Engines that need a Hugging Face token](#engines-that-need-a-hugging-face-token).

The wrapper pins `vllm==0.7.3` (newer 0.7.x has a regression that breaks Orpheus' streaming generator) and creates a Python 3.12 venv (`xgrammar==0.1.11` has no cp313 wheel). A GPU is required — L4 / A100 recommended (VRAM ~10–12GB for the 3B weights plus vLLM KV cache).

**License (when access is granted):** code is Apache 2.0. The weights repo is tagged Apache 2.0, but in practice the **Llama 3.2 Community License** also applies because the model is fine-tuned from `Llama-3.2-3B-Instruct` (same situation as OuteTTS 1B). Always read both licenses before any commercial use.

### OpenVoice-V2 (currently not working)

Intended to use [myshell-ai/OpenVoice](https://github.com/myshell-ai/OpenVoice) V2 — a two-stage voice cloning TTS that first synthesises base speech with MeloTTS, then runs a ToneColorConverter (V2 checkpoints) to match the timbre of a reference clip. Both the code and the weights are MIT, so commercial use is allowed.

**Why it fails on Colab today**: OpenVoice's `pyproject.toml` hard-pins `faster-whisper==0.9.0`, which transitively pins `av>=10.dev0,<11.dev0`. The 10.x line of `av` does not have wheels for Python 3.13 (Colab's current default) and its Cython source no longer compiles against Cython 3.x:

```
av/logging.pyx:216:22: Cannot assign type 'const char *(void *) except?
NULL nogil' to 'const char *(*)(void *) noexcept nogil'.
```

Pre-installing `faster-whisper>=1.0` (which has `av==17.x` with py3.13 wheels) does not help — uv respects OpenVoice's pin and downgrades back to 0.9.0. Working around it would require `--no-deps` plus reconstructing the entire OpenVoice + MeloTTS dependency tree by hand, which sweeps in the standalone `MeloTTS` engine's own Rust-toolchain breakage as well.

The wrapper code is kept in tree so OpenVoice V2 can be reactivated once upstream relaxes its pins. **License (when working):** MIT for both code and weights (since April 2024).

### VibeVoice-Realtime

[microsoft/VibeVoice-Realtime-0.5B](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B) is the lightweight single-speaker streaming variant of [microsoft/VibeVoice](https://github.com/microsoft/VibeVoice). Its [pinned upstream model card](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B/blob/6bce5f06044837fe6d2c5d7a71a84f0416bd57e4/README.md) reports roughly 300 ms to first audible speech on the native streaming path (hardware dependent). It accepts streaming text internally and supports robust long-form generation up to about 10 minutes. This OpenAI-compatible wrapper returns a completed WAV response rather than exposing the upstream WebSocket streaming protocol, so that first-audible figure is not a latency measurement of this wrapper.

The engine uses Microsoft's precomputed `.pt` prompt caches. `voice="default"` selects `VIBEVOICE_DEFAULT_SPEAKER`; any ID from `/v1/voices` can be passed directly. The default is the experimental Japanese preset `jp-Spk1_woman`. Custom reference audio and voice cloning are intentionally unavailable in this release, as are multi-speaker synthesis and speed control. English is the supported language; Japanese, German, French, Italian, Korean, Dutch, Polish, Portuguese and Spanish presets are experimental and may behave unpredictably. The bundled Qwen2.5-0.5B tokenizer dependency is pinned separately; its files are Apache 2.0. The wrapper also includes the restricted-unpickler workaround proposed in [upstream PR #397](https://github.com/microsoft/VibeVoice/pull/397) for [PyTorch compatibility issue #392](https://github.com/microsoft/VibeVoice/issues/392), retaining an allowlist instead of trusting arbitrary pickle globals.

Code and weights are marked MIT, but the model card limits intended use to research and development and places voice impersonation without recorded consent, disinformation, low-latency voice conversion, safeguard circumvention and unsupported languages out of scope. Microsoft does not recommend commercial or real-world deployment. Generated audio includes an audible AI-generation disclosure and an imperceptible provenance watermark; do not remove or bypass them.

### OmniVoice

[k2-fsa/OmniVoice](https://github.com/k2-fsa/OmniVoice) is a 0.6B diffusion-language-model-style TTS supporting more than 600 languages, including Japanese. It provides three modes: `auto` (no reference), `design` (speaker attributes such as gender, age, pitch, accent or whisper), and `clone` (a 3–10 second reference clip plus transcript). The installer pins source commit `38e992b` and model revision `c5fdb5c`, downloads the ungated checkpoint without `HF_TOKEN`, and creates a Python 3.12 environment with PyTorch 2.8.0/CUDA 12.8. GPU is recommended; the wrapper also has a CPU path, although generation will be much slower.

The OpenAI `voice` parameter exposes `auto` by default. Set `--omnivoice-instruct` to enable `design`; set both `--omnivoice-prompt-wav` and `--omnivoice-prompt-text` to enable `clone`. `--omnivoice-language` defaults to `ja`; providing the language improves performance over automatic language-agnostic inference. `speed` supports 0.5–1.5, while diffusion quality/cost is controlled with `--omnivoice-num-steps` (32 by default) and `--omnivoice-guidance-scale` (2.0). Voice design was trained mainly on Chinese and English and may be unstable in other languages. Only clone voices for which you have explicit permission.

**License warning:** the repository code is Apache-2.0, but the primary OmniVoice weights are **CC-BY-NC** because of training-data constraints such as Emilia, so commercial use is not allowed. The checkpoint also bundles a Higgs Audio 2 tokenizer under the **Boson Higgs Audio 2 Community License**: redistribution/attribution obligations apply, annual active users above 100,000 require an expanded Boson license, and its outputs may not be used to improve another LLM. The embedded tokenizer model card itself does not declare a license, so the bundled `audio_tokenizer/LICENSE` is the authoritative notice for that component.

Verified end-to-end on Colab L4 from the pushed feature branch: the public trycloudflare `/v1/audio/speech` endpoint returned a valid 24 kHz mono WAV, used about 2.35 GB of GPU memory, and the Japanese test sentence was transcribed exactly by Whisper.

### FireRedTTS2

[FireRedTeam/FireRedTTS2](https://github.com/FireRedTeam/FireRedTTS2) is a 1.5B long-form streaming TTS for monologues and context-aware dialogue with up to four speakers. It supports English, Chinese, Japanese, Korean, French, German and Russian, including cross-lingual/code-switching zero-shot cloning. The installer pins source commit `404f3f6` and model revision `4af3f5c`, uses the upstream-recommended Python 3.11 + PyTorch 2.7.1/CUDA 12.6 stack, and loads the LLM in bf16 by default.

`--fireredtts2-generation-mode monologue` (default) downloads the 8.27 GB pretrain checkpoint and exposes `voice="random"`; supplying both `--fireredtts2-prompt-wav` and `--fireredtts2-prompt-text` also enables `voice="clone"`. `dialogue` instead downloads the separate 8.27 GB post-train checkpoint and accepts `[S1]` through `[S4]` tags in `input`; untagged input is treated as `[S1]`. In both modes the shared codec adds about 4.30 GB of download, and output is 24 kHz mono WAV. The two large mode checkpoints are fetched selectively rather than downloading the full 20.8 GB model repository. `speed` is not exposed upstream; temperature and top-k are configurable.

Code, weights and the bundled Qwen2.5-1.5B tokenizer are Apache-2.0. However, the upstream usage disclaimer says the zero-shot voice-cloning capability is solely for academic research and prohibits illegal use. Treat `clone` as research-only unless FireRedTeam clarifies otherwise, and only use reference audio with the speaker's explicit consent.

Verified end-to-end on Colab L4 from the pushed feature branch. The public trycloudflare `/v1/audio/speech` endpoint returned a 24 kHz mono WAV, the model used about 8.8 GB of GPU memory, and a 5.36-second Japanese sample was generated in 11.44 seconds after warm-up. Whisper recovered the sentence with one word-level error, and the WAV was also downloaded and played successfully on macOS.

### IndexTTS2

[index-tts/index-tts](https://github.com/index-tts/index-tts) is an English/Chinese zero-shot TTS that separates speaker identity from emotional expression. The wrapper pins source commit `90ca4d6` and `IndexTeam/IndexTTS-2` revision `740dcaf`, and also pins the required W2V-BERT, MaskGCT semantic codec, CAMPPlus and BigVGAN resources. It uses a dedicated Python 3.11 environment with PyTorch 2.8/CUDA 12.8; GPU fp16 is the default, while the upstream CPU path remains available but is expected to be much slower.

`voice="default"` uses `voice_01.wav` from the official IndexTTS2 demo Space at a fixed revision. Set `INDEXTTS2_PROMPT_WAV` and select `voice="clone"` to use a consented speaker reference. Emotion can be controlled independently with `INDEXTTS2_EMOTION_WAV`, a natural-language `INDEXTTS2_EMOTION_TEXT`, or an eight-value `INDEXTTS2_EMOTION_VECTOR` ordered as `[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]`. Requests can override text/vector control using `emotion_text`, `emotion_vector`, `emotion_weight`, and `emotion_random` extension fields. Only one emotion source is used at a time.

Although IndexTTS2 is presented as duration-controllable research, the official README explicitly says precise duration control is not enabled in the public release. This wrapper therefore rejects `speed` values other than `1.0` instead of claiming unsupported duration control.

**License warning:** the IndexTTS2 code and weights use the custom **Bilibili Model Use License**, not Apache-2.0. A separate license is required if the user or an affiliate exceeds 100 million monthly active users or RMB 1 billion annual revenue. The license must be retained with redistributed copies, restricts using the model or its outputs to improve other commercial AI models, and includes additional compliance and high-risk-use terms. The runtime also requires the `amphion/MaskGCT` semantic codec under **CC-BY-NC-4.0**, so the effective IndexTTS2 stack in this repository is **non-commercial**. Use only reference audio for which the speaker has given explicit consent.

Verified end-to-end on Colab L4 from the pushed feature branch. A public trycloudflare request with an emotion vector returned a valid 22.05 kHz, 16-bit mono WAV, used about 7.1 GB of GPU memory, and generated 5.06 seconds of speech in 10.15 seconds after warm-up. Whisper recovered the English test sentence correctly, and the WAV was also downloaded, inspected, and played successfully on macOS. The CPU path is provided by upstream but was not benchmarked in this verification.

### IndexTTS-2.5

[IndexTTS-2.5](https://huggingface.co/IndexTeam/IndexTTS-2.5) supports Japanese, English, Chinese, Spanish, and Arabic. It uses the upstream multilingual runtime and its bundled semantic codec.

Choose the language with `INDEXTTS25_LANGUAGE` in the form or `--indextts25-language` in the CLI. The default is `ja`. The Japanese text-processing path does not expand numbers or dates. Write them as they should be read aloud.

Use `voice="default"` with the official demo reference to try the engine. To use a recording you have permission to use, set `INDEXTTS25_PROMPT_WAV` and request `voice="clone"`. Requests for `clone` without a reference return HTTP 400. The API returns 22.05 kHz mono PCM WAV and accepts request `speed` values from 0.5 to 2.0.

On Colab L4, first launch took about 193 seconds and the running engine used about 5.9 GB of VRAM. The public `trycloudflare` endpoint returned 22.05 kHz WAV for Japanese with the default voice, a request at `speed=1.3`, and `clone` with a reference WAV. A clone request without a reference returned HTTP 400. Other languages and T4 remain untested.

The bilibili agreement applies to the upstream code and checkpoint, including the bundled codec. Section 2.2 requires a separate written license if you or an affiliate exceeded 100 million monthly active users in the previous calendar month or RMB 1 billion in revenue in the previous calendar year. The agreement also covers attribution, downstream distribution, use in other AI models, and high-risk uses. The upstream project asks users to contact `indexspeech@bilibili.com` for commercial use. [License](https://huggingface.co/IndexTeam/IndexTTS-2.5/blob/main/LICENSE) [Upstream project](https://github.com/index-tts/index-tts)

### Fish-Speech (currently not working)

A high-quality TTS using [fishaudio/fish-speech](https://github.com/fishaudio/fish-speech). Japanese is Tier 1 supported (highest quality) and it supports 80+ languages. It requires 24GB+ VRAM and targets A100/L4 GPUs, but on Colab the runtime crashes with OOM during model loading, so it currently does not work. License: Apache 2.0.

### CosyVoice2

A multilingual zero-shot voice cloning TTS using [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice). The 0.5B-parameter v2 checkpoint (`FunAudioLLM/CosyVoice2-0.5B`) supports 9 common languages — **Japanese**, English, Chinese, Korean, German, Spanish, French, Italian, Russian — plus 18+ Chinese dialects, with cross-lingual zero-shot cloning. The wrapper forces a **Python 3.10 venv** (`uv venv --python 3.10`) because upstream pins (`torch==2.3.1`, `openai-whisper==20231117`, `onnxruntime-gpu==1.18.0`, etc.) do not resolve under Colab's default Python 3.12. The repo is cloned with `--recursive` to pick up the `Matcha-TTS` submodule. A GPU is recommended (VRAM ~4GB).

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | Uses the bundled `asset/zero_shot_prompt.wav` reference (Chinese female) via `inference_cross_lingual`, which works regardless of input language. |
| `clone` | Zero-shot voice cloning with `--cosyvoice-prompt-wav`. If `--cosyvoice-prompt-text` is also set, calls `inference_zero_shot` (better quality when transcript matches); otherwise falls back to `inference_cross_lingual`. |

For voice cloning, only use reference audio you have rights to (consent of the speaker).

License: Apache 2.0 for both code (CosyVoice repo) and the `CosyVoice2-0.5B` weights (per the Hugging Face model card).

### CosyVoice3

The 0.5B-parameter [Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) checkpoint adds stronger content consistency, speaker similarity and prosody control to [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice). It supports Japanese, English, Chinese, Korean, German, Spanish, French, Italian and Russian, plus 18+ Chinese dialects. The wrapper pins both the upstream source and model revision and uses a separate Python 3.10 venv, so the existing CosyVoice2 engine remains unchanged.

The `voice` parameter exposes `default` (the bundled reference through cross-lingual inference) and `clone` (a reference supplied with `--cosyvoice3-prompt-wav`). Add `--cosyvoice3-prompt-text` for transcript-matched zero-shot cloning. `--cosyvoice3-instruct` enables V3 instruction control for characteristics such as emotion, speaking rate, volume, language or dialect. Only clone voices for which you have the speaker's consent.

**Japanese input note:** upstream requires Japanese text to be converted to **Katakana** before synthesis. The wrapper does not transliterate it automatically.

License: Apache 2.0 for the source code and model weights. The upstream README separately describes its examples as academic/demo material and includes a takedown request; review that disclaimer as well as the license before deployment.

### Bark

A text-prompted generative audio model from Suno using [suno-ai/bark](https://github.com/suno-ai/bark). Supports 13 languages (English, German, Spanish, French, Hindi, Italian, **Japanese**, Korean, Polish, Portuguese, Russian, Turkish, Simplified Chinese) and can produce non-verbal sounds (laughter, sighs, simple SFX). Voice presets follow the upstream Speaker Library naming `v2/<lang>_speaker_<n>` (10 speakers per language).

The full model needs ~12 GB VRAM; set `BARK_USE_SMALL_MODELS=True` (or `--bark-use-small-models`) to drop to ~8 GB. Generation is stochastic — the same input can yield different audio.

License: code & weights both MIT (commercially usable). The author labels Bark as research-oriented and acknowledges potential dual-use; use responsibly.

### ChatTTS

A conversational TTS from 2noise using [2noise/ChatTTS](https://github.com/2noise/ChatTTS). Designed for daily dialogue with expressive features (laughter, hesitation, pauses). EN / ZH only.

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | Reproducible speaker generated from `--chattts-seed` (default 2). Same seed yields the same speaker. |
| `random` | A fresh random speaker on every request via `chat.sample_random_speaker()`. |

**License caveat (important):** the code is **AGPL-3.0+** and the **weights are CC BY-NC 4.0**, so this engine is **research / educational use only — commercial use is not allowed**. The weights also contain intentional high-frequency noise added during training to discourage misuse, which slightly degrades audio quality.

### CSM-1B (Sesame Conversational Speech Model)

A conversational speech model from Sesame using [SesameAILabs/csm](https://github.com/SesameAILabs/csm). The architecture is a Llama-3.2-1B backbone plus an audio decoder that produces Mimi codec audio (the same codec lineage as Kyutai-TTS). EN only.

The wrapper forces a **Python 3.11 venv** because upstream pins `torch==2.4.0` / `torchtune==0.4.0` / `torchao==0.9.0`. It also sets `NO_TORCH_COMPILE=1` per upstream README. GPU recommended (VRAM ~6 GB).

**HF gated weights** — the model card requires accepting terms before downloads, and the Llama-3.2-1B base model is also gated under the Llama 3.2 Community License. To use it on Colab:

1. Visit `https://huggingface.co/sesame/csm-1b` and accept the conditions.
2. Visit `https://huggingface.co/meta-llama/Llama-3.2-1B`, accept the Llama 3.2 Community License.
3. Set the `HF_TOKEN` environment variable as described in [Engines that need a Hugging Face token](#engines-that-need-a-hugging-face-token).

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | Uses speaker_id `--csm-default-speaker` (default 0). |
| `speaker_<int>` | Direct speaker_id (e.g. `speaker_1`). |

License: code & CSM-1B weights are Apache 2.0. The Llama-3.2-1B base is under the Llama 3.2 Community License.

### MisoTTS

An 8B conversational speech model from Miso Labs using [MisoLabsAI/MisoTTS](https://github.com/MisoLabsAI/MisoTTS) with the `MisoLabs/MisoTTS` weights on Hugging Face. It is a **fork of Sesame CSM** — a Llama-style 8B backbone plus a ~300M audio decoder that produces Mimi codec audio at 24 kHz, so the API mirrors CSM (`load_miso_8b` / `Segment` / `generate(text, speaker, context, max_audio_length_ms, temperature, topk)`).

The wrapper forces a **Python 3.11 venv** because upstream reuses CSM's pinned stack (`torch==2.4.0` / `torchtune==0.4.0` / `torchao==0.9.0`, plus `moshi` and `silentcipher`). It sets `NO_TORCH_COMPILE=1` per the upstream run script. **Colab A100 is required** — the checkpoint is ~32 GB on disk (F32 `model.safetensors`) and loads as bf16 (~16 GB) which, together with the Mimi codec and activations, exceeds T4/L4 VRAM (the smaller Colab GPUs are expected to OOM).

**Tokenizer (no HF gating by default)** — `generator.py` hardcodes its text tokenizer as `AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")`, which is HF-gated; left as-is the engine fails at the first request with `OSError: gated repo ... 401`. To avoid the access-request gate, the wrapper redirects that load to an **ungated mirror that ships byte-identical tokenizer files** (`MISOTTS_TOKENIZER_REPO`, default [`unsloth/Llama-3.2-1B`](https://huggingface.co/unsloth/Llama-3.2-1B) — same 128k Llama 3 vocab and special-token ids, so token ids are identical and output is unchanged). This means **no `HF_TOKEN` and no license click-through are needed** to run it. The MisoTTS weights themselves are public. If you prefer the official source, set `--misotts-tokenizer-repo meta-llama/Llama-3.2-1B` after accepting the Llama 3.2 Community License at `https://huggingface.co/meta-llama/Llama-3.2-1B` and setting the `HF_TOKEN` environment variable as described in [Engines that need a Hugging Face token](#engines-that-need-a-hugging-face-token).

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | Uses speaker_id `--misotts-default-speaker` (default 0). |
| `speaker_<int>` | Direct speaker_id (e.g. `speaker_1`). |
| `clone` | Zero-shot voice cloning. Requires `--misotts-prompt-wav` (optionally `--misotts-prompt-text` as the reference transcript); returns 400 if no prompt wav is set. |

Like Sesame CSM, `generate()` embeds an **inaudible SilentCipher watermark** (`MISO_TTS_WATERMARK`) into every output to mark it as AI-generated. This watermark must not be removed.

License: the MisoTTS code & weights are both **Modified MIT** (a standard MIT license plus one clause — products with more than 50M monthly active users or more than $10M/month revenue must prominently display "Miso Labs" in the UI). Commercial use is otherwise permitted. Note that the Llama 3.2 tokenizer pulled in at runtime (whether from the ungated `unsloth/Llama-3.2-1B` mirror or the official `meta-llama/Llama-3.2-1B`) is governed by the **Llama 3.2 Community License** — using the ungated mirror skips the HF access-request gate, not the license itself, so the Llama 3.2 Community License still applies to the effective stack.

### StyleTTS2

A high-quality TTS using diffusion + adversarial training with large speech language models, by yl4579 ([yl4579/StyleTTS2](https://github.com/yl4579/StyleTTS2)). The wrapper uses the [sidharthrajaram/StyleTTS2](https://github.com/sidharthrajaram/StyleTTS2) pip package, which substitutes **gruut (MIT)** for the upstream **phonemizer (GPL-3.0)** to keep the dependency tree GPL-free.

EN only (gruut is English-focused). The wrapper uses a **Python 3.11 venv** to isolate the legacy pins from sidharthrajaram's package.

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | Random style sampled from diffusion (no reference audio). |
| `clone` | Voice cloning. Only available when `--styletts2-prompt-wav` is configured. |

`--styletts2-alpha` controls timbre similarity to the reference (0=full reference, 1=full sampling). `--styletts2-beta` controls prosody similarity. `--styletts2-diffusion-steps` and `--styletts2-embedding-scale` are upstream knobs for variation and emotion strength.

**License caveat:** code (both upstream and the pip fork) is MIT, but the LibriTTS pretrained checkpoint (`yl4579/StyleTTS2-LibriTTS`) is under a **custom license that requires disclosing the audio is synthesized**. Voice cloning requires explicit consent of the speaker.

### MaskGCT

A Masked Generative Codec Transformer TTS from Amphion ([open-mmlab/Amphion](https://github.com/open-mmlab/Amphion/tree/main/models/tts/maskgct)). Fully non-autoregressive, eliminating the explicit alignment step. Zero-shot voice cloning — every request needs a reference audio. EN / ZH (with optional `prompt_lang` / `target_lang` for other languages).

The wrapper sparse-checks-out only the `models/tts/maskgct`, `models/codec`, and `utils` paths from Amphion (the full repo is huge), and forces a **Python 3.10 venv** because upstream pins `torch==2.0.1` / `transformers==4.41.2` / `numpy==1.26.0`. Requires `espeak-ng` system package and the same `setuptools<70` pre-install trick as CosyVoice2 (transitive `openai-whisper==20231117` legacy setup.py needs `pkg_resources`).

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | Uses the bundled `models/tts/maskgct/wav/prompt.wav` (English female) shipped in the upstream repo. |
| `clone` | Voice cloning. Only available when both `--maskgct-prompt-wav` and `--maskgct-prompt-text` are configured. |

GPU required (VRAM ~10-12 GB).

**License caveat:** code is MIT, but the weights (`amphion/MaskGCT`) are under **CC BY-NC 4.0**, so this engine is **non-commercial only**.

### GPT-SoVITS

A few-shot voice cloning TTS from RVC-Boss using [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS). 5 seconds of reference audio is enough for zero-shot inference; 1 minute can be used for fine-tuning. Supports **Chinese, English, Japanese, Korean, Cantonese**. Multiple model versions (v1, v2, v2Pro, v2ProPlus, v3, v4) are exposed via `--gpt-sovits-version` (default `v2`).

GPT-SoVITS is fundamentally a few-shot cloning model — there is no built-in "default speaker" mode. The wrapper requires `--gpt-sovits-prompt-wav` and `--gpt-sovits-prompt-text` at startup; without them every request returns 400.

The wrapper uses a **Python 3.11 venv** (upstream documents Python 3.10 / 3.11). On first run it selectively snapshot-downloads only the v2 weights (`gsv-v2final-pretrained/` ~1.2 GB) plus `chinese-hubert-base/` and `chinese-roberta-wwm-ext-large/` from `lj1995/GPT-SoVITS` instead of the full 5.3 GB repo. GPU recommended (VRAM ~4-6 GB).

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` / `clone` | Both use the configured prompt audio + transcript. (GPT-SoVITS has no plain-TTS fallback.) |

License: code is MIT, weights (`lj1995/GPT-SoVITS`) are MIT — commercially usable.

### Higgs-Audio-v2

An LLM-based audio foundation model from Boson AI ([boson-ai/higgs-audio](https://github.com/boson-ai/higgs-audio)). The 3B-base generation model is paired with a separate audio tokenizer (`bosonai/higgs-audio-v2-tokenizer`). Voice cloning works either by referencing a bundled preset (e.g. `belinda`, `broom_salesman` under `examples/voice_prompts/`) or by passing a custom audio path.

**Hardware**: requires ~24 GB VRAM for the 3B model, so **A100 / L4 (Colab Pro) is required**. T4 (free tier) cannot host this model.

The wrapper uses a **Python 3.10 venv** (matching upstream NVIDIA container target) and `pip install -e .` to expose the `boson_multimodal` package. The default reference voice is `belinda`; pass `--higgs-default-ref-voice <name>` to change it (any preset under `examples/voice_prompts/`).

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | Uses preset `--higgs-default-ref-voice` (default `belinda`). |
| `clone` | Voice cloning. Only available when both `--higgs-prompt-wav` and `--higgs-prompt-text` are configured. |
| `<preset_name>` | Any preset name under `examples/voice_prompts/` (e.g. `broom_salesman`). |

**License caveat (important):** code is Apache-2.0, but the weights (`bosonai/higgs-audio-v2-generation-3B-base`) are under the **Boson Higgs Audio 2 Community License** — a derivative of Meta's Llama 3 Community License. Restrictions:

- Commercial use is permitted, but if your product has more than 100,000 monthly active users, you must request an expanded license from Boson AI.
- Outputs cannot be used to train other large language models.
- Attribution required for redistribution.
- Compliance with Meta's Acceptable Use Policy is required.

**Status (currently not working by default):** the published HF checkpoint expects an unreleased branch of `boson-ai/higgs-audio` plus transformers 5.x, while the released `boson_multimodal` PyPI package targets transformers 4.46.x. The engine wiring (install / venv / app / voice list / cloudflared) is correct and `/`, `/v1/models`, `/v1/voices` all return 200 on Colab L4, but `/v1/audio/speech` returns 500 because the audio tokenizer loader (`load_higgs_audio_tokenizer`) passes the flat HF config keys (`acoustic_model_config`, `semantic_model_config`) to a `HiggsAudioTokenizer.__init__` that does not accept them. Two earlier mismatches are already worked around in this wrapper (text-config defaults that broke `nn.Embedding(padding_idx=128001, num_embeddings=32000)`, and a `tokenizer_class=TokenizersBackend` reference that only exists in unreleased transformers 5.x) but the audio-tokenizer schema drift requires an upstream fix in `boson-ai/higgs-audio` itself. Once upstream realigns code with the published config, this engine should work without further changes here.

### Higgs-Audio-v3

A separate, newer model from Boson AI — a 4B chat-native TTS (Qwen3-4B backbone, `HiggsMultimodalQwen3ForConditionalGeneration`) built for expressive conversational speech across 100+ languages, with zero-shot voice cloning. It is **not** related to the v2 engine above and does **not** use the `boson-ai/higgs-audio` GitHub repo (that repo is v2-only and explicitly states "Higgs Audio v3 is a standalone release"). v3 is served by **SGLang-Omni** ([sgl-project/sglang-omni](https://github.com/sgl-project/sglang-omni)), which natively exposes an OpenAI-compatible `/v1/audio/speech`; this wrapper runs that backend on `--higgs-v3-backend-port` (default 5002) and proxies to it.

**Weights are ungated** (`bosonai/higgs-audio-v3-tts-4b`, ~9.3 GB) — no `HF_TOKEN`, no login, no license-acceptance click needed to download.

**Hardware**: verified on **Colab L4 (24 GB)** — the model occupies ~19.9 GB at load, which is close to the L4 ceiling. **A100 is recommended** for headroom. **T4 (free tier) is unsupported** because `sgl-kernel` / flash-attn require compute capability sm_80+ (T4 is sm_75). First launch is slow (~10-12 min): model download, weight load, then torch.compile / CUDA-graph capture.

The wrapper builds **sglang-omni from source in a Python 3.12 venv** (pinned commit). It must be installed with `uv` (not plain `pip`): a protobuf version conflict between `descript-audiotools` and `grpcio` is only resolvable via the `[tool.uv] override-dependencies` declared in sglang-omni's `pyproject.toml`. Running in an isolated venv also avoids Colab's preinstalled TensorFlow, whose bundled protobuf otherwise double-registers descriptors and crashes the backend at startup.

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | Built-in speaker, no reference clip. |
| `clone` | Zero-shot voice cloning. Only available when `--higgs-v3-prompt-wav` is configured (optionally with `--higgs-v3-prompt-text`); otherwise returns 400. |

**License caveat (important):** the GitHub code (SGLang-Omni) is Apache-2.0, but the **weights are under the Boson Higgs Audio v3 Research and Non-Commercial License** ([LICENSE](https://huggingface.co/bosonai/higgs-audio-v3-tts-4b/blob/main/LICENSE)):

- **Permitted**: research, personal/hobbyist use, and short-term evaluation and testing — running this engine on Colab for your own verification falls squarely within this.
- **Prohibited without a separate commercial license**: hosted use (API, SaaS, plug-in, or any use made available to end users outside your organization), production deployment, and revenue-generating use.
- Voice cloning without consent, impersonation, and unlawful use are prohibited.
- Redistribution must include the license and attribution.

This repo only downloads the weights (the user accepts Boson's license at download time) and does not redistribute them.

### dots.tts

A 2B-parameter fully continuous, end-to-end autoregressive TTS from rednote-hilab ([rednote-hilab/dots.tts](https://github.com/rednote-hilab/dots.tts)). The backbone pairs a semantic encoder, a **Qwen2.5-1.5B-Base** LLM that consumes BPE text directly (no phonemes), and an autoregressive flow-matching (DiT) acoustic head over a 48 kHz AudioVAE — there are no discrete codec tokens anywhere in the pipeline. It reports open-source SOTA on Seed-TTS-Eval and the highest average speaker similarity on the 24-language MiniMax multilingual benchmark.

The wrapper clones the upstream GitHub repo, creates a **Python 3.12 venv**, and runs `uv pip install -e . -c constraints/recommended.txt` (which pins `torch==2.8.0`). The one normally-fragile dependency, `WeTextProcessing` → `pynini==2.1.6`, installs from a prebuilt `cp312` manylinux wheel, so nothing builds OpenFst from source. The model loads **in-process** (no separate backend); first request downloads ~9.5 GB from `rednote-hilab/dots.tts-base` (ungated — no `HF_TOKEN`).

dots.tts is fundamentally a **zero-shot voice-cloning** model — the released checkpoints have no built-in default speaker. The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | No reference: random-voice sampling. A stable single speaker is only meaningful on a fine-tuned single-speaker checkpoint; on the base/SOAR/MF checkpoints the timbre is random each run. |
| `clone` | Zero-shot cloning from `--dots-tts-prompt-wav`. With `--dots-tts-prompt-text` it does **continuation cloning** (reference audio + transcript, recommended); without it, **x-vector-only cloning** (timbre from the speaker embedding). Returns 4xx if no prompt wav is configured. |

The `--dots-tts-language` flag controls the model-side language tag (`none`, `auto_detect`, or a code/name such as `EN` / `JA`); the default `auto_detect` infers it from the input text, which works well for mixed Japanese/English use. Tunables: `--dots-tts-num-steps` (flow-matching steps, default 10), `--dots-tts-guidance-scale` (CFG, default 1.2), `--dots-tts-speaker-scale` (default 1.5). Output is 48 kHz.

Three checkpoints are available via `--dots-tts-hf-model`, all 2B and Apache-2.0:

| repo | variant | notes |
|---|---|---|
| `rednote-hilab/dots.tts-base` | Pretrain | default |
| `rednote-hilab/dots.tts-soar` | Self-Corrective Alignment | higher speaker similarity / stability |
| `rednote-hilab/dots.tts-mf` | MeanFlow distilled | NFE=4, fastest (CFG fused into the student) |

**License**: code and weights are both **Apache-2.0** (commercial use OK). The LLM backbone is initialized from Qwen2.5-1.5B-Base. The upstream model card asks that high-fidelity zero-shot cloning not be used for impersonation, fraud, or disinformation, and recommends marking AI-generated audio.

### LFM2.5-Audio-JP

A Japanese-only build of Liquid AI's [LFM2.5-Audio](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP) — an end-to-end multimodal speech-text model (not a dedicated TTS). It pairs an LFM2.5-1.2B backbone with a FastConformer audio encoder, an RQ-transformer for discrete audio-token generation, and a lightweight LFM2-based audio detokenizer (Mimi codec, 8 codebooks, 24 kHz). The model can do speech-to-speech, ASR, and TTS; this wrapper drives the **TTS path** only.

The wrapper installs the [`liquid-audio`](https://github.com/Liquid4All/liquid-audio) library into a **Python 3.12 venv** (`pip install liquid-audio`, which pins `torch>=2.8`) and loads the model **in-process** (`LFM2AudioModel` / `LFM2AudioProcessor`, `device="cuda"`, bf16). `flash-attn` is **optional** — the model falls back to torch SDPA when it is absent, so it is not installed. First request downloads the weights from `LiquidAI/LFM2.5-Audio-1.5B-JP` (ungated — no `HF_TOKEN`).

TTS uses **sequential generation**: a system prompt (`Perform TTS in japanese.`, configurable via `--lfm2-audio-jp-system-prompt`) selects the task, the user turn carries the text, and the assistant turn's audio frames (`numel == 8`, one entry per Mimi codebook) are collected and detokenized to a 24 kHz waveform. The terminal end-of-audio frame (codes `== 2048`) is dropped before decoding (the detokenizer only accepts codes in `[0, 2047]`).

The `voice` parameter exposes only `default` — the single built-in Japanese voice. There is **no reference audio / voice cloning** (the English base model `LiquidAI/LFM2.5-Audio-1.5B` has four named US/UK voices, but this JP checkpoint ships one Japanese voice). Tunables: `--lfm2-audio-jp-max-new-tokens` (default 1024; counts text+audio tokens, audio is ~12.5 frames/sec), `--lfm2-audio-jp-audio-temperature` (0.8), `--lfm2-audio-jp-audio-top-k` (64).

**License**: code and weights are under the **LFM Open License v1.0** — commercial use is permitted for organizations under **USD 10M annual revenue**; above that threshold a separate commercial license from Liquid AI is required (qualified non-profits are exempt for research). The bundled **audio encoder is Apache-2.0** (derived from NVIDIA NeMo) and the **audio codec (Mimi) is CC-BY-4.0** (Kyutai). The license terminates on non-compliance and includes a patent-litigation termination clause.

### Magpie-TTS

NVIDIA's [Magpie-TTS v2607](https://huggingface.co/nvidia/magpie_tts_multilingual_357m) synthesizes 12 languages using five built-in speakers. The wrapper runs the NeMo Speech TTS runtime on a CUDA GPU and decodes with [NanoCodec](https://huggingface.co/nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps) to 22.05 kHz mono PCM WAV.

Set `MAGPIE_TTS_LANGUAGE` or `--magpie-tts-language` to one of `ar`, `de`, `en`, `es`, `fr`, `hi`, `it`, `ja`, `ko`, `pt`, `vi`, or `zh`. The default is `ja`. The `ar` and `pt` settings use Modern Standard Arabic and Brazilian Portuguese. Text normalization is enabled by default and can be disabled with `--no-magpie-tts-text-normalization`.

Set the request's `voice` to `aria`, `jason`, `john`, `leo`, or `sofia`. Omitting the voice or using `default` selects the configured speaker (Sofia by default). All five speakers are native English speakers, so other languages may sound accented. The public checkpoint has no zero-shot voice cloning. Keep the request's `speed` at 1.0.

On Colab L4, first launch took about 235 seconds, including installation of NeMo and `pyopenjtalk`. The running engine used about 3.9 GB of VRAM. The public `trycloudflare` endpoint returned 22.05 kHz WAV for Japanese with Sofia and Jason. A `clone` request returned HTTP 400. Other languages and T4 remain untested.

NeMo Speech code is Apache 2.0. Both weight licenses permit commercial use under their terms and require the applicable license and an NVIDIA attribution notice when redistributing weights. [Magpie-TTS license](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) [NanoCodec license](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf)

### Ming-3.0-TTS

[Ming-3.0-TTS](https://github.com/inclusionAI/Ming-3.0-tts/blob/c88c023ea6ccc08fd1e7a1d289cb6246c21deff1/README.md) uses inclusionAI’s [0.5B checkpoint](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B/blob/ffd36ab5764c39c7e5565dfed66a3aeeced58ab9/README.md) to synthesize seven languages. It requires a CUDA GPU with BF16 support and returns 44.1 kHz mono WAV (16-bit PCM) at `speed=1.0`.

`MING3_TTS_LANGUAGE_ID` defaults to Japanese (`ja`). Override it per request with `language_id`. The wrapper selects `MULTILINGUAL` for Japanese (`ja`), Korean (`ko`), German (`de`), French (`fr`) and Spanish (`es`), and `TTS` for Chinese (`zh`) and English (`en`). Set `TEST_TEXT` in the selected language.

`voice="default"` generates speech without reference audio. For `voice="clone"`, set `MING3_TTS_PROMPT_WAV` to a WAV path on Colab and `MING3_TTS_PROMPT_TEXT` to its transcript before launch. Requesting a clone without a configured reference returns HTTP 400. Omitting `voice` uses `MING3_TTS_DEFAULT_VOICE` (initially `default`).

The installer creates a Python 3.11 environment with PyTorch and torchaudio 2.6.0 (CUDA 12.4) and Transformers 4.46.3. Inference uses PyTorch SDPA without the optional FlashAttention package. The pynini text normalizer is disabled. Spell out numbers and units if their pronunciation matters.

Verified on Colab L4 through the public `trycloudflare` URL. The server used about 3.2 GiB of VRAM and launch took about 80 seconds. Japanese and English returned 44.1 kHz WAV with both `default` and `clone`, taking about 3 seconds per second of audio. Whisper large-v3-turbo transcripts matched the short inputs apart from homophones. A longer literary Japanese passage without a reference had several misread words. Korean, German, French, Spanish and Chinese have not been tested.

### Ming-omni-TTS

inclusionAI's [Ming-omni-tts](https://github.com/inclusionAI/Ming-omni-tts), the **16.8B-A3B** checkpoint — a Mixture-of-Experts audio language model (~3B active parameters) built on a custom 12.5 Hz continuous tokenizer with a DiT (diffusion-transformer) acoustic head over a 44.1 kHz codec. It supports zero-shot voice cloning, natural-language voice design, emotion/dialect/rate control, and even speech-with-BGM and TTA, with strong Chinese (incl. Cantonese) and English coverage. Default model: `inclusionAI/Ming-omni-tts-16.8B-A3B`.

**Hardware**: the 16.8B checkpoint is **~34 GB in bf16**, so **Google Colab A100 (40 GB) is required** — it will not fit on an L4 (24 GB). (A lighter `inclusionAI/Ming-omni-tts-0.5B` exists upstream and can be selected via `--ming-omni-tts-hf-model`, but this wrapper defaults to and is verified against the 16.8B-A3B model.)

The wrapper clones the upstream GitHub repo and builds a **Python 3.10 venv** pinned to `torch==2.6.0` (matching upstream's `requirements.txt`). The MoE backbone needs **`grouped_gemm`**, which is compiled from source against that torch at install time; **FlashAttention** is installed from a prebuilt `cu12torch2.6 cp310` wheel rather than built from source (upstream leaves it commented out). `onnxruntime` is added for the `campplus.onnx` speaker-embedding extractor. The model loads **in-process** (no separate backend) and uvicorn runs with its cwd set to the repo root, because the MoE tokenizer (`tokenization_bailing.py`) and the modeling code (`modeling_bailingmm.py`) are top-level files there. First request downloads ~34 GB from `inclusionAI/Ming-omni-tts-16.8B-A3B` (ungated — no `HF_TOKEN`).

The `voice` parameter exposes:

| voice | Behavior |
| --- | --- |
| `default` | The built-in voice — a zero speaker-embedding with no reference audio. |
| `clone` | Zero-shot cloning from `--ming-omni-tts-prompt-wav` (optionally `--ming-omni-tts-prompt-text` for the reference transcript). Returns 4xx if no prompt wav is configured. |

Tunables: `--ming-omni-tts-max-decode-steps` (default 200), `--ming-omni-tts-cfg` (guidance scale, default 2.0), `--ming-omni-tts-sigma` (default 0.25), `--ming-omni-tts-temperature` (default 0.0). Text normalization is skipped (upstream notes it is unsupported for the MoE checkpoint). Output is 44.1 kHz.

**Prompt-driven control.** Ming is a multi-task model, so the wrapper also exposes its prompt/instruction controls (all optional — leaving them empty keeps the plain `default`/`clone` behavior):

| Control | Flag | Effect |
| --- | --- | --- |
| Task | `--ming-omni-tts-task` | `speech` (default), `music`, or `tta` (sound events). For `music`/`tta` the `input` text is a **description** and decode dynamics switch to upstream's recommended values (cfg 4.5 / sigma 0.3 / temperature 2.5). |
| Style | `--ming-omni-tts-style` | Natural-language voice design → instruction key `风格`, e.g. `温柔自然的年轻女性声音` for a gentle female voice. This is how you select a male/female/ASMR/etc. voice without a reference clip. |
| Emotion | `--ming-omni-tts-emotion` | instruction key `情感` (e.g. `高兴`). |
| Dialect | `--ming-omni-tts-dialect` | instruction key `方言` (e.g. `广粤话` for Cantonese). |

The instruction keys are Chinese and the descriptions work best written in Chinese. Each of these is also overridable per request via the `task` / `style` / `emotion` / `dialect` fields in the `/v1/audio/speech` body (a request value of `null`/omitted falls back to the startup default), so standard OpenAI clients that send only `input`/`voice` are unaffected.

**License**: code is **MIT** (the [GitHub repo](https://github.com/inclusionAI/Ming-omni-tts)), weights are **Apache-2.0** (the [HF model card](https://huggingface.co/inclusionAI/Ming-omni-tts-16.8B-A3B)). Both allow commercial use. As with any high-fidelity zero-shot cloning model, impersonation / fraud / disinformation are prohibited by the upstream terms.

### DramaBox

A directable / expressive TTS from Resemble AI ([resemble-ai/DramaBox](https://github.com/resemble-ai/DramaBox)). It is an IC-LoRA fine-tune of Lightricks' LTX-2.3 audio-only branch, with a Gemma 3 12B text encoder; users can drive emotion, pacing, laughs, sighs, and other paralinguistic cues directly from the English text prompt. Voice cloning uses any 10+ second audio reference.

**Hardware**: requires ~24 GB VRAM peak, so **Google Colab A100 (40 GB) is required**. T4 / V100 cannot host this model.

The wrapper clones the upstream GitHub repo, installs `requirements.txt` (which pins `torch==2.8.0`, `pydantic==2.10.6`, `bitsandbytes`, `resemble-perth`, etc.), and points the FastAPI app at `<repo>/src` + `<repo>/ltx2` for module resolution. First run downloads ~8.5 GB from `ResembleAI/Dramabox` plus the `unsloth/gemma-3-12b-it-bnb-4bit` snapshot.

Prompts work best in director-instruction English, for example:

```
A woman speaks warmly, "Hello, how are you today?" She laughs, "Hahaha, it is so good to see you!"
```

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | Uses preset `--dramabox-default-ref-voice` (default `female_american`). |
| `clone` | Voice cloning. Only available when `--dramabox-prompt-wav` is configured (10+ seconds recommended). |
| `<preset_name>` | Any bundled preset under `DramaBox/assets/voices/`: `female_american`, `female_shadowheart`, `male_arnie`, `male_conan`, `male_harvey_keitel`, `male_old_movie`, `male_petergriffin`, `male_samuel_j`. |

**Watermarking**: Every generated audio file is invisibly watermarked with Resemble's **Perth** implicit watermarker (`perth.PerthImplicitWatermarker`). This is left enabled as the upstream design intends — do not patch it out. The watermark is imperceptible to humans but allows Resemble's tools to identify AI-generated audio.

**License caveat (important):** code and weights are released under the **LTX-2 Community License Agreement** (Lightricks), which is materially more restrictive than Apache 2.0 / MIT / Llama Community License:

- Free for non-commercial use, and free for organizations with annual revenue below USD 10 M; organizations above that threshold must obtain a paid commercial license from Lightricks.
- A **non-compete clause** forbids using the model (or derivatives) to train other competing models or to build products that directly compete with Lightricks' offerings.
- When redistributing derivatives, the same license must be propagated (use-restrictions and acceptable-use policy intact).
- Acceptable-use restrictions are extensive: no deepfakes / impersonation without consent, no undisclosed AI-generated content, no misinformation, no medical advice, no automated legal decisions, no military / weapons / malware uses, etc.

This repository wraps DramaBox only for personal / research evaluation on Colab — operators are responsible for confirming their own use case complies with the LTX-2 Community License.

### Scenema

A zero-shot expressive voice cloning / speech-generation engine from Scenema AI ([ScenemaAI/scenema-audio](https://github.com/ScenemaAI/scenema-audio)). Its audio diffusion transformer is extracted from Lightricks' LTX-2 (22B audiovisual model) and conditioned with Gemma 3 12B IT, paired with SeedVC for voice identity transfer and a MelBandRoFormer separator for clean speech. The marquee feature is "performance": describe a voice in free-form English and the model delivers it with intent, pacing, breath control, and emotional arcs — including emotions the reference speaker never recorded.

**Status: not verified on Colab.** The full install / wiring / API layer is implemented (installer, app, voice presets, XML pass-through), but Scenema's text encoder is **Gemma 3 12B IT, which is HF-gated**. End-to-end verification on Colab A100 was deferred because configuring `HF_TOKEN` and accepting Google's Gemma Terms of Use sits outside this repo's default verification workflow. If you want to actually run this engine on Colab, you need to do the setup yourself (see below). Confirmed-good Colab logs from a user would be welcome — please open an issue / PR with the trycloudflare evidence.

**Setup required before launch:**

1. Sign in to Hugging Face and accept the Gemma Terms of Use on the [google/gemma-3-12b-it](https://huggingface.co/google/gemma-3-12b-it) model card ("Acknowledge license").
2. Create a Read-scoped Hugging Face token at https://huggingface.co/settings/tokens.
3. Set the token as the `HF_TOKEN` environment variable as described in [Engines that need a Hugging Face token](#engines-that-need-a-hugging-face-token).

Without this, the lifespan startup `snapshot_download("google/gemma-3-12b-it")` returns `401 Unauthorized` and `AudioProcessor` never becomes ready — `/v1/audio/speech` will return 503.

**Hardware**: **Colab A100 (40 GB) is required.** The wrapper uses the INT8 audio transformer + NF4 Gemma profile (~13 GB resident VRAM, fits in 24 GB and comfortably on 40 GB). T4 / V100 cannot host this model. First run downloads ~38 GB total: audio transformer (~5 GB), pipeline checkpoint (~7 GB), Gemma 3 12B IT (~24 GB), SeedVC (~1.6 GB), BigVGAN v2 + Whisper Small.

**OpenAI API mapping.** This repo exposes Scenema through the standard `/v1/audio/speech` endpoint. Because Scenema's native input is a structured `<speak>` XML with `<action>` performance directions, two input paths are supported:

1. **Plain text** (default): `input` is wrapped automatically as `<speak voice="<preset description>" gender="<gender>">…</speak>`. The `voice` parameter selects a preset or — for non-preset values — is used as the voice description verbatim. This is what OpenAI SDK clients will use.
2. **XML pass-through** (advanced): if `input` begins with `<speak`, the string is forwarded to Scenema unchanged. Use this to add `<action>angry shout</action>` / `<sound>thunder</sound>` / multi-segment performance direction.

The `voice` parameter exposes:

| voice | description |
|---|---|
| `default` | Warm British-accented male narrator (baseline neutral voice). |
| `warm_male` | Warm middle-aged male narrator. Deep but gentle tone. |
| `smoky_female` | Smoky low-register female voice, intimate confessional tone. |
| `child_girl` | Bright six-year-old girl, breathless and excited. |
| `elderly_male` | Weathered elderly male storyteller, deep baritone. |
| `elderly_female` | Soft alto, woman in her seventies. |
| `clone` | Zero-shot voice cloning. Requires `--scenema-prompt-wav` (10–20 s of reference audio with some emotional variability). |
| `<any other string>` | Used directly as a Scenema voice description (e.g. `"Male, mid 60s. Deep baritone with gravel. Slight Southern American inflection."`). |

**License caveat (important):** code is MIT, but the **audio transformer weights inherit the LTX-2 Community License Agreement** (Lightricks) — the same restrictive license as DramaBox. Gemma 3 12B IT is additionally bound by the Gemma Terms of Use (Google). Operators are responsible for confirming their use case complies with both. Acceptable-use limits are extensive (no impersonation, no deepfakes, no disinformation, no military / weapons / medical-advice uses, etc.).

### MioTTS

[Aratako/MioTTS-Inference](https://github.com/Aratako/MioTTS-Inference) is an LLM-based TTS. A standard LLM backbone (default [`Aratako/MioTTS-1.7B`](https://huggingface.co/Aratako/MioTTS-1.7B), a fine-tune of `Qwen/Qwen3-1.7B-Base`) autoregressively generates **MioCodec** tokens at 25 Hz, which the codec decodes to 44.1 kHz audio. The low frame rate (few tokens per second) is what makes synthesis fast.

**Architecture in this repo (three processes).** MioTTS' client talks to an OpenAI-compatible `/v1/chat/completions` server and relies on the chat template embedded in the model. Upstream documents `llama-server -hf …` or `vllm serve …` for that role, but **no prebuilt Linux CUDA `llama-server` binary is published**, so we host the GGUF (`Aratako/MioTTS-GGUF`, default `MioTTS-1.7B-Q8_0.gguf`) with a **prebuilt [`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python) CUDA wheel** (`--miotts-llama-cuda`, default `cu124` — match Colab's CUDA, `cu121`–`cu125`). We then start `run_server.py` (the synthesis backend that loads MioCodec and decodes tokens) and proxy its `/v1/tts` as OpenAI-compatible `/v1/audio/speech`. The proxy passes the synthesis `timings` and `token_count` back as `x-miotts-timings` / `x-miotts-token-count` response headers for speed observability.

**Voices.** `default` uses the shipped preset selected by `--miotts-default-preset` (default `jp_female`). You can also pass a preset name directly as the `voice` (`jp_female`, `jp_male`, `en_female`, `en_male`). For your own speaker, set `--miotts-prompt-wav` and use `voice="clone"` (the reference audio is encoded on the fly). Sampling is exposed via `--miotts-temperature` / `--miotts-top-p` / `--miotts-repetition-penalty` / `--miotts-max-tokens` (defaults match upstream `DefaultLLMParams`).

License: code is **MIT**, the default **MioTTS-1.7B** weights are **Apache 2.0** (base model `Qwen3-1.7B-Base` is also Apache 2.0), and **MioCodec** is **Apache 2.0** — all permit commercial use. **However, the bundled default presets (`jp_female` / `jp_male` / `en_female` / `en_male`) are derived from T5Gemma-TTS and Google Gemini 2.5 Pro TTS, so audio synthesized with them cannot be used commercially.** For commercial use, clone your own voice via `voice="clone"`. Note the GGUF/HF weights licenses vary by model size (only 0.6B and 1.7B are Apache 2.0 — see the license table); switching `--miotts-gguf-file` to another size changes the applicable weights license.

### Vyvo-Multilingual

A 0.9B LLM-based TTS by Vyvo. A `Qwen3-0.6B` backbone autoregressively emits **kyutai/mimi** audio tokens (32 codebooks), which the Mimi codec decodes to 24 kHz audio. There is no separate upstream package — inference is the plain `transformers` snippet from the model card, so the wrapper runs it in-process (Python 3.12 venv with `torch==2.9.1+cu128` / `transformers==5.0.0`). All checkpoints are ungated — no `HF_TOKEN` needed.

**Checkpoints** (select with `--vyvo-hf-model`):

- [`Vyvo/Vyvo-Multilingual-v0.1`](https://huggingface.co/Vyvo/Vyvo-Multilingual-v0.1) (default) — **English and Japanese**, weights **Apache-2.0**. In practice the Japanese quality is limited (use a Japanese reference whose language matches the target).
- [`Vyvo/Vyvo-Multilingual-EN-FT-v0.1`](https://huggingface.co/Vyvo/Vyvo-Multilingual-EN-FT-v0.1) — **English-only** fine-tune of the multilingual base (a single expressive English speaker, higher English quality), weights **MIT**. It is a derivative of the base, **not a newer-generation model**; it shares the exact same architecture, token layout, and Mimi codec, so the same wrapper drives it unchanged.
- [`Vyvo/Vyvo-Multilingual-JA-FT-v0.1`](https://huggingface.co/Vyvo/Vyvo-Multilingual-JA-FT-v0.1) — **Japanese-only** fine-tune of the multilingual base (a single Japanese speaker), weights **MIT**. Like the EN-FT, it is a derivative of the base, **not a newer-generation model**, and shares the exact same architecture, token layout, and Mimi codec. **Note: we were not able to verify normal-quality Japanese generation with this checkpoint in our own Colab testing — see the verification note below. We recommend the base checkpoint for Japanese.**

**Voices.** All checkpoints are fundamentally zero-shot cloning models with **no built-in speaker**, so every request needs a reference audio *and* its transcript. Set both `--vyvo-prompt-wav` and `--vyvo-prompt-text` and call with `voice="clone"` (`voice="default"` maps to the same path). Without them the wrapper returns a 4xx, mirroring the GPT-SoVITS contract — it does not silently fall back to a random voice. The transcript must match the clip (upstream notes that transcript-free / zero-shot cloning collapses into short, unrelated fragments). Sampling is exposed via `--vyvo-temperature` / `--vyvo-top-p` / `--vyvo-repetition-penalty` / `--vyvo-max-new-tokens` / `--vyvo-min-new-tokens` (defaults match the model card: 0.7 / 0.9 / 1.1 / 9600 / 960). For voice cloning, only use reference audio you have rights to (consent of the speaker).

Verified on Colab T4: the engine, the `/v1` endpoints, and the trycloudflare tunnel come up, and synthesis returns a valid 24 kHz WAV end-to-end through the public URL — English on the base / EN-FT checkpoints and Japanese on the **base** checkpoint. The base also handles cross-lingual cloning (a Japanese reference voice speaking English).

**We were not able to verify normal-quality Japanese output from the `Vyvo-Multilingual-JA-FT-v0.1` checkpoint in our own testing.** With the default sampling settings, the zero-shot clones we generated did not come out as usable speech — outputs tended to be very short, low-voiced or non-speech, and generation often ran to the token limit (very slow) instead of finishing cleanly. We observed the same with both an English male reference and a clean Japanese male reference (FLEURS, CC-BY-4.0), and lowering `--vyvo-temperature` to 0.3 did not change the result on our setup. We have not identified the cause, so this is a limitation of our own verification rather than a confirmed problem with the checkpoint. For now we recommend the base checkpoint for Japanese.

Note that autoregressive generation on a T4 is slow (~100 s for a one-sentence clip, and much slower when the JA-FT checkpoint collapses); an L4 / A100 is recommended for interactive use.

License: code is **Apache-2.0**; weights are **Apache-2.0** (`Vyvo-Multilingual-v0.1`) or **MIT** (`Vyvo-Multilingual-EN-FT-v0.1`, `Vyvo-Multilingual-JA-FT-v0.1`) — all allow commercial use. However, inference always loads the **kyutai/mimi** codec, which is **CC-BY-4.0** — commercial use is permitted but **attribution to Kyutai is required**. See the license table below.

### speech.cpp

[nyosegawa/speech.cpp](https://github.com/nyosegawa/speech.cpp) is a C++ port, on [ggml](https://github.com/ggml-org/ggml), of Qwen3-TTS and Irodori-TTS v4.1, shipped as one prebuilt executable, `speech`. `speech serve` answers OpenAI's `POST /v1/audio/speech` itself. The wrapper installs the pinned release (`--speech-cpp-version`, default `0.8.6`) with the upstream `install.sh`, fetches the selected GGUF with `speech pull`, starts `speech serve` on `127.0.0.1`, and puts a thin FastAPI proxy in front of it on the usual port. The proxy maps this repository's `default` / `clone` voices, forwards the other speech.cpp request options (`seed`, `steps`, `language`, ...), and keeps `trycloudflare` traffic away from speech.cpp's own Host check.

Compared with the existing `Qwen3-TTS` and `Irodori-TTS*` engines, which run the official Python / PyTorch runtimes, this engine installs no Python packages for inference, has nothing to build, and loads quantized GGUF files: it starts faster and uses less memory, at the cost of being a port (the upstream compares every stage against the official implementations).

**GPU.** Colab mounts the NVIDIA driver but registers no Vulkan ICD. On a GPU runtime the wrapper makes sure `libvulkan1` is installed and, if no NVIDIA ICD is registered, writes `/etc/vulkan/icd.d/nvidia_icd.json` pointing at the driver's `libEGL_nvidia.so.0` (on the headless runtime `libGLX_nvidia.so.0` cannot create a Vulkan instance); the installer then picks the Vulkan build. If any of this fails the engine runs on the CPU (`--speech-cpp-no-vulkan` forces the CPU build). The release needs glibc 2.34+ (the Colab L4 runtime used for verification had 2.39) and a CPU with AVX2 / FMA / F16C.

| `--speech-cpp-model` | Size (default type) | Languages | Voices |
|---|---|---|---|
| `qwen3-tts-0.6b` (default) | 1.21 GB, Q8_0 | 10 languages incl. Japanese | `default` (= `--speech-cpp-qwen3-speaker`, `ono_anna` by default) or one of `aiden`, `dylan`, `eric`, `ono_anna`, `ryan`, `serena`, `sohee`, `uncle_fu`, `vivian`. No cloning. `speed` must be 1.0 and `instructions` is refused |
| `qwen3-tts-1.7b` | 2.29 GB, Q8_0 | same | same, and `instructions` (how to speak) is followed |
| `irodori-tts-mf` | 1.92 GB, F16 | Japanese | `default`: the model chooses a voice, which `instructions` (VoiceDesign caption) can describe; `clone`: the reference WAV in `--speech-cpp-prompt-wav` (up to 120 s, no transcript needed). 4 steps |
| `irodori-tts` | 1.91 GB, F16 | Japanese | as `irodori-tts-mf`; 40 steps unless `--speech-cpp-steps` (the upstream benchmark uses 16) |

`--speech-cpp-instructions` sets a default caption for requests that send none (Irodori-TTS and `qwen3-tts-1.7b` only). `voice="clone"` without a prompt WAV, and `clone` on Qwen3-TTS, return HTTP 400. Output is 16-bit mono WAV (24 kHz for Qwen3-TTS, 48 kHz for Irodori-TTS); `response_format="pcm"` streams raw PCM as it is generated. MP3 / Opus / AAC / FLAC are not encoded.

**Watermark.** speech.cpp's Irodori-TTS port does not apply the SilentCipher watermark (its documentation lists the watermark as not supported). Unlike the other `Irodori-TTS*` engines in this repository, **audio from the Irodori-TTS models of this engine is not watermarked.** The Irodori-TTS v4.1 weights are MIT and their model card does not require the watermark, but its ethical restrictions still apply: do not clone a voice without the speaker's consent, and do not make deepfakes or misleading speech. Qwen3-TTS has no watermark in either runtime.

**Colab verification (L4, speech.cpp 0.8.6).** With the NVIDIA EGL ICD the server runs on `Vulkan0` (NVIDIA L4); the same runtime without a usable ICD falls back to the CPU. Times are the server's own log for one sentence of about 6–7 s of audio:

| Model | Device | Time to first audio | Generation |
|---|---|---|---|
| `qwen3-tts-0.6b` | Vulkan (L4) | 0.06–0.23 s | ~1.2 s for 5.8 s of audio |
| `qwen3-tts-0.6b` | CPU | 0.29–0.34 s | ~11 s for 7.1 s of audio |
| `irodori-tts-mf` | Vulkan (L4) | 0.06–0.35 s | 0.4–0.8 s for 7–13 s of audio |
| `irodori-tts-mf` | CPU | 1.84 s | 15.8 s for 7.1 s of audio |

Through the public `trycloudflare` URL, `/v1/audio/speech` returned HTTP 200 with 24 kHz (Qwen3-TTS) and 48 kHz (Irodori-TTS) WAV, `response_format="pcm"` delivered its first byte in about 0.5 s, and `clone` without a prompt WAV / `speed` on Qwen3-TTS returned HTTP 400. A request with a fixed `seed` returned byte-identical audio through the public URL and inside the runtime. Irodori-TTS VoiceDesign was checked with five girl-voice captions (`instructions`), transcribed back with `qwen3-asr-0.6b`: a caption asking to speak **slowly** (「ゆっくり」) made the model add extra words after the sentence on every seed tried, while the same caption without it read the text exactly. Describe the voice rather than a slow pace in the caption (the `speed` parameter was not part of this check).

License: speech.cpp code is MIT. Qwen3-TTS weights (and the `sakasegawa/*-GGUF` conversions) are Apache-2.0. Irodori-TTS v4.1-Small / Small-MF weights and the Semantic-DACVAE-Japanese-32dim codec in the GGUF files are MIT; the codec derives from Meta's Apache-2.0 `facebook/dacvae-watermarked`.

### Drama-3-Japanese-v2

[Drama-3-Japanese-v2](https://huggingface.co/Aratako/Drama-3-Japanese-v2/blob/32612a380cceede02ef940b89c48e32336ac5d40/README.md) is a Japanese fine-tune of Fish Audio Drama 3. The first launch applies the [GGUF distributor’s patches](https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-v2-speech-cpp-gguf/blob/98e5763128de015487fe2fffe2df8c531bae6a31/README.md) to speech.cpp v0.20.2 and ggml v0.27.0 and builds with CUDA. The installer checks the weights and patches against SHA256SUMS.txt and reuses the executable when the build settings and sources match.

**Built with Fish Audio**. Keep the public URL private. Offering a Hosted Service that lets third parties synthesize their own text or audio requires a separate written agreement with Fish Audio, even if the service is free.

`DRAMA3_V2_MODEL` defaults to `PRQ2_G16` (14.31 GB). The distributor reports 16.05 GiB of VRAM for this model and 20.40 GiB for `PRQ3_G16` (18.33 GB), leaving little headroom on an L4.

- `voice="default"` uses no recording. Set `voice_caption` for the speaker and `style_caption` for delivery, or prefix the text with `[voice: warm low voice][style: slow and clear]おはようございます。`. Caption values cannot contain square brackets or line breaks. The Japanese tags from v1 do not apply.
- For `voice="clone"`, set `DRAMA3_V2_PROMPT_WAV` to a WAV path on Colab and `DRAMA3_V2_PROMPT_TEXT` to its transcript before launch. A clone accepts a style caption only. Requests cannot supply audio data or file paths.
- Omitting `voice` uses `DRAMA3_V2_DEFAULT_VOICE` (initially `default`). Captions default to `DRAMA3_V2_VOICE_CAPTION` and `DRAMA3_V2_STYLE_CAPTION`. Send an empty string to clear a caption for one request.

Output is WAV only at `speed=1.0`. Sampling defaults to `temperature=0.7`, `top_p=0.7` and `top_k=30`. To bound generations that fail to stop, `DRAMA3_V2_MAX_SECONDS` limits each chunk to 30 seconds by default (range 1–90). The complete WAV can exceed that duration. Requests over 500 characters including captions return HTTP 400. Split longer texts into separate requests.

The [license](https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-v2-speech-cpp-gguf/blob/98e5763128de015487fe2fffe2df8c531bae6a31/LICENSE) permits research and non-commercial use and allows conditional commercial use below USD 500,000 in annual gross revenue including affiliates. Do not imitate identifiable voices without consent or other legal authority, impersonate people deceptively or use outputs to train unrelated speech generation models.

Verified on Colab L4 with `PRQ2_G16` through the public `trycloudflare` URL. The first launch took about 12 minutes including the download and CUDA build, and the server used about 15.7 GiB of VRAM. The default voice, voice and style captions, `clone` and a multi-sentence passage returned 44.1 kHz WAV, taking about 1.5 seconds per second of audio. Whisper large-v3-turbo transcripts matched the input apart from homophones. Combining `clone` with a voice caption, inline references and inputs over 500 characters returned HTTP 400. `PRQ3_G16` has not been tested.

### drama3-small

[pentacoxian-dev/drama3-small-GGUF](https://huggingface.co/pentacoxian-dev/drama3-small-GGUF) is a compressed derivative of [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) for Japanese and English (Japanese with English technical terms included). The 35B-A3B mixture-of-experts backbone keeps 100 of 256 experts in most layers, the experts are quantized to IQ3_XXS, and the output head is reduced to speech tokens, giving one GGUF of about 10.5 GB. Fish Audio does not sponsor or endorse it. Built with Fish Audio.

The GGUF only runs on [audio.cpp](https://github.com/JarodMica/audio.cpp) at commit `9277495a` with `drama3-small-audiocpp.patch` from the model repo; neither upstream audio.cpp nor llama.cpp can load it. That commit is not on any branch of the audio.cpp repository, so the installer downloads it as a tarball by SHA, applies the patch, and builds only the `fish_drama3` family with CUDA for the runtime's GPU (`--model-set custom --models fish_drama3`; without `--model-set custom` the build script compiles every model family). On a Colab L4 the build takes about 10 minutes. A stamp file records the commit and model revision, so a later launch in the same runtime reuses the build and is ready in about a minute. The weights are pinned to revision `4a3078e8` (`--drama3-hf-revision`). `audiocpp_server` then serves the model on `127.0.0.1` behind a thin FastAPI proxy on the usual port.

**`--drama3-model japanese`.** Swaps the GGUF for `drama3-japanese-small-IQ3_XXS-audiocpp.gguf` from [StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf](https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf) (pinned to revision `cca4c0d8`, `--drama3-japanese-hf-revision`). It is the audio.cpp-layout IQ3_XXS build of [Aratako/Drama-3-Japanese](https://huggingface.co/Aratako/Drama-3-Japanese), a LoRA fine-tune of Drama 3 on about 70,000 hours of Japanese speech; the file is about 10 GB and is meant for Japanese only. It runs on the same patched audio.cpp build, so switching models in a runtime only downloads the other GGUF. The model card suggests `max_pause_frames` 18 and temperature 0.8 / top-p 0.85 / top-k 30; the wrapper keeps its own defaults, so pass those flags if you want the card's settings. The repo also ships Q4_K / Q5_K GGUFs and speech.cpp builds, which this wrapper does not use (Q4_K needs about 23 GB of VRAM on Vulkan and does not fit an L4 cleanly). Same Fish Audio Community License v1.0. Built with Fish Audio.

| voice | Description |
|---|---|
| `default` | No reference. The speaker is random on every request. |
| `clone` | Clones `--drama3-prompt-wav` (10-30 s recommended). audio.cpp requires its transcript, so `--drama3-prompt-text` must be set too. Without a prompt WAV, `voice="clone"` returns HTTP 400. |

Delivery is controlled from the text: an English direction in square brackets at the start of a line (`[softly, whispering as if someone might overhear]`), inline tags such as `[laughs]` / `[sighs]`, and spans such as `<whisper>...</whisper>`. The proxy prepends OpenAI's `instructions` (or `--drama3-instructions`) as such a bracketed direction. Requests can also send a reference inline as `"voice_ref": {"type": "base64", "data": "<WAV base64>"}` together with `"reference_text"`; this clones that voice for the one request (audio.cpp limits it to 5 MiB). Because the public URL is reachable by anyone who has it, the proxy forwards only sampling options (`seed`, `temperature`, `top_p`, `top_k`, `max_tokens`) and pause options. Server-side paths (a string `voice_ref`, `previous_takes_file`, multi-reference options) are rejected or dropped. Output is 44.1 kHz mono WAV. `speed` other than 1.0 and `response_format` other than `wav` return HTTP 400.

Defaults follow the model card: temperature 0.7, top-p 0.7, top-k 30 (`--drama3-temperature` / `--drama3-top-p` / `--drama3-top-k`), and the patch's pause fix with `max_pause_frames` 10 and the repo's `silence_codes.json` (`--drama3-max-pause-frames 0` turns it off). `--drama3-max-tokens` (default 1024, about 47 s) caps each take; the model card notes that offline VRAM grows with output length, to 13-15 GB for 30-40 s outputs.

**Colab verification (L4).**
- The `bootstrap.py` launch built audio.cpp, loaded the model (about 10 GB VRAM resident) and served `/v1/audio/speech` through the public `trycloudflare` URL.
- Seven Japanese lines (the five listening-library lines plus two with `[laughs]` / `[sighs]` tags and a whisper direction) were generated twice: once cloning a 13 s reference sent inline as base64, and once with `default`.
  - With the reference, every line came back, and the pitch stayed in the reference's range (median F0 270-384 Hz against 286-414 Hz). The longest pause in any line was 1.1 s. Each request took about 1.4-1.7 × the audio length end to end through the tunnel, reference upload included.
  - With `default`, the speaker changed from line to line (median F0 185-326 Hz), and two of the seven lines had 8.7 s and 9.3 s of silence in the middle. The pause fix did not catch them, because it was calibrated on cloned speech. **Use `clone` (or an inline reference) for anything longer than a short line.**
- `voice="clone"` with `--drama3-prompt-wav` / `--drama3-prompt-text` worked through the public URL, and the second launch reused the build.
- These requests returned HTTP 400: `clone` without a prompt WAV, an unknown voice, a path-type `voice_ref`, a base64 `voice_ref` without `reference_text`, `speed`, and `response_format="pcm"`.
- Intelligibility was not checked with ASR in this verification.

**Colab verification of `--drama3-model japanese` (L4).**
- The canonical cell with `DRAMA3_MODEL = "japanese"` built audio.cpp, loaded the Drama-3-Japanese GGUF on the pinned commit + patch (about 10 GB VRAM resident, about 10.8 GB while serving) and passed the smoke test; the public `trycloudflare` URL came up.
- Through the public URL, `default` returned a greeting, a narration line and a `[囁き]` (whisper) line, and an inline base64 reference with `reference_text` cloned the narration voice for a new line. All four were 44.1 kHz, about 6 s, with no pause longer than 1.1 s; each request took about 9-10 s end to end. faster-whisper (small) transcribed all four as the input text.
- `clone` without a prompt WAV, an unknown voice, `speed` 1.3, and a base64 `voice_ref` without `reference_text` returned HTTP 400.
- Not verified for this model: `--drama3-prompt-wav` (the same code path as the default model), long outputs, and the model card's suggested sampling / `max_pause_frames` 18.

**License.** audio.cpp code is Apache-2.0. The weights are under the **Fish Audio Community License v1.0**:
- Free for research and non-commercial use (personal / hobby use, evaluation and testing).
- Commercial use is licensed only while your annual revenue is below USD 500,000.
- **Offering a Hosted Service, that is letting third parties generate speech from text or voice samples they supply, needs a separate written license from Fish Audio regardless of purpose or revenue.** Keep the `trycloudflare` URL to yourself; do not share it as a service.
- Products or services using the model must display "Built with Fish Audio".
- The license forbids imitating an identifiable person's voice without consent, impersonation to deceive, defraud or harass, and using the model or its outputs to train other speech models.
- The model card also asks users not to remove watermarks or provenance signals. This wrapper adds and removes none.

### MeloTTS (currently not working)

Intended to use [myshell-ai/MeloTTS](https://github.com/myshell-ai/MeloTTS), but the dependency `tokenizers` requires a Rust compiler to build, so installation fails in the current Colab environment.

### Style-Bert-VITS2 (currently not working)

Intended to use [litagin02/Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2), but `setuptools` / `torch` / `scipy` dependency conflicts cannot be resolved, and speech synthesis is not reachable in the current Colab environment.

## License

The license for each engine is as follows. When using them, always check each project's latest license terms.

| Engine | Code | Model Weights | Commercial Use | Notes |
|---|---|---|---|---|
| ACE-Music-V1-Flash | Apache-2.0 | ACE Music v1 Flash Community License (`ACE-Music/ACE-Music-V1-Flash`; language model derived from Apache-2.0 `Qwen/Qwen3.5-2B-Base`) | Conditional | Text-to-music. Commercial use is free up to USD 500k annual revenue; **offering music generation to others as a service needs a separate license whatever your revenue**; show "[ACE Music](https://acemusic.ai)". No imitation of real singers without consent, no training other AI models on the model or its outputs |
| Audio8-TTS | Apache-2.0 | Apache-2.0 (`Audio8/Audio8-TTS-Preview-0.6b`) | OK | 0.6B multilingual preview with zero-shot voice cloning. Preserve upstream NOTICE attribution; obtain consent for cloned voices |
| Audio8-TTS | [Apache-2.0](https://github.com/Edge0-AI/Audio8_TTS/blob/master/LICENSE) | [Apache-2.0](https://huggingface.co/Edge0/Audio8-TTS-Realistic-Air/blob/main/LICENSE) (`Edge0/Audio8-TTS-Realistic-Air`) | OK | Optional 0.6B checkpoint, 23 languages including Japanese. Preserve upstream NOTICE attribution. |
| Breeze-TTS-2 | Apache-2.0 | BreezeBlue Research and Non-Commercial License v1.1 | **Not allowed** | EN/ZH; Voice Design / Clone / Direction. Open weights, derivatives, and self-hosted outputs are non-commercial. Paid hosted outputs follow separate service terms. Obtain consent for cloned voices |
| Kokoro | Apache 2.0 | Apache 2.0 | OK | |
| Kokoro-ONNX | Apache 2.0 | Apache 2.0 | OK | NVIDIA's ONNX repackaging of hexgrad/Kokoro-82M; both are Apache 2.0 |
| Irodori-TTS | MIT | MIT (v1 / v2 / v3 / v4 / v4.1) | OK | Ethical policy prohibits impersonation / deepfake generation. V3/V4/V4.1 ship with SilentCipher watermarking — do not strip |
| Irodori-TTS-Anime | MIT (Aratako/Irodori-TTS) | MIT (`phasefield-audio/Irodori-TTS-v4.1-Anime`) | OK | Unofficial third-party fine-tune of v4.1-Small. Inherits the base model's ethical restrictions and SilentCipher watermarking path |
| Irodori-TTS-Large | MIT (Aratako/Irodori-TTS) | Gemma Terms of Use (`Aratako/Irodori-TTS-v4-Large` and quantized variants) | Conditional | Commercial use is not prohibited. Redistribution and hosted-service operation must comply with the Gemma terms and prohibited-use policy. Model-specific restrictions also prohibit unauthorized impersonation and misleading speech. SilentCipher watermarking remains enabled |
| Irodori-TTS-Lite | MIT | MIT (`kizuna-intelligence/Irodori-TTS-Lite-int4`, `kizuna-intelligence/Irodori-TTS-500M-v3-int4`) | OK | int4-quantized runtime over Irodori-TTS. Triton kernel requires Linux + CUDA. `fused_int4_linear.py` vendored from OneCompression (Fujitsu Ltd., MIT) |
| Irodori-TTS-MF | MIT (Aratako/Irodori-TTS) | MIT (`Aratako/Irodori-TTS-v4.1-Small-MF`) | OK | Official faster v4.1-Small variant; normally uses four generation steps. Ethical restrictions and SilentCipher watermarking remain in effect |
| Irodori-TTS-v5 | MIT (Aratako/Irodori-TTS) | MIT (`Aratako/Irodori-TTS-v5-Small`, `Aratako/Irodori-TTS-v5-Small-Quantized`; codec `Aratako/Semantic-DACVAE-Japanese-32dim` MIT) | OK | Model card prohibits impersonation without consent, deepfakes, and misinformation. SilentCipher watermarking remains in effect |
| Irodori-TTS-v5-PDD | MIT (Aratako/Irodori-TTS) | MIT (`dena-ai/Irodori-TTS-v5-Small-PDD-4step`, `dena-ai/Irodori-TTS-v5-Small-PDD-2step`; distilled decoders `dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder` MIT, with the Apache-2.0 text of `facebook/dacvae-watermarked`; codec `Aratako/Semantic-DACVAE-Japanese-32dim` MIT) | OK | Distilled from MIT-licensed v5-Small by DeNA. Model cards prohibit impersonation without consent, deepfakes, and misinformation. SilentCipher watermarking remains in effect |
| Piper | GPL-3.0 | MIT | Caution | The default voice `en_US-lessac-medium` is trained on the Blizzard 2013 dataset (Lessac Technologies), which is research-only and prohibits commercial use |
| Piper-Plus | MIT | MIT | OK | |
| LongTail-TTS | [MIT](https://github.com/SakanaAI/longtail-tts/blob/e64d128e071ade6980b260755713e7fcbeebb3e9/LICENSE) (Sakana AI), [Apache 2.0](https://github.com/QwenLM/Qwen3-TTS/blob/022e286b98fbec7e1e916cb940cdf532cd9f488e/LICENSE) (qwen-tts) | [Sakana AI LongTail-TTS Non-Commercial License v1.0](https://huggingface.co/SakanaAI/longtail-tts/blob/3b3882787e4ca1bf8ee3d2768d42c7f34fcd37b2/LICENSE) | Not allowed | Speaker assets, derivatives and outputs are also non-commercial only. No third-party inference, even for free. Do not share the URL. Credit LongTail-TTS by Sakana AI and clearly identify shared speech as AI-generated. |
| Qwen3-TTS | Apache 2.0 | Apache 2.0 | OK | |
| VoXtream3 | MIT | CC-BY-NC-4.0 | No | Japanese prompts CC BY 4.0. eSpeak NG GPL-3.0-or-later |
| VoxCPM2 | Apache 2.0 | Apache 2.0 | OK | |
| MOSS-TTS-Nano | Apache 2.0 | Apache 2.0 | OK | 100M params, CPU OK |
| MOSS-TTS-v1.5 | Apache 2.0 | Apache 2.0 | OK | 8B params, **A100 required** (~22GB resident at load + audio tokenizer; L4 22GB is insufficient). 31 languages incl JP. Zero-shot voice cloning |
| MOSS-TTS-Local-v1.5 | Apache 2.0 | Apache 2.0 | OK | ~4B MossTTSLocal params, verified on L4 (~12.4GB; the 8B v1.5 OOMs there). 48kHz stereo. 31 languages incl JP. Zero-shot voice cloning |
| NeuTTS-Mini-1 | NeuTTS Open License 1.1 | NeuTTS Open License 1.1 | Conditional | Check at USD 1M annual revenue or above. Includes outputs. Perth watermark |
| NeuTTS | Apache 2.0 | Apache 2.0 (Air) / NeuTTS Open License 1.0 (Nano) | OK (Air) / Check terms (Nano) | Voice cloning. EN / ES / DE / FR |
| TinyTTS | Apache 2.0 | Apache 2.0 | OK | |
| awa-tts | Apache-2.0 | Apache-2.0 | OK | Japanese only. Training audio unspecified |
| chibi-tts | Apache 2.0 ([chibi-tts](https://github.com/simulacra-inc/chibi-tts/blob/3434ee5d6ce0ce844a524ae7e73387c321b34867/LICENSE), [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi/blob/14a55e047fb4457ca527c20e04637280786b8268/LICENSE)) | Apache 2.0 ([chibi-yomi](https://huggingface.co/simulacra-inc/chibi-yomi/blob/d76d99c3c193db5bdd3086cb1723e80fb70749fd/README.md), [chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts/blob/f1d97065f3bd87586e2af41aef24e9acc8569c95/README.md), [torano](https://huggingface.co/tlano/chibi-tts-torano/blob/1e79e7cfd78126bb22f2d6375e65f4ef5cbd86d0/README.md), [shitora](https://huggingface.co/pipolll/chibi-tts-shitora/blob/9a7f2e890ed236de2a832d7aa3c6ae389b14da1e/README.md), [ailog](https://huggingface.co/AILogDev/chibi-tts-ailog/blob/c40de7f23ed963e0195401d69d13c51a4cd90839/README.md)) | OK | Include the license and retain applicable NOTICE and attribution when redistributing. |
| tsubu-tts | Apache-2.0 | No separate license stated for `sasayaki.tsubu` | Check terms | Keep NOTICE.txt on redistribution |
| kome-tts | [Apache 2.0](https://github.com/satoru-net/kome-tts/blob/244108d8cb5993b39b908f722d8a200032b3c92a/LICENSE) | [Apache 2.0](https://github.com/satoru-net/kome-tts/blob/244108d8cb5993b39b908f722d8a200032b3c92a/NOTICE) | OK | Retain the [NOTICE](https://github.com/satoru-net/kome-tts/blob/244108d8cb5993b39b908f722d8a200032b3c92a/NOTICE) and the [IPADIC notice](https://github.com/satoru-net/kome-tts/blob/244108d8cb5993b39b908f722d8a200032b3c92a/standalone/LICENSE-ipadic.txt) for the mame-yomi dictionary when redistributing. |
| mame-tts | [Apache 2.0](https://github.com/shunmoridev/mame-tts/blob/f44c29d238e4d8ee122990a276c34e3d9fbbbfb8/LICENSE) | [Apache 2.0](https://huggingface.co/shunmoridev/mame-tts/blob/76044685f94f81dc08041c047a6a36e8b289ae2c/README.md) | OK | Retain [NOTICE](https://github.com/shunmoridev/mame-tts/blob/f44c29d238e4d8ee122990a276c34e3d9fbbbfb8/NOTICE) and the chibi-tts, IPADIC and CMUdict notices in [LICENSES](https://github.com/shunmoridev/mame-tts/tree/f44c29d238e4d8ee122990a276c34e3d9fbbbfb8/LICENSES) when redistributing. |
| tiny-voca | [Apache 2.0](https://github.com/n4ze3m/tiny-voca/blob/0eea2be213b53ec0b1949c169b80e611544718e1/LICENSE) | [Apache 2.0](https://huggingface.co/n4ze3m/tiny-voca/blob/1e73262226dbf4ef02e9df277e81aaa1db5ce16c/LICENSE) | OK | Keep the phonemizer's [CMUdict](https://huggingface.co/n4ze3m/tiny-voca/blob/1e73262226dbf4ef02e9df277e81aaa1db5ce16c/phonemizer/LICENSE.cmudict) and [homograph data](https://huggingface.co/n4ze3m/tiny-voca/blob/1e73262226dbf4ef02e9df277e81aaa1db5ce16c/phonemizer/LICENSE.homograph-data) notices when redistributing its data. |
| KittenTTS | Apache 2.0 | Apache 2.0 | OK | English-only CPU ONNX TTS. Eight preset voices. Developer preview; wrapper pins v0.8.1 |
| KittenTTS-2-Mini | Apache-2.0 | Apache-2.0 | OK | Voice packs and bundled G2P also Apache-2.0. No cloning |
| KittenTTS-2 | Apache 2.0 (`kittenml`) | Stellon Labs Community License (`KittenML/kitten-tts-2`); `speaker/` MIT; s3gen decoder MIT (`ResembleAI/chatterbox-turbo`) | Conditional | Free for research and non-commercial use. Commercial use requires registering with Stellon Labs and ends above USD 1M annual revenue or total funding. Ship the license and notice and display "Powered by KittenML". No training other models on outputs |
| Sine-Wave-TTS | MIT | N/A (no model weights) | OK | Japanese electronic vocalization, not intelligible speech. CPU only. Kuromoji-based analysis |
| Serifu-TTS | CC BY-SA 4.0 | CC BY-SA 4.0 (`models/decoder.onnx` MIT) | Conditional | Credit and indicate changes. Share adaptations alike. No blanket output rule specified |
| Supertonic | MIT | OpenRAIL-M | OK | 31 languages incl JP/KO/EN. CPU OK (ONNX). Use-based ethical restrictions (no impersonation/deepfakes) |
| Voxtral-TTS | — | CC BY-NC 4.0 | Not allowed | Via vLLM + vllm-omni. Non-commercial due to voice dataset license constraints |
| Orpheus-TTS | Apache 2.0 | Apache 2.0 + Llama 3.2 Community License | Caution | Llama-3.2-3B-Instruct base; Llama Community License applies in practice. EN only. **Currently not working: weights are HF-gated and require Llama 3.2 license acceptance + `HF_TOKEN`** |
| CosyVoice2 | Apache 2.0 | Apache 2.0 | OK | Multilingual incl JP. Zero-shot voice cloning. Requires Python 3.10 venv |
| CosyVoice3 | Apache 2.0 | Apache 2.0 | OK | 0.5B; 9 languages incl JP + Chinese dialects. Voice cloning and instruction control. Japanese input requires Katakana |
| Spark-TTS | Apache 2.0 | CC BY-NC-SA 4.0 | Not allowed | EN / ZH only. Weights re-licensed from Apache 2.0 due to training-data constraints |
| Sarashina-TTS | — | Sarashina Model NonCommercial License | Not allowed | Japanese / English. Zero-shot voice cloning. Output contains a SilentCipher watermark (do not remove) |
| F5-TTS | MIT | CC-BY-NC | Not allowed (model) | Model weights are non-commercial due to Emilia dataset constraints |
| Chatterbox Multilingual V3 | MIT | MIT | OK | 0.5B, 23 languages incl JP. Zero-shot voice cloning. Perth watermark is retained |
| ZeroTTS | MIT | MIT (`zeroweight-ai/ZeroTTS`) | OK | Vietnamese CPU/ONNX TTS with preset voice latents. Public package cannot encode new voices. Bundled MOSS codec decoder is Apache-2.0 |
| Zonos | Apache 2.0 | Apache 2.0 | OK | EN/JA/ZH/FR/DE. Zero-shot voice cloning. Requires `espeak-ng` |
| ZONOS2 | MIT | Apache 2.0 | OK | 41 languages (tier-1 EN/ZH/JA). Zero-shot voice cloning. Mini-SGLang backend; GPU sm_80+ (L4/A100) |
| ZONOS3-Mini | [MIT](https://github.com/Zyphra/ZONOS3-Mini/blob/main/LICENSE) | [Apache 2.0](https://huggingface.co/Zyphra/ZONOS3-Mini-hf#license) | OK | Official Transformers checkpoint with bundled ZAC-1 decoder. Code includes third-party MIT, Apache 2.0 and BSD-2-Clause components. |
| OuteTTS (0.6B) | Apache 2.0 | Apache 2.0 | OK | Multilingual incl JP. CPU OK. Voice cloning |
| OuteTTS (1B)   | Apache 2.0 | CC-BY-NC-SA-4.0 + Llama 3.2 Community License | Not allowed | Llama-3.2-based; non-commercial weights |
| Dia | Apache 2.0 | Apache 2.0 | OK | EN only. Multi-speaker `[S1]`/`[S2]` dialogue TTS |
| Kyutai-TTS | MIT (Python) / Apache 2.0 (Rust) | CC-BY-4.0 | OK (with attribution) | EN / FR. DSM-based streaming TTS. GPU recommended |
| Pokka | Apache-2.0 | Apache-2.0 | Conditional | Kyutai Mimi is CC-BY-4.0. Check each preset license. |
| Pocket-TTS (model) | MIT | CC-BY-4.0 | OK (with attribution) | 100M params, CPU-only. EN / FR / DE / IT / PT / ES |
| Pocket-TTS (voices) | — | Per-voice (mixed) | Check per voice | Voice licenses listed at [kyutai/tts-voices](https://huggingface.co/kyutai/tts-voices); upstream prohibits non-consensual impersonation |
| Phonon | [MIT](https://github.com/gradium-ai/xn-ptts/blob/v0.7.1/LICENSE-MIT) OR [Apache 2.0](https://github.com/gradium-ai/xn-ptts/blob/v0.7.1/LICENSE-APACHE) | [Apache 2.0](https://huggingface.co/gradium/phonon-31m-en/blob/8f7a37c94a4c58b04c8287300c53f11d2e208eae/LICENSE) | OK | Gradium 31M English Q8 checkpoint, tokenizer, and bundled voice. |
| OpenVoice-V2 | MIT | MIT | OK | Multilingual (incl JP). Voice cloning. Currently not working: `av==10` (via `faster-whisper==0.9.0` pin) won't build on Python 3.13 |
| VibeVoice-Realtime | MIT | MIT | Caution (research/R&D only) | 0.5B single-speaker streaming model. English supported; JP + 8 languages experimental. No voice cloning. Audible AI disclosure + provenance watermark |
| OmniVoice | Apache 2.0 | CC-BY-NC | **Not allowed** | 0.6B, 600+ languages, auto/design/clone. Bundled Higgs Audio 2 tokenizer has a separate Boson Community License (>100k annual users require expanded license; attribution/redistribution restrictions) |
| FireRedTTS2 | Apache 2.0 | Apache 2.0 | Caution | 1.5B, 7 languages incl JP, monologue or 4-speaker dialogue. Upstream limits zero-shot cloning to academic research |
| IndexTTS2 | Bilibili Model Use License | Bilibili Model Use License + CC-BY-NC-4.0 MaskGCT codec | **Not allowed** | EN/ZH zero-shot cloning with independent emotion control. Separate Bilibili permission at >100M monthly users or >RMB 1B annual revenue. Public release does not enable precise duration control |
| IndexTTS-2.5 | [bilibili Model Use License](https://github.com/index-tts/index-tts/blob/d9e41aac89fd00b3d71497fddb287b7f24613712/LICENSE) | [bilibili Model Use License](https://huggingface.co/IndexTeam/IndexTTS-2.5/blob/c39ce5ba981572cb187443877ff559dfb246ce63/LICENSE) (including bundled codec) | Conditional | Separate written license above 100M monthly active users or RMB 1B annual revenue. License and copyright notices must be retained. |
| Fish-Speech | Apache 2.0 | Apache 2.0 | OK | Requires A100/L4 GPU (VRAM 24GB+) |
| MeloTTS | MIT | MIT (per-language weight repos) | OK | Not working on Colab (Rust toolchain required by `tokenizers`) |
| Style-Bert-VITS2 | AGPL-3.0 | CC-BY-SA-4.0 (`litagin/style_bert_vits2_jvnv`, inherited from the JVNV corpus) | Caution | Copyleft: AGPL §13 requires source disclosure to network users; CC-BY-SA requires attribution + share-alike. Not working on Colab |
| Bark | MIT | MIT | OK | 13 languages incl JP. Generative (laughter / SFX). Author labels weights as research-oriented |
| ChatTTS | AGPL-3.0+ | CC BY-NC 4.0 | **Not allowed** | EN / ZH conversational TTS. Weights contain intentional high-frequency noise to deter misuse |
| CSM-1B | Apache 2.0 | Apache 2.0 | OK | EN only. Conversational. Llama-3.2-1B is also pulled in (Llama 3.2 Community License). HF gated |
| MisoTTS | Modified MIT | Modified MIT | OK | 8B Sesame-CSM fork, **A100 required** (~32GB F32 ckpt → ~16GB bf16). English-centric. Tokenizer from ungated `unsloth/Llama-3.2-1B` mirror (Llama 3.2 Community License still applies; no `HF_TOKEN` needed). Zero-shot voice cloning. SilentCipher watermark. >50M MAU or >$10M/mo revenue must display "Miso Labs" in the UI |
| StyleTTS2 (code) | MIT | — | — | Uses sidharthrajaram/StyleTTS2 (MIT, gruut-based — avoids upstream's GPL phonemizer) |
| StyleTTS2 (LibriTTS weights) | — | Custom (yl4579/StyleTTS2-LibriTTS) | Caution | Requires disclosing that audio is synthesized; voice cloning needs explicit consent |
| MaskGCT | MIT | CC BY-NC 4.0 | **Not allowed** | EN / ZH zero-shot voice cloning. Weights are non-commercial |
| GPT-SoVITS | MIT | MIT | OK | ZH / EN / JA / KO / YUE few-shot voice cloning. Reference audio + transcript required |
| Higgs-Audio-v2 (code) | Apache 2.0 | — | — | LLM-based audio foundation model. EN focus |
| Higgs-Audio-v2 (weights) | — | Boson Higgs Audio 2 Community License | Caution | Llama-derived community license. Restricted: >100k MAU needs extra license; outputs cannot be used to train other LLMs |
| Higgs-Audio-v3 (code) | Apache 2.0 | — | — | Served by SGLang-Omni. 4B chat-native TTS, 100+ languages incl. Japanese |
| Higgs-Audio-v3 (weights) | — | Boson Higgs Audio v3 Research and Non-Commercial License | Caution | **Non-commercial only.** Personal use / short-term eval permitted; hosted API / production / revenue need a separate commercial license. Ungated download (no HF_TOKEN) |
| dots.tts | Apache 2.0 | Apache 2.0 | OK | 2B continuous AR TTS, 24 languages incl. Japanese, zero-shot cloning. Code and all checkpoints (base / soar / mf) are Apache-2.0. Backbone initialized from Qwen2.5-1.5B-Base. Ungated download (no HF_TOKEN) |
| LFM2.5-Audio-JP | LFM Open License v1.0 | LFM Open License v1.0 | Caution | Japanese-only speech-text model, TTS path. Commercial OK **under $10M annual revenue**; above that needs a separate commercial license. Ungated (no HF_TOKEN) |
| LFM2.5-Audio-JP (audio encoder) | Apache 2.0 | — | OK | FastConformer encoder derived from NVIDIA NeMo |
| LFM2.5-Audio-JP (audio codec / Mimi) | — | CC-BY 4.0 | OK | Kyutai Mimi codec (24 kHz, 8 codebooks); attribution required |
| Magpie-TTS | [Apache 2.0](https://github.com/NVIDIA-NeMo/Speech/blob/24c4f58a764350a62248094c70e487892e9d1a00/LICENSE) (NeMo Speech) | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) (v2607), [NVIDIA Open Model License (June 2024)](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf) (NanoCodec) | OK under license terms | Commercial use permitted. Redistributing weights requires the applicable license and NVIDIA attribution notice. |
| Ming-3.0-TTS | [MIT](https://github.com/inclusionAI/Ming-3.0-tts/blob/c88c023ea6ccc08fd1e7a1d289cb6246c21deff1/LICENSE) | [MIT](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B/blob/ffd36ab5764c39c7e5565dfed66a3aeeced58ab9/LICENSE) | OK | Retain the copyright and MIT permission notices when redistributing. |
| Ming-omni-TTS | MIT | Apache 2.0 | OK | 16.8B-A3B MoE audio LM (~3B active), **A100 40GB required** (~34GB bf16 weights). Chinese/English-centric, dialect control. Zero-shot cloning. Code MIT (GitHub), weights Apache-2.0 (HF card). Ungated download (no HF_TOKEN) |
| Drama-3-Japanese-v2 | MIT ([speech.cpp](https://github.com/nyosegawa/speech.cpp/blob/a32deb7a439d3329af5d1d302ef72884bf0999bf/LICENSE), [ggml](https://github.com/nyosegawa/ggml/blob/2e0321200c448d94b3528ff69e432125967a8430/LICENSE), [PRQ](https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-v2-speech-cpp-gguf/blob/98e5763128de015487fe2fffe2df8c531bae6a31/NOTICE)) | [Fish Audio Community License v1.0](https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-v2-speech-cpp-gguf/blob/98e5763128de015487fe2fffe2df8c531bae6a31/LICENSE) | Conditional | Built with Fish Audio. Commercial use generally requires annual revenue below USD 500,000. A Hosted Service for third parties requires a separate written agreement regardless of revenue. |
| drama3-small | Apache-2.0 (audio.cpp, `JarodMica/audio.cpp`) | Fish Audio Community License v1.0 (`pentacoxian-dev/drama3-small-GGUF`, derivative of `fishaudio/drama-3`) | Conditional | Free for research / non-commercial use; commercial use only below USD 500k annual revenue; **Hosted Service for third parties needs a separate Fish Audio license**; display "Built with Fish Audio". No voice imitation without consent, no impersonation, no training other speech models on outputs |
| drama3-small (`--drama3-model japanese`) | Apache-2.0 (audio.cpp, `JarodMica/audio.cpp`) | Fish Audio Community License v1.0 (`StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf`, quantized from `Aratako/Drama-3-Japanese`, a fine-tune of `fishaudio/drama-3`) | Conditional | Same terms as drama3-small: commercial use only below USD 500k annual revenue; **no Hosted Service for third parties**; display "Built with Fish Audio" |
| DramaBox | LTX-2 Community License (Lightricks) | LTX-2 Community License | **Not allowed without commercial license** for orgs with annual revenue $10M+ | English. Non-compete clause; redistributions must propagate the same license. Perth watermark always applied |
| Scenema (code) | MIT | — | — | Repo: `ScenemaAI/scenema-audio` |
| Scenema (audio weights) | — | LTX-2 Community License (Lightricks) | **Not allowed without commercial license** for orgs with annual revenue $10M+ | Audio transformer is derived from LTX-2.3; the LTX-2 Community License flows through. Same caveats as DramaBox (non-compete, acceptable-use restrictions, propagation requirement) |
| Scenema (Gemma 3 12B IT) | — | Gemma Terms of Use (Google) | Caution | HF-gated; accept on the model card and set `HF_TOKEN`. Commercial use is permitted under Gemma terms but the prohibited-use policy applies |
| MioTTS (code) | MIT | — | OK | Repo: `Aratako/MioTTS-Inference`. LLM client (`/v1/chat/completions`) + MioCodec decode. Ungated weights, no `HF_TOKEN` |
| MioTTS-1.7B (default) / MioTTS-0.6B | — | Apache 2.0 | OK | Backbone fine-tunes of `Qwen3-1.7B-Base` / `Qwen3-0.6B-Base` (both Apache 2.0). Default shipped GGUF is `MioTTS-1.7B-Q8_0.gguf` |
| MioTTS-0.4B / 1.2B / 2.6B | — | LFM Open License v1.0 | OK under revenue cap | LFM-backbone variants. Commercial use allowed below the $10M annual-revenue cap (same family as LFM2.5-Audio-JP) |
| MioTTS-0.1B | — | Falcon-LLM License | Caution | Falcon-backbone variant; review the Falcon-LLM License before commercial use |
| MioCodec | — | Apache 2.0 | OK | `Aratako/MioCodec-25Hz-44.1kHz-v2`, 25 Hz → 44.1 kHz |
| MioTTS default presets | — | **Non-commercial** | **Not allowed** | `jp_female` / `jp_male` / `en_female` / `en_male` are derived from T5Gemma-TTS / Gemini 2.5 Pro TTS → audio synthesized with them cannot be used commercially. Use `voice="clone"` with your own audio for commercial use |
| Vyvo-Multilingual (code) | Apache 2.0 | — | OK | 0.9B Qwen3-0.6B-backbone LLM-TTS. Zero-shot cloning only (no built-in speaker; reference audio + transcript required). In-process via transformers; ungated download (no HF_TOKEN) |
| Vyvo-Multilingual-v0.1 (default) | — | Apache 2.0 | OK | EN / JA base checkpoint (Japanese quality limited) |
| Vyvo-Multilingual-EN-FT-v0.1 | — | MIT | OK | English-only fine-tune of the base (single expressive speaker). Derivative, not a newer generation; same architecture / token layout / Mimi codec |
| Vyvo-Multilingual-JA-FT-v0.1 | — | MIT | OK (license) | Japanese-only fine-tune of the base (single speaker). Derivative, not a newer generation; same architecture / token layout / Mimi codec. ⚠️ Could not verify normal-quality generation on our side; prefer the base for Japanese |
| Vyvo-Multilingual (audio codec / Mimi) | — | CC-BY 4.0 | OK (with attribution) | Kyutai `kyutai/mimi` codec (24 kHz, 32 codebooks); always loaded for encode/decode — attribution to Kyutai required |
| speech.cpp (code) | MIT | — | OK | One C++/ggml executable serving the models below over OpenAI's audio API |
| speech.cpp: Qwen3-TTS 0.6B / 1.7B CustomVoice GGUF (default `qwen3-tts-0.6b`) | — | Apache 2.0 (`sakasegawa/Qwen3-TTS-12Hz-*-CustomVoice-GGUF`, from `Qwen/Qwen3-TTS-12Hz-*-CustomVoice`) | OK | Nine named speakers, no cloning |
| speech.cpp: Irodori-TTS v4.1-Small / Small-MF GGUF | — | MIT (`sakasegawa/Irodori-TTS-v4.1-Small{,-MF}-GGUF`, from `Aratako/Irodori-TTS-v4.1-Small{,-MF}`) | OK | Ethical restrictions: no cloning without consent, no deepfakes / misinformation. **No SilentCipher watermark in this port** |
| speech.cpp: Semantic-DACVAE-Japanese-32dim codec (inside the Irodori GGUF) | — | MIT (`Aratako/Semantic-DACVAE-Japanese-32dim`) | OK | Derives from Meta's `facebook/dacvae-watermarked` (Apache 2.0) |

**About Piper**: The `piper-tts` package is GPL-3.0. Also, the default `en_US-lessac-medium` voice is trained on the Blizzard 2013 dataset provided by Lessac Technologies, and its license prohibits commercial use. If you need commercial use, choose another voice model trained with a permissive license.

This repository itself is intended for short-term operational verification and technical evaluation.

## Notes

- On Colab's managed runtime, external exposure and proxy usage are not suitable for continuous operation. This repository is for short-term verification only.
- Because each engine has heavy dependencies, switching between engines assumes a runtime restart.
- For the license of each engine and voice model, please check the "License" section above and each project's official information.

## References

- OpenAI Audio Speech API
  https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create
- ACE Music v1 Flash
  https://github.com/ACE-Music/ACE-Music-V1-Flash
- ACE Music v1 Flash weights
  https://huggingface.co/ACE-Music/ACE-Music-V1-Flash
- ACE Music
  https://acemusic.ai
- Audio8-TTS
  https://github.com/Audio8-AI/Audio8_TTS
- Audio8-TTS Preview 0.6B weights
  https://huggingface.co/Audio8/Audio8-TTS-Preview-0.6b
- Audio8-TTS-Realistic-Air
  https://huggingface.co/Edge0/Audio8-TTS-Realistic-Air
- Breeze TTS 2
  https://github.com/breezeblue-ai/breeze-tts
- Breeze TTS 2 weights and license
  https://huggingface.co/BreezeBlue/Breeze-TTS-2
- Irodori-TTS
  https://github.com/Aratako/Irodori-TTS
- Irodori-TTS v4.1-Small weights (default)
  https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small
- Irodori-TTS v4-Small weights (previous)
  https://huggingface.co/Aratako/Irodori-TTS-v4-Small
- Irodori-TTS v4-Large weights
  https://huggingface.co/Aratako/Irodori-TTS-v4-Large
- Irodori-TTS v4-Large quantized weights
  https://huggingface.co/Aratako/Irodori-TTS-v4-Large-Quantized
- Irodori-TTS v4.1 Anime weights (third-party fine-tune)
  https://huggingface.co/phasefield-audio/Irodori-TTS-v4.1-Anime
- Irodori-TTS-Lite
  https://github.com/kizuna-intelligence/Irodori-TTS-Lite
- Irodori-TTS v4.1-Small-MF weights
  https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-MF
- Irodori-TTS v5-Small weights
  https://huggingface.co/Aratako/Irodori-TTS-v5-Small
- Irodori-TTS v5-Small quantized weights
  https://huggingface.co/Aratako/Irodori-TTS-v5-Small-Quantized
- Irodori-TTS v5-Small PDD distilled weights (DeNA)
  https://huggingface.co/collections/dena-ai/irodori-tts-distill
- Semantic-DACVAE-Japanese-32dim distilled decoders (DeNA)
  https://huggingface.co/dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder
- ZeroTTS
  https://github.com/zeroweight-ai/ZeroTTS
- ZeroTTS weights
  https://huggingface.co/zeroweight-ai/ZeroTTS
- Kokoro
  https://github.com/hexgrad/kokoro
- Kokoro-ONNX
  https://huggingface.co/nvidia/kokoro-82M-onnx-opt
- MeloTTS
  https://github.com/myshell-ai/MeloTTS
- Style-Bert-VITS2
  https://github.com/litagin02/Style-Bert-VITS2
- Piper
  https://github.com/OHF-Voice/piper1-gpl
- Piper-Plus
  https://github.com/ayutaz/piper-plus
- LongTail-TTS (Sakana AI)
  https://github.com/SakanaAI/longtail-tts
- LongTail-TTS (Hugging Face)
  https://huggingface.co/SakanaAI/longtail-tts
- Qwen3-TTS
  https://github.com/QwenLM/Qwen3-TTS
- VoXtream3
  https://github.com/herimor/voxtream/tree/5035127fae089522327a28834be59c49495d85fc
  https://huggingface.co/herimor/voxtream3/tree/85b52c66842b2b6547455be1c258a25d306b09b4
  https://huggingface.co/datasets/herimor/voxtream3-prompts/tree/4a5ec4e45db13c1f0c27c9b406fbe7f96dcc82e4
- VoxCPM2
  https://github.com/OpenBMB/VoxCPM
- TinyTTS
  https://github.com/ecyht2/tiny-tts
- awa-tts
  https://github.com/sizumita/awa-tts/tree/af1a0b2173c25994cdaa5096a0d455ed5d60714e
- chibi-tts
  https://github.com/simulacra-inc/chibi-tts
- chibi-yomi
  https://github.com/simulacra-inc/chibi-yomi
- tsubu-tts
  https://github.com/852wa/tsubu-tts/tree/aff8c6dca8f4094919c431901ad62fe468e97e73
- kome-tts
  https://github.com/satoru-net/kome-tts
- kome-tts (standalone)
  https://github.com/satoru-net/kome-tts/tree/244108d8cb5993b39b908f722d8a200032b3c92a/standalone
- mame-tts
  https://github.com/shunmoridev/mame-tts
- mame-tts [NOTICE](https://github.com/shunmoridev/mame-tts/blob/f44c29d238e4d8ee122990a276c34e3d9fbbbfb8/NOTICE) / [LICENSES](https://github.com/shunmoridev/mame-tts/tree/f44c29d238e4d8ee122990a276c34e3d9fbbbfb8/LICENSES)
- tiny-voca
  https://github.com/n4ze3m/tiny-voca
- tiny-voca weights
  https://huggingface.co/n4ze3m/tiny-voca
- KittenTTS
  https://github.com/KittenML/KittenTTS
- KittenTTS-2-Mini
  https://huggingface.co/KittenML/kitten-tts-2-mini/tree/8e89ae2a718ee4bb893c67d67657e520e6112faf
  https://github.com/KittenML/KittenTTS/tree/7dbd28f8d5183a2c1657675977813c91fb6d2c0c
- KittenTTS 2
  https://huggingface.co/KittenML/kitten-tts-2
- Sine-Wave-TTS
  https://github.com/shinshin86/sine-wave-tts
- Serifu-TTS
  https://huggingface.co/erlidev/serifu-tts/tree/543ccd5c647bf3d3bd1caba38d334b9536131ab6
- Supertonic
  https://github.com/supertone-inc/supertonic
- MOSS-TTS-Nano
  https://github.com/OpenMOSS/MOSS-TTS-Nano
- MOSS-TTS-v1.5
  https://github.com/OpenMOSS/MOSS-TTS
- MOSS-TTS-Local-v1.5
  https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5
- NeuTTS-Mini-1
  https://huggingface.co/neuphonic/neutts-mini-1
  https://github.com/neuphonic/neutts/tree/508ae30ef672c0c523365d1671fbbd29851ada4d
- NeuTTS
  https://github.com/neuphonic/neutts
- Voxtral-TTS
  https://huggingface.co/mistralai/Voxtral-4B-TTS-2603
- Sarashina-TTS
  https://github.com/sbintuitions/sarashina2.2-tts
- F5-TTS
  https://github.com/SWivid/F5-TTS
- Chatterbox
  https://github.com/resemble-ai/chatterbox
- Zonos
  https://github.com/Zyphra/Zonos
- ZONOS2
  https://github.com/Zyphra/Zonos2
- ZONOS3-Mini
  https://github.com/Zyphra/ZONOS3-Mini
- OuteTTS
  https://github.com/edwko/OuteTTS
- Dia
  https://github.com/nari-labs/dia
- Kyutai-TTS (delayed-streams-modeling)
  https://github.com/kyutai-labs/delayed-streams-modeling
- Pokka
  https://huggingface.co/bgub/pokka/tree/b446ce463298e0b45565b8885c6ab5d74b5e141e
  https://github.com/bgub/pokka/tree/6a4f6f812abaf599062b551a53387ab70b23e760
- Pocket-TTS
  https://github.com/kyutai-labs/pocket-tts
- Phonon runtime
  https://github.com/gradium-ai/xn-ptts
- Phonon 31M English
  https://huggingface.co/gradium/phonon-31m-en
- Orpheus-TTS
  https://github.com/canopyai/Orpheus-TTS
- Spark-TTS
  https://github.com/SparkAudio/Spark-TTS
- OpenVoice
  https://github.com/myshell-ai/OpenVoice
- VibeVoice
  https://github.com/microsoft/VibeVoice
- VibeVoice-Realtime-0.5B
  https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B
- OmniVoice
  https://github.com/k2-fsa/OmniVoice
- OmniVoice model
  https://huggingface.co/k2-fsa/OmniVoice
- FireRedTTS2
  https://github.com/FireRedTeam/FireRedTTS2
- FireRedTTS2 model
  https://huggingface.co/FireRedTeam/FireRedTTS2
- IndexTTS2
  https://github.com/index-tts/index-tts
- IndexTTS2 model
  https://huggingface.co/IndexTeam/IndexTTS-2
- IndexTTS-2.5
  https://huggingface.co/IndexTeam/IndexTTS-2.5
- Fish Speech
  https://github.com/fishaudio/fish-speech
- CosyVoice
  https://github.com/FunAudioLLM/CosyVoice
- CosyVoice3 model
  https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512
- Bark
  https://github.com/suno-ai/bark
- ChatTTS
  https://github.com/2noise/ChatTTS
- CSM (Conversational Speech Model)
  https://github.com/SesameAILabs/csm
- MisoTTS
  https://github.com/MisoLabsAI/MisoTTS
- StyleTTS 2 (upstream)
  https://github.com/yl4579/StyleTTS2
- StyleTTS 2 (pip-installable fork)
  https://github.com/sidharthrajaram/StyleTTS2
- MaskGCT (Amphion)
  https://github.com/open-mmlab/Amphion/tree/main/models/tts/maskgct
- GPT-SoVITS
  https://github.com/RVC-Boss/GPT-SoVITS
- Higgs Audio v2
  https://github.com/boson-ai/higgs-audio
- Higgs Audio v3 (Hugging Face)
  https://huggingface.co/bosonai/higgs-audio-v3-tts-4b
- SGLang-Omni (Higgs Audio v3 backend)
  https://github.com/sgl-project/sglang-omni
- dots.tts
  https://github.com/rednote-hilab/dots.tts
- dots.tts (Hugging Face)
  https://huggingface.co/rednote-hilab/dots.tts-base
- LFM2.5-Audio-JP (Hugging Face)
  https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP
- Magpie-TTS
  https://huggingface.co/nvidia/magpie_tts_multilingual_357m
- Magpie-TTS NanoCodec
  https://huggingface.co/nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps
- liquid-audio (LFM2-Audio library)
  https://github.com/Liquid4All/liquid-audio
- Ming-3.0-TTS
  https://github.com/inclusionAI/Ming-3.0-tts
- Ming-3.0-TTS 0.5B (Hugging Face)
  https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B
- Ming-omni-tts
  https://github.com/inclusionAI/Ming-omni-tts
- Ming-omni-tts-16.8B-A3B (Hugging Face)
  https://huggingface.co/inclusionAI/Ming-omni-tts-16.8B-A3B
- Drama-3-Japanese-v2
  https://huggingface.co/Aratako/Drama-3-Japanese-v2
- Drama-3-Japanese-v2 GGUF
  https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-v2-speech-cpp-gguf
- speech.cpp v0.20.2
  https://github.com/nyosegawa/speech.cpp/blob/a32deb7a439d3329af5d1d302ef72884bf0999bf/docs/server.md
- drama3-small (Hugging Face)
  https://huggingface.co/pentacoxian-dev/drama3-small-GGUF
- Drama-3-Japanese GGUF (Hugging Face)
  https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf
- Aratako/Drama-3-Japanese (Hugging Face)
  https://huggingface.co/Aratako/Drama-3-Japanese
- Fish Audio Drama 3 (Hugging Face)
  https://huggingface.co/fishaudio/drama-3
- audio.cpp
  https://github.com/JarodMica/audio.cpp
- DramaBox
  https://github.com/resemble-ai/DramaBox
- DramaBox (Hugging Face)
  https://huggingface.co/ResembleAI/Dramabox
- Scenema Audio
  https://github.com/ScenemaAI/scenema-audio
- Scenema Audio (Hugging Face)
  https://huggingface.co/ScenemaAI/scenema-audio
- MioTTS-Inference
  https://github.com/Aratako/MioTTS-Inference
- MioTTS-1.7B (Hugging Face)
  https://huggingface.co/Aratako/MioTTS-1.7B
- MioTTS-GGUF (Hugging Face)
  https://huggingface.co/Aratako/MioTTS-GGUF
- MioCodec
  https://github.com/Aratako/MioCodec
- llama-cpp-python
  https://github.com/abetlen/llama-cpp-python
- Vyvo-Multilingual-v0.1 (Hugging Face)
  https://huggingface.co/Vyvo/Vyvo-Multilingual-v0.1
- Vyvo-Multilingual-EN-FT-v0.1 (Hugging Face)
  https://huggingface.co/Vyvo/Vyvo-Multilingual-EN-FT-v0.1
- Vyvo-Multilingual-JA-FT-v0.1 (Hugging Face)
  https://huggingface.co/Vyvo/Vyvo-Multilingual-JA-FT-v0.1
- Kyutai Mimi codec (Hugging Face)
  https://huggingface.co/kyutai/mimi
- speech.cpp
  https://github.com/nyosegawa/speech.cpp
- speech.cpp Qwen3-TTS 0.6B CustomVoice GGUF (Hugging Face)
  https://huggingface.co/sakasegawa/Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF
- speech.cpp Qwen3-TTS 1.7B CustomVoice GGUF (Hugging Face)
  https://huggingface.co/sakasegawa/Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF
- speech.cpp Irodori-TTS v4.1-Small-MF GGUF (Hugging Face)
  https://huggingface.co/sakasegawa/Irodori-TTS-v4.1-Small-MF-GGUF
- speech.cpp Irodori-TTS v4.1-Small GGUF (Hugging Face)
  https://huggingface.co/sakasegawa/Irodori-TTS-v4.1-Small-GGUF
- Semantic-DACVAE-Japanese-32dim codec (Hugging Face)
  https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim
