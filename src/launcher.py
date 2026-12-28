from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import time

from src.config import (
    KOKORO_ONNX_VOICE_PRESETS,
    KOKORO_VOICE_PRESETS,
    MELO_VOICE_PRESETS,
    NEUTTS_VOICE_PRESETS,
    Settings,
)
from src.installers import INSTALLERS
from src.runtime import (
    ensure_cloudflared,
    ensure_uv,
    kill_old_processes,
    pretty_print_json_url,
    run,
    tail_log,
    wait_http,
)


def resolve_selected_voice(settings: Settings) -> str:
    if settings.test_voice:
        return settings.test_voice
    if settings.engine == "LongTail-TTS":
        return "ref_audio"
    if settings.engine == "Kokoro":
        return settings.kokoro_default_voice
    if settings.engine == "Audio8-TTS":
        return settings.audio8_default_voice
    if settings.engine == "Breeze-TTS-2":
        return settings.breeze_tts2_default_voice
    if settings.engine == "ZeroTTS":
        return settings.zerotts_default_voice
    if settings.engine == "Irodori-TTS":
        return settings.irodori_default_voice
    if settings.engine == "Irodori-TTS-Large":
        return settings.irodori_large_default_voice
    if settings.engine == "Irodori-TTS-MF":
        return settings.irodori_mf_default_voice
    if settings.engine == "Irodori-TTS-v5":
        return settings.irodori_v5_default_voice
    if settings.engine == "Irodori-TTS-v5-PDD":
        return settings.irodori_v5_pdd_default_voice
    if settings.engine == "Kokoro-ONNX":
        return settings.kokoro_onnx_default_voice
    if settings.engine == "MeloTTS":
        return settings.melo_default_voice
    if settings.engine == "NeuTTS-Mini-1":
        return settings.neutts_mini_default_voice
    if settings.engine == "NeuTTS":
        return settings.neutts_default_voice
    if settings.engine == "Sarashina-TTS":
        return settings.sarashina_default_voice
    if settings.engine == "Chatterbox":
        return settings.chatterbox_default_voice
    if settings.engine == "Zonos":
        return settings.zonos_default_voice
    if settings.engine == "ZONOS2":
        return settings.zonos2_default_voice
    if settings.engine == "ZONOS3-Mini":
        return settings.zonos3_mini_default_voice
    if settings.engine == "MioTTS":
        return settings.miotts_default_voice
    if settings.engine == "OuteTTS":
        return settings.outetts_default_voice
    if settings.engine == "Dia":
        return settings.dia_default_voice
    if settings.engine == "OpenVoice-V2":
        return settings.openvoice_default_voice
    if settings.engine == "VoXtream3":
        return settings.voxtream3_default_voice
    if settings.engine == "VibeVoice-Realtime":
        return settings.vibevoice_default_speaker
    if settings.engine == "OmniVoice":
        return settings.omnivoice_default_voice
    if settings.engine == "FireRedTTS2":
        return settings.fireredtts2_default_voice
    if settings.engine == "IndexTTS2":
        return settings.indextts2_default_voice
    if settings.engine == "IndexTTS-2.5":
        return settings.indextts25_default_voice
    if settings.engine == "Kyutai-TTS":
        return settings.kyutai_default_voice
    if settings.engine == "Pokka":
        return settings.pokka_default_voice
    if settings.engine == "Pocket-TTS":
        return settings.pocket_default_voice
    if settings.engine == "Phonon":
        return "default"
    if settings.engine == "awa-tts":
        return "default"
    if settings.engine == "chibi-tts":
        return settings.chibi_tts_default_voice
    if settings.engine == "tsubu-tts":
        return "default"
    if settings.engine == "kome-tts":
        return settings.kome_tts_default_voice
    if settings.engine == "mame-tts":
        return settings.mame_tts_default_voice
    if settings.engine == "tiny-voca":
        return settings.tiny_voca_default_voice
    if settings.engine == "Orpheus-TTS":
        return settings.orpheus_default_voice
    if settings.engine == "CosyVoice2":
        return settings.cosyvoice_default_voice
    if settings.engine == "CosyVoice3":
        return settings.cosyvoice3_default_voice
    if settings.engine == "Spark-TTS":
        return settings.spark_default_voice
    if settings.engine == "Bark":
        return settings.bark_default_voice
    if settings.engine == "ChatTTS":
        return settings.chattts_default_voice
    if settings.engine == "CSM-1B":
        return settings.csm_default_voice
    if settings.engine == "MisoTTS":
        return settings.misotts_default_voice
    if settings.engine == "StyleTTS2":
        return settings.styletts2_default_voice
    if settings.engine == "MaskGCT":
        return settings.maskgct_default_voice
    if settings.engine == "GPT-SoVITS":
        return settings.gpt_sovits_default_voice
    if settings.engine == "Higgs-Audio-v2":
        return settings.higgs_default_voice
    if settings.engine == "Higgs-Audio-v3":
        return settings.higgs_v3_default_voice
    if settings.engine == "dots.tts":
        return settings.dots_tts_default_voice
    if settings.engine == "Magpie-TTS":
        return settings.magpie_tts_default_voice
    if settings.engine == "Ming-3.0-TTS":
        return settings.ming3_tts_default_voice
    if settings.engine == "Ming-omni-TTS":
        return settings.ming_omni_tts_default_voice
    if settings.engine == "KittenTTS":
        return settings.kitten_tts_default_voice
    if settings.engine == "KittenTTS-2-Mini":
        return settings.kitten_tts2_mini_default_voice
    if settings.engine == "KittenTTS-2":
        return settings.kitten_tts2_default_voice
    if settings.engine == "Serifu-TTS":
        return settings.serifu_tts_default_voice
    if settings.engine == "Supertonic":
        return settings.supertonic_default_voice
    if settings.engine == "Sine-Wave-TTS":
        return f"{settings.sine_wave_tts_default_speaker}:{settings.sine_wave_tts_default_emotion}"
    if settings.engine == "DramaBox":
        return settings.dramabox_default_voice
    if settings.engine == "Scenema":
        return settings.scenema_default_voice
    if settings.engine == "MOSS-TTS-v1.5":
        return settings.moss_tts_v1_5_default_voice
    if settings.engine == "MOSS-TTS-Local-v1.5":
        return settings.moss_local_v1_5_default_voice
    if settings.engine == "Vyvo-Multilingual":
        return settings.vyvo_default_voice
    if settings.engine == "Irodori-TTS-Anime":
        return "default"
    if settings.engine == "speech.cpp":
        return settings.speech_cpp_default_voice
    if settings.engine == "Drama-3-Japanese-v2":
        return settings.drama3_v2_default_voice
    if settings.engine == "drama3-small":
        return settings.drama3_default_voice
    if settings.engine == "ACE-Music-V1-Flash":
        return "default"
    return ""


def print_engine_voice_hints(settings: Settings):
    print("\n=== Voice Selection Hint ===")
    if settings.engine == "Fish-Speech":
        print("Fish Speech は fishaudio の高品質 TTS です（80言語以上対応）。")
        print(f"モデル: {settings.fish_speech_model}")
        print("voice パラメータは現在 'default'（ランダム音声）のみ対応です。")
        print("日本語は Tier 1 サポート（最高品質）。")
        print("注意: A100/L4 GPU 推奨（VRAM 24GB以上必要）。ライセンス: Apache-2.0")
    elif settings.engine == "F5-TTS":
        print("F5-TTS はゼロショット音声クローニング TTS です（英語・中国語）。")
        print(f"モデル: {settings.f5tts_model}")
        print("デフォルトの参照音声（英語女性）を使用します。")
        print("日本語モデルを使う場合は --f5tts-ckpt-file / --f5tts-vocab-file を指定してください。")
        print("注意: GPU 推奨（VRAM ~2-4GB）。ライセンス: CC-BY-NC（モデル）")
    elif settings.engine == "Kokoro":
        print("Kokoro はフォームで音声を選択できます。")
        print("候補:", ", ".join(KOKORO_VOICE_PRESETS))
    elif settings.engine == "Kokoro-ONNX":
        print("Kokoro-ONNX は NVIDIA が最適化した Kokoro-82M の ONNX 版です（onnxruntime で実行、GPU/CPU 両対応）。")
        print(f"モデル: {settings.kokoro_onnx_hf_model}")
        print(f"provider: {settings.kokoro_onnx_provider}（auto/cuda は GPU 優先・CPU フォールバック、cpu は CPU 強制）")
        print(f"デフォルト voice: {settings.kokoro_onnx_default_voice}")
        print("候補(代表例):", ", ".join(KOKORO_ONNX_VOICE_PRESETS))
        print("全 53 voice は起動後の /v1/voices を参照してください。")
        print("言語は voice 名の接頭辞から自動判定します:")
        print("  a/b=英語(米/英), e=西語, f=仏語, h=ヒンディー, i=伊語, j=日本語, p=ポルトガル語(ブラジル), z=中国語")
        print("音素化は misaki（j=ja, z=zh, a/b=en+espeak fallback, e/f/h/i/p=espeak）で行います。")
        print("注意: GPU 不要でも動作（82M と軽量）。Voice cloning は未対応（preset のみ）。")
        print("ライセンス: コード / 重みとも Apache-2.0（商用 OK）。ベースは hexgrad/Kokoro-82M。")
    elif settings.engine == "MeloTTS":
        print("MeloTTS はフォームで代表的な voice を選択できます。")
        print("候補:", ", ".join(MELO_VOICE_PRESETS))
        print(f"現在の language: {settings.melo_language}")
    elif settings.engine == "Style-Bert-VITS2":
        print("Style-Bert-VITS2 は speaker_id ベースです。起動後の /v1/voices を確認して speaker_id を選んでください。")
    elif settings.engine == "Piper":
        print("Piper は voice 名がそのままモデル指定です。必要なら PIPER_VOICE を変更してください。")
    elif settings.engine == "Piper-Plus":
        print("Piper-Plus は日本語対応の軽量 TTS です（MIT ライセンス）。")
        print(f"モデル: {settings.piper_plus_model}")
        print("デフォルトは tsukuyomi（日本語女性）。GPU 不要。")
    elif settings.engine == "LongTail-TTS":
        print("LongTail-TTS by Sakana AI（日本語、24 kHz WAV、speed=1.0）")
        print("話者は ref_audio のみです。voice の省略時と default も同じ声です。音声クローンは使えません。")
        print("重み・話者データ・派生モデル・生成音声は非商用限定です。")
        print("有償・無償を問わず第三者に推論機能を提供できません。公開 URL は他人に共有しないでください。")
        print("出力を共有・公開する際は LongTail-TTS by Sakana AI と明記し、AI 合成音声であることを明示してください。")
        print("モデルの再配布や研究結果の発表にも同じクレジットが必要です。利用条件は LICENSE 第 5 条を確認してください。")
    elif settings.engine == "Qwen3-TTS":
        print("Qwen3-TTS は多言語対応の高品質 TTS です。")
        print(f"モデル: {settings.qwen3_hf_model}")
        print(f"language: {settings.qwen3_language}")
        print(f"デフォルト speaker: {settings.qwen3_default_speaker}")
        print("候補: aiden, dylan, eric, ono_anna, ryan, serena, sohee, uncle_fu, vivian")
    elif settings.engine == "Audio8-TTS":
        print("Audio8-TTS は0.6Bの多言語TTSです（44.1kHz、ゼロショットVoice cloning対応）。")
        print(f"モデル: {settings.audio8_hf_model}")
        print(f"device: {settings.audio8_device} / dtype: {settings.audio8_dtype}")
        print(f"デフォルト voice: {settings.audio8_default_voice}")
        print("voice 候補: default（参照音声なし）")
        if settings.audio8_prompt_wav and settings.audio8_prompt_text:
            print(f"             clone（参照音声: {settings.audio8_prompt_wav}）")
        else:
            print("             clone は --audio8-prompt-wav / --audio8-prompt-text を指定すると有効になります")
        print("対応言語: 広東語、中国語、オランダ語、英語、フランス語、ドイツ語、イタリア語、日本語、韓国語、ポーランド語、スペイン語")
        print("注意: GPU推奨。入力は150文字以内が上流推奨です。参照音声は本人の同意を得て使用してください。")
        print("ライセンス: コード・重みとも Apache-2.0（商用利用可、NOTICEの帰属表示を確認）。")
    elif settings.engine == "Breeze-TTS-2":
        print("Breeze-TTS-2 は英語・中国語対応の Voice Design / Voice Clone TTS です。")
        print(f"モデル: {settings.breeze_tts2_hf_model}")
        print(f"デフォルト voice: {settings.breeze_tts2_default_voice}")
        print("voice='default': instructions なし=通常TTS、あり=Voice Design")
        if settings.breeze_tts2_prompt_wav and settings.breeze_tts2_prompt_text:
            print("voice='clone': instructions なし=Voice Clone、あり=Voice Direction")
            print(f"参照音声: {settings.breeze_tts2_prompt_wav}")
        else:
            print("clone は --breeze-tts2-prompt-wav / --breeze-tts2-prompt-text で有効になります")
        print("注意: eager 推論で約7.7GB VRAM、12GB以上のNVIDIA GPUを推奨します。")
        print("ライセンス: コードはApache-2.0。重み・派生物・セルフホスト出力は研究・非商用限定です。")
    elif settings.engine == "ZeroTTS":
        print("ZeroTTS はベトナム語向けの軽量ONNX TTSです（48kHz、CPU動作、MIT）。")
        print(f"モデル: {settings.zerotts_hf_model}")
        print(f"デフォルト voice: {settings.zerotts_default_voice}")
        print("voice 候補は起動後の /v1/voices で確認できます（既定では8種類）。")
        print("公開パッケージは既存voice packの読込のみ対応し、参照音声から新しいvoiceを作成できません。")
        print("対応言語: ベトナム語。文中の英単語には対応しますが、英語TTSとしては未評価です。")
        print("注意: 約900MBのFP32重みを取得します。長文は短い発話へ分割してください。")
        print("ライセンス: コード・重みともMIT。音声コーデックdecoderはApache-2.0。")
        print("乱用防止: なりすましや欺瞞目的に使用せず、必要な場面では合成音声と明示してください。")
    elif settings.engine == "VoXtream3":
        print("VoXtream3 の重みは CC-BY-NC-4.0、非商用限定です。コードは MIT。")
        print(f"言語: {settings.voxtream3_language} / 既定の声: {settings.voxtream3_default_voice}")
        print("ja-female / ja-male は herimor/voxtream3-prompts の FLEURS-R 音声（CC BY 4.0）です。")
        print("clone は使用許可のある WAV を VOXTREAM3_PROMPT_WAV に指定してください。書き起こし不要。")
        print("GPU 版。上流の目安は VRAM 3 GB。初回はモデル取得と CUDA グラフの準備に時間がかかります。")
        print("発音処理に eSpeak NG（GPL-3.0-or-later）を導入します。")
    elif settings.engine == "VoxCPM2":
        print("VoxCPM2 は OpenBMB の高品質 TTS です（30言語対応、言語自動検出）。")
        print(f"モデル: {settings.voxcpm_hf_model}")
        print("voice パラメータは現在 'default' のみ対応です。")
        print("注意: GPU 推奨（VRAM ~8GB）。ライセンス: Apache-2.0")
    elif settings.engine == "Voxtral-TTS":
        print("Voxtral-TTS は Mistral AI の高品質 TTS です（vLLM バックエンド）。")
        print(f"モデル: {settings.voxtral_hf_model}")
        print(f"デフォルト voice: {settings.voxtral_default_voice}")
        print("候補: ar_male, casual_female, casual_male, cheerful_female, de_female, de_male,")
        print("      es_female, es_male, fr_female, fr_male, hi_female, hi_male, it_female,")
        print("      it_male, neutral_female, neutral_male, nl_female, nl_male, pt_female, pt_male")
        print("対応言語: en, fr, es, pt, it, nl, de, ar, hi")
        print("注意: A100 GPU 推奨（T4 では VRAM 不足の可能性あり）。ライセンス: CC BY-NC 4.0")
    elif settings.engine == "NeuTTS-Mini-1":
        print("NeuTTS-Mini-1 は CPU で動作します。9言語・22話者、日本語は haruka / kenji。")
        print(f"言語: {settings.neutts_mini_language} / voice: {settings.neutts_mini_default_voice}")
        print("clone は使用許可のある WAV と書き起こしを起動時に指定してください。Perth 透かし付き。")
        print("NeuTTS Open License 1.1 は生成音声の商用利用にも適用。年商100万米ドル以上は要確認。")
    elif settings.engine == "NeuTTS":
        print("NeuTTS は Neuphonic のオンデバイス TTS です（インスタント voice cloning、CPU 動作可）。")
        print(f"backbone: {settings.neutts_backbone_repo}")
        print(f"codec   : {settings.neutts_codec_repo}")
        print(f"デフォルト voice: {settings.neutts_default_voice}")
        print("候補:", ", ".join(NEUTTS_VOICE_PRESETS), "(dave/jo=英語, mateo=西語, greta=独語, juliette=仏語)")
        print("対応言語: 英語 / 西語 / 独語 / 仏語（日本語非対応）。")
        print("注意: 非英語の voice を使う場合は、対応言語の Nano backbone を指定してください。")
        print("ライセンス: neutts-air=Apache-2.0 / neutts-nano=NeuTTS Open License 1.0")
    elif settings.engine == "Sarashina-TTS":
        print("Sarashina-TTS は SB Intuitions の日本語中心 TTS です（日本語＋英語、ゼロショット音声クローン対応）。")
        print(f"モデル: {settings.sarashina_hf_model}")
        print(f"vLLM backend: {'有効' if settings.sarashina_use_vllm else '無効（HuggingFace transformers）'}")
        print(f"デフォルト voice: {settings.sarashina_default_voice}")
        print("voice 候補: default（プロンプトなしの plain TTS）")
        if settings.sarashina_prompt_wav and settings.sarashina_prompt_text:
            print(f"             clone（参照音声: {settings.sarashina_prompt_wav}）")
        else:
            print("             clone は --sarashina-prompt-wav / --sarashina-prompt-text を指定すると有効になります")
        print("注意: GPU 推奨（VRAM ~6GB / vLLM はさらに必要）。日本語は MOS が高い tier 1 サポート。")
        print("ライセンス: Sarashina Model NonCommercial License Agreement（商用利用不可）")
        print("生成音声には SilentCipher による不可聴ウォーターマークが埋め込まれます（モデル規約により除去禁止）。")
    elif settings.engine == "MOSS-TTS-Nano":
        print("MOSS-TTS-Nano は OpenMOSS の軽量 TTS です（100M パラメータ、20言語対応、CPU 動作）。")
        print(f"モデル: {settings.moss_tts_nano_hf_model}")
        print(f"mode: {settings.moss_tts_nano_mode}")
        print("voice パラメータは現在 'default'（プロンプトなしの plain TTS）のみ対応です。")
        print("注意: GPU 不要。ライセンス: Apache-2.0")
    elif settings.engine == "MOSS-TTS-v1.5":
        print("MOSS-TTS-v1.5 は OpenMOSS の 8B 多言語 TTS です（31言語、ゼロショット voice cloning、Apache-2.0）。")
        print(f"モデル: {settings.moss_tts_v1_5_hf_model}")
        print(f"language: {settings.moss_tts_v1_5_language}")
        print(f"attn_impl: {settings.moss_tts_v1_5_attn_impl} / max_new_tokens: {settings.moss_tts_v1_5_max_new_tokens}")
        print(f"デフォルト voice: {settings.moss_tts_v1_5_default_voice}")
        print("voice 候補: default（参照音声なし、language タグのみ）")
        if settings.moss_tts_v1_5_prompt_wav:
            print(f"             clone（参照音声: {settings.moss_tts_v1_5_prompt_wav}）")
        else:
            print("             clone は --moss-tts-v1-5-prompt-wav を指定すると有効になります")
        print("対応言語: Chinese / Cantonese / English / Arabic / Czech / Danish / Dutch / Finnish / French /")
        print("           German / Greek / Hebrew / Hindi / Hungarian / Italian / Japanese / Korean / Macedonian /")
        print("           Malay / Persian / Polish / Portuguese / Romanian / Russian / Spanish / Swahili /")
        print("           Swedish / Tagalog / Thai / Turkish / Vietnamese（計 31 言語）")
        print("注意: A100 必須（VRAM ~22GB resident + audio tokenizer。L4 22GB は不足し OOM 確認済み）。")
        print("      Python 3.12 venv で torch 2.9.1+cu128 / transformers 5.0.0 / accelerate を導入します。")
        print("ライセンス: コード / 重みとも Apache 2.0（商用 OK）。")
    elif settings.engine == "MOSS-TTS-Local-v1.5":
        print("MOSS-TTS-Local-v1.5 は OpenMOSS の MossTTSLocal 系 多言語 TTS です（~4B、31言語、ゼロショット voice cloning、Apache-2.0）。")
        print(f"モデル: {settings.moss_local_v1_5_hf_model}")
        print(f"language: {settings.moss_local_v1_5_language}")
        print(f"attn_impl: {settings.moss_local_v1_5_attn_impl} / max_new_tokens: {settings.moss_local_v1_5_max_new_tokens}")
        print(f"デフォルト voice: {settings.moss_local_v1_5_default_voice}")
        print("voice 候補: default（参照音声なし、language タグのみ）")
        if settings.moss_local_v1_5_prompt_wav:
            print(f"             clone（参照音声: {settings.moss_local_v1_5_prompt_wav}）")
        else:
            print("             clone は --moss-local-v1-5-prompt-wav を指定すると有効になります")
        print("対応言語: Chinese / Cantonese / English / Arabic / Czech / Danish / Dutch / Finnish / French /")
        print("           German / Greek / Hebrew / Hindi / Hungarian / Italian / Japanese / Korean / Macedonian /")
        print("           Malay / Persian / Polish / Portuguese / Romanian / Russian / Spanish / Swahili /")
        print("           Swedish / Tagalog / Thai / Turkish / Vietnamese（計 31 言語）")
        print("特徴: MOSS-Audio-Tokenizer-v2 による 48kHz ステレオ出力。8B の MOSS-TTS-v1.5 より軽量で L4 でも動作。")
        print("      Python 3.12 venv で torch 2.9.1+cu128 / transformers 5.0.0 / accelerate を導入します。")
        print("ライセンス: コード / 重みとも Apache 2.0（商用 OK）。")
    elif settings.engine == "awa-tts":
        print(f"awa-tts（CPU、日本語）: 音声 {settings.awa_tts_voice_model} / G2P {settings.awa_tts_g2p_model}")
        print("voice は default のみ。クローン非対応、speed 1.0 固定、24 kHz モノラル WAV。")
        print("入力は500文字以内、連続する英字は127文字以内。間を入れるには句読点を使ってください。")
        print("コードと同梱モデルは Apache-2.0。学習に使った音声は上流 README に記載がありません。")
    elif settings.engine == "chibi-tts":
        print(f"chibi-tts（CPU、日本語、24 kHz WAV）: {settings.chibi_tts_model}")
        print(f"既定の voice 設定: {settings.chibi_tts_default_voice}")
        print("本体は yamato（初期値）/ mio、shitora 版は shitora（初期値）/ yamato / mio を使えます。")
        print("torano 版は torano、ailog 版は あいろぐ のみです。")
    elif settings.engine == "tsubu-tts":
        print(f"tsubu-tts（CPU、日本語、ささやき声）: 高さ {settings.tsubu_tts_pitch} 半音")
        print("voice は default のみ。クローン非対応、speed 0.6〜1.6、24 kHz モノラル WAV。")
        print("入力は500文字以内。長い文は句点か改行で分け、誤読する漢字はひらがなで入力してください。")
        print("プログラムは Apache-2.0。声のデータ単独のライセンス表記はありません。再配布時は NOTICE.txt を保持してください。")
    elif settings.engine == "kome-tts":
        print("kome-tts 辞書内蔵版（試作版、CPU、日本語、24 kHz WAV）")
        print(f"既定の voice: {settings.kome_tts_default_voice}")
        print("話者は mio です。音響モデルのサイズを mio / mio-30k / mio-min から選べます。")
    elif settings.engine == "mame-tts":
        print("mame-tts（CPU、日本語・英語、24 kHz WAV）")
        print(f"内蔵話者: yamato / mio / heart / michael（既定: {settings.mame_tts_default_voice}）")
        print("英語だけの文は英語で、日本語の文に含まれる英単語はカタカナで読みます。")
    elif settings.engine == "tiny-voca":
        print("tiny-voca は CPU で動く 4.5M パラメータの英語 TTS です。")
        print(f"内蔵話者: F2 / M2（既定: {settings.tiny_voca_default_voice}）")
        print("動作確認には英語の TEST_TEXT を指定してください。")
    elif settings.engine == "TinyTTS":
        print("TinyTTS は超軽量（~3.4MB）の英語専用 TTS です（CPU 動作、GPU 不要）。")
        print("voice パラメータは現在 'default' のみ対応です。")
        print("注意: 英語のみ対応。日本語テキストは正しく発音されません。ライセンス: Apache-2.0")
    elif settings.engine == "KittenTTS":
        print("KittenTTS v0.8 は軽量な英語専用 TTS です（15M〜80M params、CPU ONNX）。")
        print(f"モデル: {settings.kitten_tts_hf_model}")
        print(f"デフォルト voice: {settings.kitten_tts_default_voice}")
        print("voice 候補: Bella, Jasper, Luna, Bruno, Rosie, Hugo, Kiki, Leo")
        print("出力: 24kHz WAV。GPU は使用しません。速度は OpenAI 互換 speed で調整できます。")
        print("注意: 英語のみ対応。Developer preview のため API は将来変更される可能性があります。")
        print("ライセンス: コード・公式 v0.8 重みとも Apache-2.0（商用 OK）。")
    elif settings.engine == "KittenTTS-2-Mini":
        print(f"KittenTTS-2-Mini は CPU 版 ONNX（{settings.kitten_tts2_mini_weights}）を使います。")
        print(f"既定の話者: {settings.kitten_tts2_mini_default_voice} / 日本語: Yuki, Sakura, Haruka, Aoi, Haruto")
        print("16言語の内蔵話者のみ。クローン非対応。WAV 24 kHz、speed 0.5〜2.0。")
        print("コード・重み・話者・同梱 G2P は Apache-2.0 です。")
    elif settings.engine == "KittenTTS-2":
        print("KittenTTS 2 は 1.7B の音声言語モデルです（16言語、組み込み voice 115種、ボイスクローン対応）。")
        print(f"モデル: {settings.kitten_tts2_hf_model}（weights={settings.kitten_tts2_weights}, decoder={settings.kitten_tts2_decoder}）")
        print(f"デフォルト voice: {settings.kitten_tts2_default_voice}")
        print("日本語 voice: JapaneseAnimeHeroine, JapaneseGrandma, JapaneseSalarymanApology, JapaneseTrainConductor")
        print("全 voice は /v1/voices で確認できます。preset は stable / expressive（リクエストの preset で上書き可）")
        if settings.kitten_tts2_prompt_wav:
            print(f"clone 有効: 参照音声 {settings.kitten_tts2_prompt_wav}")
            if not settings.kitten_tts2_prompt_text:
                print("  参照テキスト未指定のため、初回 clone 時に Whisper large-v3 で書き起こします（追加ダウンロードあり）")
        else:
            print("clone は --kitten-tts2-prompt-wav（推奨: --kitten-tts2-prompt-text も）で有効になります")
        print("出力: 24kHz WAV。speed は 1.0 のみ対応。")
        print("ライセンス: コード Apache-2.0、重み Stellon Labs Community License（商用は登録が必要、年商または累計調達 100万ドル超で失効。\"Powered by KittenML\" の表示が必要）")
    elif settings.engine == "Chatterbox":
        print("Chatterbox Multilingual V3 は Resemble AI の 0.5B 多言語 TTS です（23言語、voice cloning）。")
        print(f"T3 model: {settings.chatterbox_t3_model}")
        print(f"language: {settings.chatterbox_language}")
        print(f"デフォルト voice: {settings.chatterbox_default_voice}")
        print("voice 候補: default（プロンプトなしの plain TTS）")
        if settings.chatterbox_prompt_wav:
            print(f"             clone（参照音声: {settings.chatterbox_prompt_wav}）")
        else:
            print("             clone は --chatterbox-prompt-wav を指定すると有効になります")
        print("対応言語: ar, da, de, el, en, es, fi, fr, he, hi, it, ja, ko, ms, nl, no, pl, pt, ru, sv, sw, tr, zh")
        print("特徴: V2 より話者類似度・自然さ・安定性が向上し、hallucination を低減。")
        print("生成音声には Resemble Perth の不可聴ウォーターマークが適用されます。")
        print("注意: GPU 推奨（VRAM ~2-4GB）。ライセンス: MIT（コードと V3 重み）")
    elif settings.engine == "Zonos":
        print("Zonos は Zyphra の多言語 TTS です（5言語対応・日本語含む、ゼロショット voice cloning 対応）。")
        print(f"モデル: {settings.zonos_hf_model}")
        print(f"language: {settings.zonos_language}")
        print(f"デフォルト voice: {settings.zonos_default_voice}")
        print("voice 候補: default（同梱の参照音声 assets/exampleaudio.mp3 を使用）")
        if settings.zonos_prompt_wav:
            print(f"             clone（参照音声: {settings.zonos_prompt_wav}）")
        else:
            print("             clone は --zonos-prompt-wav を指定すると有効になります")
        print("対応言語: en, ja, zh, fr, de（espeak-ng で音素化）")
        print("注意: GPU 推奨（VRAM 6GB+）。ライセンス: Apache-2.0（コードと重み）")
    elif settings.engine == "ZONOS2":
        print("ZONOS2 は Zyphra の最新多言語 TTS です（MoE バックボーン + DAC、41言語、ゼロショット voice cloning）。")
        print(f"モデル: {settings.zonos2_hf_model}")
        print(f"language: {settings.zonos2_language}（tier-1: en_us/en_gb, cmn, ja）")
        print(f"デフォルト voice: {settings.zonos2_default_voice} / 参照音声: {settings.zonos2_default_ref}")
        print(f"accurate_mode: {settings.zonos2_accurate_mode}（True=声質再現重視 / False=表現力重視）")
        print(f"seed: {'random' if settings.zonos2_seed < 0 else settings.zonos2_seed}")
        print("voice 候補: default（同梱の default_voices/<ZONOS2_DEFAULT_REF> を参照音声として使用）")
        if settings.zonos2_prompt_wav:
            print(f"             clone（参照音声: {settings.zonos2_prompt_wav}）")
        else:
            print("             clone は --zonos2-prompt-wav を指定すると有効になります")
        print("対応言語コード: en_us, en_gb, fr_fr, de, es, it, pt_br, ja, cmn, ko（tier 1-3 で計41言語）")
        print("構成: 同梱の Mini-SGLang サーバ（uv run python -m zonos2）をバックエンドに起動し、")
        print("      その /tts/generate（44.1kHz float32 PCM）を OpenAI 互換にプロキシします。")
        print("注意: GPU は sm_80+ 必須（L4 / A100。flashinfer / sgl_kernel / cutlass カーネルのため T4 不可）。")
        print("      初回は `uv sync`（GPU カーネルの取得）と重みダウンロードで起動に時間がかかります。")
        print("ライセンス: コードは MIT（pyproject）、重みは Apache-2.0（HF モデルカード）。いずれも商用 OK。")
    elif settings.engine == "ZONOS3-Mini":
        print("ZONOS3-Mini は日本語を含む43言語に対応する TTS です。Colab では L4 を選択してください。")
        print(f"language: {settings.zonos3_mini_language} / デフォルト voice: {settings.zonos3_mini_default_voice}")
        print("voice 候補: default（同梱の Savannah）、clone（--zonos3-mini-prompt-wav が必要）")
        print(f"発話速度: {settings.zonos3_mini_speaking_rate} bytes/s（0 は指定なし）")
        print(f"話者 CFG: {settings.zonos3_mini_speaker_cfg_scale}（1 は追加の推論なし）")
    elif settings.engine == "MioTTS":
        print("MioTTS は Aratako の LLM ベース TTS です（Qwen3-1.7B-Base で MioCodec トークン[25Hz]を生成 → 44.1kHz）。")
        print(f"GGUF: {settings.miotts_gguf_repo} / {settings.miotts_gguf_file}")
        print(f"codec: {settings.miotts_codec_model}")
        print(f"デフォルト voice: {settings.miotts_default_voice} / デフォルト preset: {settings.miotts_default_preset}")
        print("voice 候補: default（MIOTTS_DEFAULT_PRESET の同梱プリセットを使用）")
        print("             jp_female / jp_male / en_female / en_male（プリセット名を直接指定可）")
        if settings.miotts_prompt_wav:
            print(f"             clone（参照音声: {settings.miotts_prompt_wav}）")
        else:
            print("             clone は --miotts-prompt-wav を指定すると有効になります")
        print("対応言語: 日本語・英語")
        print("構成: llama-cpp-python の OpenAI 互換サーバ（CUDA wheel, GGUF を host）+ run_server.py を")
        print("      バックエンドに起動し、その /v1/tts を OpenAI 互換 /v1/audio/speech にプロキシします。")
        print("注意: GPU 推奨（VRAM 約4〜6GB。T4 でも可）。初回は重み/codec ダウンロードで時間がかかります。")
        print("ライセンス: コードは MIT、MioTTS-1.7B 重みは Apache-2.0、MioCodec は Apache-2.0。")
        print("      ただし同梱デフォルトプリセットは T5Gemma-TTS / Gemini 2.5 Pro TTS 由来のため商用利用不可。")
        print("      商用利用時は自分の音声で clone してください。")
    elif settings.engine == "OuteTTS":
        print("OuteTTS は OuteAI の軽量多言語 TTS です（日本語含む多言語対応、voice cloning 対応）。")
        print(f"モデルサイズ: {settings.outetts_model_size} / backend: {settings.outetts_backend}")
        print(f"デフォルト speaker: {settings.outetts_default_speaker}")
        print(f"デフォルト voice: {settings.outetts_default_voice}")
        print("voice 候補: default（OUTETTS_DEFAULT_SPEAKER に該当する内蔵プロファイルを使用）")
        if settings.outetts_prompt_wav:
            print(f"             clone（参照音声: {settings.outetts_prompt_wav}）")
        else:
            print("             clone は --outetts-prompt-wav を指定すると有効になります（必要なら --outetts-prompt-text も併用）")
        print("注意: 日本語を話させる場合は日本語話者プロファイルの作成（clone）を推奨します。CPU/GPU 両対応。")
        if settings.outetts_model_size.upper() == "1B":
            print("ライセンス警告: 1B (Llama-OuteTTS-1.0-1B) の重みは CC-BY-NC-SA-4.0 + Llama 3.2 Community License で、商用利用は不可です。")
            print("                商用利用したい場合は 0.6B (OuteTTS-1.0-0.6B, Apache-2.0) を選択してください。")
        else:
            print("ライセンス: 0.6B はコード / 重みとも Apache-2.0（商用 OK）。1B に切り替えると重みは CC-BY-NC-SA-4.0 で非商用となります。")
    elif settings.engine == "Dia":
        print("Dia は Nari Labs の対話 TTS です（[S1]/[S2] 話者タグでマルチスピーカー一括生成、英語のみ）。")
        print(f"モデル: {settings.dia_hf_model}")
        print(f"compute_dtype: {settings.dia_compute_dtype}")
        print(f"デフォルト voice: {settings.dia_default_voice}")
        print("voice 候補: default（プロンプトなし。入力に [S1]/[S2] タグが無い場合は先頭に [S1] を自動挿入）")
        if settings.dia_prompt_wav and settings.dia_prompt_text:
            print(f"             clone（参照音声: {settings.dia_prompt_wav}, 書き起こし: {settings.dia_prompt_text}）")
        else:
            print("             clone は --dia-prompt-wav と --dia-prompt-text の両方を指定すると有効になります")
        print("対応言語: 英語のみ。日本語テキストは正しく発音されません。")
        print("注意: GPU 推奨（bf16/float16 で VRAM ~4.4GB / float32 で ~7.9GB）。ライセンス: Apache 2.0（コードと重み）")
    elif settings.engine == "OpenVoice-V2":
        print("OpenVoice V2 は MyShell の voice cloning TTS です（MeloTTS をベースに ToneColorConverter で声色変換）。")
        print(f"language: {settings.openvoice_language}")
        print(f"デフォルト voice: {settings.openvoice_default_voice}")
        print("voice 候補: default（OpenVoice 同梱の resources/example_reference.mp3 を参照音声として使用）")
        if settings.openvoice_prompt_wav:
            print(f"             clone（参照音声: {settings.openvoice_prompt_wav}）")
        else:
            print("             clone は --openvoice-prompt-wav を指定すると有効になります")
        print("対応言語: EN / ES / FR / ZH / JP / KR")
        print("注意: ベース TTS は MeloTTS のため、本リポの MeloTTS 単体エンジンと同じ依存解決問題（tokenizers Rust ビルド失敗）に当たる可能性があります。")
        print("ライセンス: コードと重みとも MIT（2024-04 以降、商用 OK）")
    elif settings.engine == "Kyutai-TTS":
        print("Kyutai TTS は Kyutai の英語 / フランス語 TTS です（DSM ベース、ストリーミング対応）。")
        print(f"モデル: {settings.kyutai_hf_repo}")
        print(f"voice repo: {settings.kyutai_voice_repo}")
        print(f"デフォルト voice path: {settings.kyutai_voice}")
        print(f"デフォルト voice: {settings.kyutai_default_voice}")
        print("voice 候補: default（KYUTAI_VOICE で指定した voice repo 内のパスを使用）")
        if settings.kyutai_prompt_wav:
            print(f"             clone（参照: {settings.kyutai_prompt_wav}）")
        else:
            print("             clone は --kyutai-prompt-wav を指定すると有効になります（.wav または .safetensors）")
        print("             任意の voice repo 内パス（例: 'expresso/ex03-...wav'）を voice に直接指定することも可能です。")
        print("対応言語: 英語 / フランス語のみ（日本語非対応）。")
        print("注意: GPU 推奨（VRAM ~6GB）。Python 3.10+。")
        print("ライセンス: コードは MIT (Python) / Apache 2.0 (Rust)、重みは CC-BY-4.0。")
    elif settings.engine == "Pokka":
        print(f"Pokka ({settings.pokka_variant}) CPU / 言語: {settings.pokka_language} / voice: {settings.pokka_default_voice}")
        print("Pokka は25言語・40話者、Mini は15言語・30話者。日本語は ja / ja-f。")
        print("clone は使用許可のある WAV を POKKA_PROMPT_WAV に指定してください。")
        print("本体は Apache-2.0、Mimi は CC-BY-4.0。各話者の条件は docs/voice-attribution.md を確認してください。")
    elif settings.engine == "Pocket-TTS":
        print("Pocket TTS は Kyutai の超軽量 CPU TTS です（100M パラメータ、~6x realtime on M4）。")
        print(f"language: {settings.pocket_language}")
        print(f"デフォルト speaker: {settings.pocket_default_speaker}")
        print(f"デフォルト voice: {settings.pocket_default_voice}")
        print("voice 候補: default（POCKET_DEFAULT_SPEAKER に指定した内蔵プリセットを使用）")
        if settings.pocket_prompt_wav:
            print(f"             clone（参照音声: {settings.pocket_prompt_wav}）")
        else:
            print("             clone は --pocket-prompt-wav を指定すると有効になります（.wav または .safetensors）")
        print("             内蔵プリセット名（alba, anna, charles, ...）を voice に直接渡すことも可能です。")
        print("対応言語: english / french_24l / german_24l / italian / portuguese / spanish_24l")
        print("注意: GPU 不要（CPU で十分高速）。Python 3.10+。")
        print("ライセンス: コードは MIT、重みは CC-BY-4.0。voice ごとに個別ライセンス（kyutai/tts-voices を参照）。")
        print("Prohibited use: 合意のない voice impersonation や偽情報の生成は禁止です。")
    elif settings.engine == "Spark-TTS":
        print("Spark-TTS は SparkAudio の Qwen2.5 ベース LLM-TTS です（中国語 / 英語、ゼロショット voice cloning）。")
        print(f"モデル: {settings.spark_hf_model}")
        print(f"デフォルト voice: {settings.spark_default_voice}")
        print(f"デフォルト gender / pitch / speed: {settings.spark_default_gender} / {settings.spark_default_pitch} / {settings.spark_default_speed}")
        print("voice 候補: default（プロンプト無し、gender/pitch/speed 制御モード）")
        if settings.spark_prompt_wav:
            print(f"             clone（参照音声: {settings.spark_prompt_wav}）")
            if settings.spark_prompt_text:
                print(f"             prompt_text: {settings.spark_prompt_text}")
        else:
            print("             clone は --spark-prompt-wav を指定すると有効になります（任意で --spark-prompt-text）")
        print("対応言語: 中国語 / 英語のみ（日本語非対応）。")
        print("注意: GPU 推奨（VRAM ~4GB）。出力は 16 kHz mono。")
        print("ライセンス警告: コードは Apache 2.0 ですが、重み（Spark-TTS-0.5B）は **CC BY-NC-SA 4.0** で")
        print("                 学習データのライセンス制約のため非商用のみです。商用利用は不可。")
    elif settings.engine == "CosyVoice2":
        print("CosyVoice2 は Alibaba FunAudioLLM のゼロショット voice cloning TTS です（多言語、日本語対応）。")
        print(f"モデル: {settings.cosyvoice_hf_model}")
        print(f"デフォルト voice: {settings.cosyvoice_default_voice}")
        print("voice 候補: default（同梱の asset/zero_shot_prompt.wav を参照音声として cross_lingual 推論）")
        if settings.cosyvoice_prompt_wav:
            print(f"             clone（参照音声: {settings.cosyvoice_prompt_wav}）")
            if settings.cosyvoice_prompt_text:
                print(f"             prompt_text: {settings.cosyvoice_prompt_text}（zero_shot 推論）")
            else:
                print("             prompt_text 未指定: cross_lingual 推論（参照と入力の言語が違っても OK）")
        else:
            print("             clone は --cosyvoice-prompt-wav を指定すると有効になります")
        print("対応言語: 中国語 / 英語 / 日本語 / 韓国語 / 独語 / 西語 / 仏語 / 伊語 / 露語 + 中国方言 18種類")
        print("注意: 上流要件により Python 3.10 専用 venv を作成します（uv venv --python 3.10）。")
        print("      GPU 推奨（VRAM ~4GB）。")
        print("ライセンス: コードは Apache 2.0、重み（CosyVoice2-0.5B）も Apache 2.0（HF モデルカード）。")
    elif settings.engine == "CosyVoice3":
        print("CosyVoice3 は FunAudioLLM の0.5B多言語ゼロショット voice cloning TTS です。")
        print(f"モデル: {settings.cosyvoice3_hf_model}")
        print(f"デフォルト voice: {settings.cosyvoice3_default_voice}")
        print("voice 候補: default（同梱参照音声を使った cross_lingual 推論）")
        if settings.cosyvoice3_prompt_wav:
            print(f"             clone（参照音声: {settings.cosyvoice3_prompt_wav}）")
            if settings.cosyvoice3_prompt_text:
                print(f"             prompt_text: {settings.cosyvoice3_prompt_text}（zero_shot 推論）")
        else:
            print("             clone は --cosyvoice3-prompt-wav を指定すると有効になります")
        if settings.cosyvoice3_instruct:
            print(f"instruction: {settings.cosyvoice3_instruct}")
        print("対応言語: 中国語 / 英語 / 日本語 / 韓国語 / 独語 / 西語 / 仏語 / 伊語 / 露語 + 中国方言")
        print("日本語入力: 上流仕様では漢字・ひらがなをカタカナへ変換して入力する必要があります。")
        print("注意: Python 3.10 venv、GPU推奨。コードと重みはApache 2.0です。")
    elif settings.engine == "Phonon":
        print("Phonon は Gradium の 31M 英語 TTS です。CPU で実行し、同梱の default 話者を使います。")
        print(f"temperature: {settings.phonon_temperature} / 動作確認には英語の TEST_TEXT を指定してください。")
    elif settings.engine == "Orpheus-TTS":
        print("Orpheus-TTS は Canopy Labs の英語 LLM-TTS です（Llama-3.2-3B ベース、vLLM バックエンド）。")
        print(f"モデル: {settings.orpheus_hf_model}")
        print(f"デフォルト voice: {settings.orpheus_default_voice}")
        print(f"max_model_len: {settings.orpheus_max_model_len}")
        print("voice 候補:", ", ".join(["tara", "leah", "jess", "leo", "dan", "mia", "zac", "zoe"]))
        print("対応言語: 英語のみ（日本語非対応）。")
        print("注意: GPU 必須（VRAM ~10-12GB、L4/A100 推奨）。Python 3.10+。")
        print("ライセンス: コードは Apache 2.0、重みは Apache 2.0 表記だがベースは Llama-3.2-3B-Instruct のため")
        print("           実質的に Llama 3.2 Community License も適用されます。")
    elif settings.engine == "Higgs-Audio-v2":
        print("Higgs Audio v2 は Boson AI の LLM ベース音声基盤モデルです（3B-base、表現力高、voice cloning）。")
        print(f"モデル: {settings.higgs_hf_model}")
        print(f"audio tokenizer: {settings.higgs_hf_tokenizer}")
        print(f"デフォルト voice: {settings.higgs_default_voice} / 参照プリセット: {settings.higgs_default_ref_voice}")
        print(f"max_new_tokens: {settings.higgs_max_new_tokens} / temperature: {settings.higgs_temperature}")
        print("voice 候補: default（examples/voice_prompts 内のプリセット名 = HIGGS_DEFAULT_REF_VOICE）")
        print("             プリセット名（belinda, broom_salesman 等）を voice に直接指定することも可能です。")
        if settings.higgs_prompt_wav and settings.higgs_prompt_text:
            print(f"             clone（参照音声: {settings.higgs_prompt_wav}）")
        else:
            print("             clone は --higgs-prompt-wav と --higgs-prompt-text を指定すると有効になります")
        print("対応言語: 英語中心（多言語対応の表記もあり）。")
        print("注意: A100 / L4 など 24GB+ VRAM 必須（T4 では起動不可）。Python 3.10 venv。")
        print("ライセンス警告: コードは Apache-2.0 ですが、重み（bosonai/higgs-audio-v2-generation-3B-base）は")
        print("                 **Boson Higgs Audio 2 Community License**（Llama 系派生）で、")
        print("                 商用利用には MAU 10万人以下の制限と、出力で他 LLM を学習させる用途の禁止があります。")
    elif settings.engine == "Higgs-Audio-v3":
        print("Higgs Audio v3 は Boson AI の chat-native TTS です（4B、Qwen3-4B backbone、100+言語、SGLang-Omni バックエンド）。")
        print(f"モデル: {settings.higgs_v3_hf_model}")
        print(f"デフォルト voice: {settings.higgs_v3_default_voice}")
        print(f"temperature: {settings.higgs_v3_temperature} / top_k: {settings.higgs_v3_top_k} / max_new_tokens: {settings.higgs_v3_max_new_tokens}")
        print("voice 候補: default（参照なしの内蔵スピーカー）")
        if settings.higgs_v3_prompt_wav:
            print(f"             clone（参照音声: {settings.higgs_v3_prompt_wav}）")
        else:
            print("             clone は --higgs-v3-prompt-wav を指定すると有効になります（任意で --higgs-v3-prompt-text も併用）")
        print("対応言語: 100+ 言語（日本語含む、英語・日本語とも Colab で生成を確認）。出力は 24kHz。")
        print("**HF gated ではありません**: 重みはトークン / ログインなしでダウンロードできます。")
        print("注意: L4（24GB）で動作確認（ロード時 ~19.9GB、ほぼ上限）。T4 では sgl-kernel / flash-attn の世代要件（sm_80+）で起動不可の想定。A100 推奨。")
        print("      初回起動が遅い（~10-12 分）: モデル DL に加え torch.compile / CUDA グラフキャプチャに時間がかかります。Python 3.12 venv で sglang-omni をソースから導入します。")
        print("ライセンス警告: GitHub コードは Apache-2.0 ですが、重み（bosonai/higgs-audio-v3-tts-4b）は")
        print("                 **Boson Higgs Audio v3 Research and Non-Commercial License** です。")
        print("                 個人利用 / 短期評価・テストは許可されますが、hosted API・production・収益化は別途商用ライセンスが必要です。")
    elif settings.engine == "dots.tts":
        print("dots.tts は rednote-hilab の 2B 完全連続 AR TTS です（24言語・日本語対応、ゼロショット voice cloning、Apache-2.0）。")
        print(f"モデル: {settings.dots_tts_hf_model}")
        print(f"language: {settings.dots_tts_language}（none / auto_detect / EN・JA 等のコード）")
        print(f"num_steps: {settings.dots_tts_num_steps} / guidance_scale: {settings.dots_tts_guidance_scale} / speaker_scale: {settings.dots_tts_speaker_scale}")
        print(f"デフォルト voice: {settings.dots_tts_default_voice}")
        print("voice 候補: default（参照なし＝ランダム話者サンプリング）")
        if settings.dots_tts_prompt_wav:
            print(f"             clone（参照音声: {settings.dots_tts_prompt_wav}）")
            if settings.dots_tts_prompt_text:
                print(f"             prompt_text: {settings.dots_tts_prompt_text}（continuation cloning）")
            else:
                print("             prompt_text 未指定: x-vector のみのクローン（音声の音色から話者を推定）")
        else:
            print("             clone は --dots-tts-prompt-wav を指定すると有効になります（任意で --dots-tts-prompt-text も併用）")
        print("注意: base は本質的にゼロショット cloning モデルです。参照なしの default は話者が毎回ランダムで、")
        print("      安定した単一話者は fine-tune 済みチェックポイントでのみ意味を持ちます。安定した声色には clone を使ってください。")
        print("チェックポイント: base（Pretrain）/ dots.tts-soar（Self-Corrective Alignment, 高 SIM）/ dots.tts-mf（MeanFlow 蒸留, NFE=4 高速）。")
        print("      --dots-tts-hf-model で切り替え可能（いずれも 2B / Apache-2.0）。")
        print("対応言語: en, zh, yue, es, fr, de, nl, pt, it, pl, cs, ro, ru, uk, el, tr, ar, hi, id, vi, th, ja, ko, fi（24言語）。")
        print("          低リソース言語（ar / hi / tr / vi）は WER が高めです。出力は 48 kHz。")
        print("注意: GPU 推奨（L4 24GB で動作想定、bf16 ロード ~5GB 程度）。Python 3.12 venv で torch==2.8.0 を導入します。")
        print("      初回起動時に ~9.5GB の重みをダウンロードします（ungated、HF_TOKEN 不要）。")
        print("ライセンス: コード / 重みとも Apache-2.0（商用 OK）。LLM backbone は Qwen2.5-1.5B-Base。")
        print("乱用防止: 高品質なゼロショット cloning が可能です。なりすまし・詐欺・偽情報への利用は禁止（上流の利用規約）。")
    elif settings.engine == "LFM2.5-Audio-JP":
        print("LFM2.5-Audio-JP は Liquid AI の end-to-end speech-text モデルです（1.5B、音声対話 / ASR / TTS、日本語特化）。")
        print(f"モデル: {settings.lfm2_audio_jp_hf_model}")
        print(f"system prompt: {settings.lfm2_audio_jp_system_prompt}")
        print(f"max_new_tokens: {settings.lfm2_audio_jp_max_new_tokens} / audio_temperature: {settings.lfm2_audio_jp_audio_temperature} / audio_top_k: {settings.lfm2_audio_jp_audio_top_k}")
        print("voice パラメータは 'default'（内蔵の日本語ボイス1種）のみ。参照音声 / voice cloning は非対応です。")
        print("対応言語: 日本語のみ（英語 base モデル LiquidAI/LFM2.5-Audio-1.5B は US/UK の male/female ボイスを持ちますが、本 JP モデルは日本語1ボイス）。出力は 24kHz。")
        print("構成: LFM2.5-1.2B backbone + FastConformer audio encoder + RQ-transformer + Mimi codec(8 codebooks)。sequential generation で TTS。")
        print("**HF gated ではありません**: 重みはトークン / ログインなしでダウンロードできます。Python 3.12 venv で liquid-audio + torch>=2.8 を導入します。")
        print("flash-attn は任意（未導入時は torch SDPA に自動フォールバック）。GPU 推奨（L4 で動作想定）。")
        print("ライセンス: コード / 重みは **LFM Open License v1.0**（年商 $10M 未満は商用 OK、超過は別途商用ライセンスが必要）。")
        print("           audio encoder は Apache-2.0（NVIDIA NeMo 由来）、audio codec(Mimi) は CC-BY-4.0（Kyutai）。")
    elif settings.engine == "Magpie-TTS":
        print("Magpie-TTS は日本語を含む12言語に対応します。Colab では L4 を選択してください。")
        print(f"language: {settings.magpie_tts_language} / デフォルト voice: {settings.magpie_tts_default_voice}")
        print("voice 候補: aria / jason / john / leo / sofia（公開チェックポイントは音声クローン非対応）")
    elif settings.engine == "Ming-3.0-TTS":
        print("Ming-3.0-TTS（0.5B、CUDA BF16、44.1 kHz WAV、speed=1.0）")
        print(f"language_id: {settings.ming3_tts_language_id}（ja / ko / de / fr / es / zh / en）")
        print(f"既定の voice: {settings.ming3_tts_default_voice}。default は参照音声を使いません。")
        if settings.ming3_tts_prompt_wav and settings.ming3_tts_prompt_text:
            print("clone は起動時の参照音声と書き起こしを使います。")
        else:
            print("clone には --ming3-tts-prompt-wav と --ming3-tts-prompt-text が必要です。")
    elif settings.engine == "Ming-omni-TTS":
        print("Ming-omni-TTS は inclusionAI の 16.8B-A3B MoE 音声 LM です（~3B active、12.5Hz 連続トークナイザ + DiT head、in-process）。")
        print(f"モデル: {settings.ming_omni_tts_hf_model}")
        print(f"max_decode_steps: {settings.ming_omni_tts_max_decode_steps} / cfg: {settings.ming_omni_tts_cfg} / sigma: {settings.ming_omni_tts_sigma} / temperature: {settings.ming_omni_tts_temperature}")
        print(f"task: {settings.ming_omni_tts_task}（speech / music / tta）")
        _instr = [v for v in [
            f"风格={settings.ming_omni_tts_style}" if settings.ming_omni_tts_style else "",
            f"情感={settings.ming_omni_tts_emotion}" if settings.ming_omni_tts_emotion else "",
            f"方言={settings.ming_omni_tts_dialect}" if settings.ming_omni_tts_dialect else "",
        ] if v]
        print("voice design (instruction):", "、".join(_instr) if _instr else "(なし)")
        print("  プロンプト制御: task=music/tta で音楽・効果音、style/emotion/dialect で声質を自然言語指定（中国語推奨）。")
        print("  これらは /v1/audio/speech のリクエスト body（task/style/emotion/dialect）でも上書き可能（未指定なら起動時の既定値）。")
        print(f"デフォルト voice: {settings.ming_omni_tts_default_voice}")
        print("voice 候補: default（内蔵ボイス: zero speaker-embedding、参照なし）")
        if settings.ming_omni_tts_prompt_wav:
            print(f"             clone（参照音声: {settings.ming_omni_tts_prompt_wav}）")
            if settings.ming_omni_tts_prompt_text:
                print(f"             prompt_text: {settings.ming_omni_tts_prompt_text}")
        else:
            print("             clone は --ming-omni-tts-prompt-wav を指定すると有効になります（任意で --ming-omni-tts-prompt-text も併用）")
        print("対応言語: 中国語 / 英語が中心（広東語などの方言制御も上流がサポート）。出力は 44.1 kHz。")
        print("注意: **A100 40GB 必須**。16.8B（bf16 ~34GB の重み）をロードするため L4 24GB では動きません。")
        print("      Python 3.10 venv で torch==2.6.0 + grouped_gemm（MoE カーネル、ソースビルド）+ FlashAttention wheel を導入します。")
        print("      初回起動時に ~34GB の重みをダウンロードします（ungated、HF_TOKEN 不要）。")
        print("ライセンス: コードは **MIT**（GitHub: inclusionAI/Ming-omni-tts）、重みは **Apache-2.0**（HF モデルカード）。いずれも商用 OK。")
        print("乱用防止: 高品質なゼロショット cloning が可能です。なりすまし・詐欺・偽情報への利用は禁止（上流の利用規約）。")
    elif settings.engine == "GPT-SoVITS":
        print("GPT-SoVITS は RVC-Boss の few-shot voice cloning TTS です（5秒の参照音声で zero-shot 推論）。")
        print(f"version: {settings.gpt_sovits_version}")
        print(f"prompt_lang: {settings.gpt_sovits_prompt_lang} / target_lang: {settings.gpt_sovits_target_lang}")
        if settings.gpt_sovits_prompt_wav and settings.gpt_sovits_prompt_text:
            print(f"参照音声: {settings.gpt_sovits_prompt_wav}")
            print(f"prompt_text: {settings.gpt_sovits_prompt_text}")
        else:
            print("参照音声未設定: --gpt-sovits-prompt-wav と --gpt-sovits-prompt-text が必須です。")
            print("(GPT-SoVITS は本質的に few-shot cloning モデルで、参照なしの推論はサポートしていません。)")
        print("対応言語: zh / en / ja / ko / yue (Cantonese)")
        print("注意: GPU 推奨（VRAM ~4-6GB）。Python 3.11 venv を作成し torch>=2.5.1 をインストールします。")
        print("      初回起動時に lj1995/GPT-SoVITS から v2 重み（~1.2GB）と BERT/HuBERT 基盤をダウンロードします。")
        print("ライセンス: コードは MIT、重み（lj1995/GPT-SoVITS）も MIT（商用 OK）。")
    elif settings.engine == "MaskGCT":
        print("MaskGCT は Amphion の Masked Generative Codec TTS です（ゼロショット voice cloning）。")
        print(f"デフォルト voice: {settings.maskgct_default_voice}")
        print(f"prompt_lang: {settings.maskgct_prompt_lang} / target_lang: {settings.maskgct_target_lang}")
        print("voice 候補: default（同梱の models/tts/maskgct/wav/prompt.wav を参照音声として使用）")
        if settings.maskgct_prompt_wav and settings.maskgct_prompt_text:
            print(f"             clone（参照音声: {settings.maskgct_prompt_wav}）")
        else:
            print("             clone は --maskgct-prompt-wav と --maskgct-prompt-text の両方を指定すると有効になります")
        print("対応言語: en / zh（およびその他、prompt_lang / target_lang で指定）。")
        print("注意: GPU 推奨（VRAM ~10-12GB）。Python 3.10 venv で torch==2.0.1 をインストールします。")
        print("ライセンス警告: コードは MIT、重み（amphion/MaskGCT）は **CC-BY-NC-4.0** で")
        print("                 商用利用は不可です。")
    elif settings.engine == "StyleTTS2":
        print("StyleTTS 2 は yl4579 の高品質 TTS です（拡散 + SLM 敵対学習、英語）。")
        print(f"デフォルト voice: {settings.styletts2_default_voice}")
        print(f"alpha: {settings.styletts2_alpha} / beta: {settings.styletts2_beta}")
        print(f"diffusion_steps: {settings.styletts2_diffusion_steps} / embedding_scale: {settings.styletts2_embedding_scale}")
        print("voice 候補: default（プロンプトなし、ランダム話者をサンプリング）")
        if settings.styletts2_prompt_wav:
            print(f"             clone（参照音声: {settings.styletts2_prompt_wav}）")
        else:
            print("             clone は --styletts2-prompt-wav を指定すると有効になります")
        print("対応言語: 英語のみ（gruut フォニマイザー）。日本語テキストは正しく発音されません。")
        print("注意: GPU 推奨（VRAM ~2-4GB）。Python 3.11 venv で legacy 依存を分離します。")
        print("ライセンス: コードは MIT（pip 版 styletts2 / 上流とも）。重み（LibriTTS）は")
        print("           上流の Custom License で、合成であることの開示が要求されます。")
    elif settings.engine == "CSM-1B":
        print("CSM-1B は Sesame AI の対話特化 TTS です（Llama 3.2 backbone + Mimi codec）。")
        print(f"モデル: {settings.csm_hf_model} + {settings.csm_llama_model}")
        print(f"デフォルト voice: {settings.csm_default_voice} / speaker_id: {settings.csm_default_speaker}")
        print(f"max_audio_length_ms: {settings.csm_max_audio_length_ms} / temperature: {settings.csm_temperature}")
        print("voice 候補: default, speaker_0, speaker_1, ...（任意の整数 speaker_id）")
        print("対応言語: 英語のみ。日本語テキストは正しく発音されません。")
        print("注意: GPU 推奨（VRAM ~6GB）。Python 3.11 venv を作成し torch==2.4.0 をインストールします。")
        print("HF gated: 初回利用時に sesame/csm-1b と meta-llama/Llama-3.2-1B 双方の同意が必要です。")
        print("          環境変数 HF_TOKEN が必要です（Colab Secrets への登録だけでは渡りません。手順は README を参照）。")
        print("ライセンス: コードと重みとも Apache 2.0（商用 OK）。Llama-3.2-1B は Llama 3.2 Community License。")
    elif settings.engine == "MisoTTS":
        print("MisoTTS は Miso Labs の対話特化 8B TTS です（Sesame CSM フォーク、Llama 8B backbone + 300M audio decoder + Mimi codec）。")
        print(f"モデル: {settings.misotts_hf_model}")
        print(f"デフォルト voice: {settings.misotts_default_voice} / speaker_id: {settings.misotts_default_speaker}")
        print(f"max_audio_length_ms: {settings.misotts_max_audio_length_ms} / temperature: {settings.misotts_temperature} / topk: {settings.misotts_topk}")
        print("voice 候補: default, speaker_0, speaker_1, ...（任意の整数 speaker_id）")
        if settings.misotts_prompt_wav:
            print(f"             clone（参照音声: {settings.misotts_prompt_wav} / 書き起こし: {settings.misotts_prompt_text}）")
        else:
            print("             clone は --misotts-prompt-wav を指定すると有効になります（任意で --misotts-prompt-text も併用）")
        print("対応言語: 英語中心（CSM / Llama 系譜）。対応言語は upstream で明記されていません。")
        print("注意: 8B モデルのため A100 必須（~32GB F32 ckpt → bf16 ~16GB + Mimi codec/活性化。T4/L4 では OOM の想定）。")
        print("      Python 3.11 venv を作成し torch==2.4.0（CSM と同じ pin）をインストールします。")
        print(f"トークナイザ: {settings.misotts_tokenizer_repo}（上流ハードコードの gated meta-llama/Llama-3.2-1B を ungated ミラーへリダイレクト）。")
        print("          既定の unsloth/Llama-3.2-1B はバイト同一なので HF_TOKEN もライセンス同意も不要です。")
        print("          公式ソースを使う場合は --misotts-tokenizer-repo meta-llama/Llama-3.2-1B（HF_TOKEN + 同意が必要）。")
        print("生成音声には SilentCipher による不可聴ウォーターマークが generate() 内で常時付与されます（除去禁止）。")
        print("ライセンス: MisoTTS のコード / 重みとも Modified MIT（商用 OK。MAU 5,000万超 or 月商 $1,000万超の製品は UI に 'Miso Labs' 表示義務）。")
        print("          実行時に読む Llama 3.2 トークナイザ（ミラー / 公式いずれも）は Llama 3.2 Community License の対象です。")
    elif settings.engine == "ChatTTS":
        print("ChatTTS は 2noise の対話特化 TTS です（笑い声 / ためらい / ポーズなどを表現）。")
        print(f"デフォルト voice: {settings.chattts_default_voice}")
        print(f"seed: {settings.chattts_seed} / temperature: {settings.chattts_temperature}")
        print("voice 候補: default（CHATTTS_SEED から再現可能な話者を生成）, random（毎回ランダム話者）")
        print("対応言語: 英語 / 中国語のみ。日本語テキストは正しく発音されません。")
        print("注意: 重みには高周波ノイズが意図的に挿入されており（乱用防止）、出力品質はやや劣化します。")
        print("ライセンス警告: コードは AGPL-3.0+、重みは CC-BY-NC-4.0 で **商用利用は不可**（教育 / 研究用途のみ）。")
    elif settings.engine == "Bark":
        print("Bark は Suno AI の生成的 TTS です（13言語対応、ノンバーバル音/効果音も生成可能）。")
        print(f"デフォルト voice: {settings.bark_default_voice}")
        print(f"small models: {'有効（VRAM ~8GB）' if settings.bark_use_small_models else '無効（フル版、VRAM ~12GB）'}")
        print("voice 候補は Bark 公式 Speaker Library 名（例: v2/en_speaker_0..9, v2/ja_speaker_0..9 など13言語×10話者）。")
        print("対応言語: en, de, es, fr, hi, it, ja, ko, pl, pt, ru, tr, zh")
        print("注意: GPU 推奨。生成プロセスはランダム性があり、同じ入力でも結果が変わります。")
        print("ライセンス: コードと重みとも MIT（商用 OK、ただし研究目的での提供を上流が明記）。")
    elif settings.engine == "VibeVoice-Realtime":
        print("VibeVoice-Realtime は Microsoft の0.5Bリアルタイム単一話者TTSです（最大約10分）。")
        print(f"モデル: {settings.vibevoice_hf_model}")
        print(f"デフォルト speaker: {settings.vibevoice_default_speaker}（公式の事前計算済み.pt）")
        print(f"DDPM steps: {settings.vibevoice_ddpm_steps} / cfg_scale: {settings.vibevoice_cfg_scale}")
        print("voice: default または /v1/voices に表示されるプリセット名。voice cloning は非対応です。")
        print("対応言語: 英語が正式対象。日/独/仏/伊/韓/蘭/波/葡/西は実験的プリセットです。")
        print("注意: GPU 必須。speed変更・マルチスピーカー・独自参照音声は非対応です。")
        print("ライセンス: コード・重みはMIT。ただしモデルカードは研究開発用途に限定し、")
        print("           商用/実運用、非合意のなりすまし、偽情報、低遅延voice conversion等を対象外とします。")
    elif settings.engine == "OmniVoice":
        print("OmniVoice は0.6Bの拡散型TTSです（600言語以上、auto / voice design / voice cloning）。")
        print(f"モデル: {settings.omnivoice_hf_model} / language: {settings.omnivoice_language}")
        print(f"デフォルト voice: {settings.omnivoice_default_voice}")
        print(f"diffusion steps: {settings.omnivoice_num_steps} / guidance: {settings.omnivoice_guidance_scale}")
        print("voice: auto。--omnivoice-instruct で design、prompt wav + text で clone が有効になります。")
        print("注意: GPU推奨（CPUでも実行可能ですが低速）。音声クローンは同意済み音声のみ使用してください。")
        print("ライセンス: コード Apache-2.0、主モデル重み CC-BY-NC（商用不可）。")
        print("             同梱Higgs Audio 2 tokenizerはBoson Community License（年次利用者10万人超は追加許諾）。")
    elif settings.engine == "FireRedTTS2":
        print("FireRedTTS2 は1.5Bの長尺・多話者・多言語TTSです（日本語を含む7言語）。")
        print(f"モデル: {settings.fireredtts2_hf_model} / mode: {settings.fireredtts2_generation_mode}")
        print(f"デフォルト voice: {settings.fireredtts2_default_voice}")
        print(f"temperature: {settings.fireredtts2_temperature} / topk: {settings.fireredtts2_topk} / bf16: {settings.fireredtts2_use_bf16}")
        print("monologue: random、またはprompt wav + textでclone。dialogue: inputに[S1]...[S4]を指定。")
        print("注意: CUDA GPU必須。モードごとに約8.27GBのLLM checkpointを別途取得します。")
        print("ライセンス: コード・重み・Qwen tokenizerはApache-2.0。")
        print("             上流READMEはzero-shot voice cloningを学術研究目的に限定しています。")
    elif settings.engine == "IndexTTS2":
        print("IndexTTS2 は英語・中国語向けのzero-shot voice cloning TTSです。")
        print(f"モデル: {settings.indextts2_hf_model} / fp16: {settings.indextts2_use_fp16}")
        print(f"デフォルト voice: {settings.indextts2_default_voice}")
        print(f"emotion alpha: {settings.indextts2_emotion_alpha} / random: {settings.indextts2_use_random}")
        print("voice: default（公式demo参照音声）、または --indextts2-prompt-wav で clone。")
        print("感情は参照音声・自然言語説明・8次元vectorのいずれかで話者音色と独立に制御できます。")
        print("注意: GPU推奨（CPUも上流で対応するが低速）。公開版では尺指定・speed変更は未有効です。")
        print("ライセンス警告: 本体はBilibili Model Use License。大規模事業者は別途許諾が必要です。")
        print("                 必須のMaskGCT semantic codecがCC-BY-NC-4.0のため実効上は非商用です。")
    elif settings.engine == "IndexTTS-2.5":
        print("IndexTTS-2.5 は日本語・英語・中国語・スペイン語・アラビア語に対応します。")
        print(f"language: {settings.indextts25_language} / デフォルト voice: {settings.indextts25_default_voice}")
        print("voice: default（公式デモの参照音声）、clone（--indextts25-prompt-wav が必要）")
        print("Colab は L4 推奨。リクエストで speed を 0.5〜2.0 に指定できます。")
    elif settings.engine == "DramaBox":
        print("DramaBox は Resemble AI の表現力豊か（directable）な TTS です（LTX-2.3 + IC-LoRA、英語中心）。")
        print(f"モデル: {settings.dramabox_hf_model} + Gemma snapshot: {settings.dramabox_gemma_repo}")
        print(f"デフォルト voice: {settings.dramabox_default_voice} / 参照プリセット: {settings.dramabox_default_ref_voice}")
        print(f"cfg_scale: {settings.dramabox_cfg_scale} / stg_scale: {settings.dramabox_stg_scale} / duration_multiplier: {settings.dramabox_duration_multiplier}")
        print(f"dtype: {settings.dramabox_dtype} / compile: {settings.dramabox_compile} / bnb_4bit: {settings.dramabox_bnb_4bit}")
        print("voice 候補: default（assets/voices/<DRAMABOX_DEFAULT_REF_VOICE> を参照音声として使用）")
        if settings.dramabox_prompt_wav:
            print(f"             clone（参照音声: {settings.dramabox_prompt_wav}）")
        else:
            print("             clone は --dramabox-prompt-wav を指定すると有効になります（10秒以上の参照音声推奨）")
        print("             同梱プリセット（female_american, female_shadowheart, male_arnie, male_conan,")
        print("                          male_harvey_keitel, male_old_movie, male_petergriffin, male_samuel_j）も voice に直接指定可能です。")
        print("プロンプト記法: ディレクター調の英語プロンプトを推奨。例:")
        print("  'A woman speaks warmly, \"Hello, how are you today?\" She laughs, \"Hahaha, it is so good to see you!\"'")
        print("対応言語: 英語中心（Gemma 3 12B エンベディング）。日本語等の非英語テキストは正しく発音されません。")
        print("注意: A100 GPU 必須（VRAM ~24GB ピーク、T4/V100 では起動不可）。初回起動時に約 8.5GB のモデル + Gemma snapshot をダウンロードします。")
        print("生成音声には Resemble Perth による不可聴ウォーターマークが常時付与されます（除去不可）。")
        print("ライセンス警告: コードと重みは **LTX-2 Community License Agreement**（Lightricks）。")
        print("                年商 $10M+ の組織は商用ライセンス必須。非競合条項・配布時の同ライセンス継承条項あり。")
    elif settings.engine == "Scenema":
        print("Scenema Audio は Scenema AI の表現力豊か / 演技指向 TTS です（LTX-2.3 派生 + Gemma 3 12B、英語中心、多言語可）。")
        print(f"デフォルト voice: {settings.scenema_default_voice} / gender: {settings.scenema_default_gender}")
        print(f"seed: {settings.scenema_seed} (-1=ランダム) / pace: {settings.scenema_pace} / validate: {settings.scenema_validate}")
        print(f"skip_vc: {settings.scenema_skip_vc} / vc_steps: {settings.scenema_vc_steps} / vc_cfg_rate: {settings.scenema_vc_cfg_rate}")
        print(f"background_sfx: {settings.scenema_background_sfx} / Gemma quantize: {settings.scenema_gemma_quantize}")
        print("voice 候補: default, warm_male, smoky_female, child_girl, elderly_male, elderly_female")
        print("            voice に上記プリセット名以外を渡すと、その文字列を voice description として直接使用します。")
        if settings.scenema_prompt_wav:
            print(f"             clone（参照音声: {settings.scenema_prompt_wav}）")
        else:
            print("             clone は --scenema-prompt-wav を指定すると有効になります（10〜20秒の参照音声推奨）")
        print("入力テキストはそのまま <speak> でラップされ Scenema に渡されます。")
        print("上級者は input に直接 <speak voice=\"...\" gender=\"...\"><action>...</action>... </speak> の XML を書くと、")
        print("pass-through され action / sound タグなどの演技指示がそのまま効きます。")
        print("対応言語: 英語中心。Scenema は主要世界言語にも対応（モデルカード参照）。")
        print("注意: A100 GPU 必須（40GB VRAM）。初回起動時に約 38GB のチェックポイントをダウンロードします。")
        print("      Gemma 3 12B IT は HF gated。https://huggingface.co/google/gemma-3-12b-it で同意し、")
        print("      環境変数 HF_TOKEN を設定してから起動してください（Colab Secrets への登録だけでは渡りません。手順は README を参照）。")
        print("ライセンス: コードは MIT。Scenema Audio の重み（ScenemaAI/scenema-audio）は LTX-2.3 から派生のため、")
        print("            **LTX-2 Community License Agreement**（Lightricks）が適用されます（DramaBox と同じ）。")
        print("            Gemma 3 12B IT は Gemma Terms of Use（Google）。")
        print("            年商 $10M+ の組織は LTX-2 商用ライセンス、Gemma も商用利用は Gemma 規約遵守が必要です。")
    elif settings.engine == "Serifu-TTS":
        print(f"Serifu-TTS は日本語専用です。CPU / ONNX、voice: {settings.serifu_tts_default_voice}、seed: {settings.serifu_tts_seed}")
        print("内蔵6話者、感情指定・クローン非対応。WAV 24 kHz、speed 0.5〜2.0。")
        print("Serifu TTS by erlidev, https://huggingface.co/erlidev/serifu-tts, CC BY-SA 4.0")
        print("上流のファイルは未改変です。models/decoder.onnx のみ MIT（Aratako）。")
    elif settings.engine == "Supertonic":
        print("Supertonic は Supertone Inc. の超軽量オンデバイス TTS です（ONNX、~99M params、CPU 動作可）。")
        print(f"モデル: {settings.supertonic_model}")
        print(f"デフォルト voice: {settings.supertonic_default_voice}")
        print(f"デフォルト language: {settings.supertonic_default_lang}")
        print(f"total_steps: {settings.supertonic_total_steps}")
        print("voice 候補: M1, M2, M3, M4, M5（男性）/ F1, F2, F3, F4, F5（女性）")
        print("対応言語 (supertonic-3, 31言語 + na fallback):")
        print("  en, ko, ja, ar, bg, cs, da, de, el, es, et, fi, fr, hi, hr, hu,")
        print("  id, it, lt, lv, nl, pl, pt, ro, ru, sk, sl, sv, tr, uk, vi, na")
        print("注意: GPU 不要（ONNX Runtime で CPU 動作）。Voice cloning は未対応（preset のみ）。")
        print("ライセンス: コードは MIT、重みは OpenRAIL-M（商用 OK、ディープフェイク等の use-based 制限あり）。")
    elif settings.engine == "Sine-Wave-TTS":
        print("Sine-Wave-TTS は日本語テキストを決定論的な電子音に変換します（CPU 動作）。")
        print(f"upstream ref: {settings.sine_wave_tts_ref}")
        print(
            "デフォルト voice: "
            f"{settings.sine_wave_tts_default_speaker}:{settings.sine_wave_tts_default_emotion}"
        )
        print("speaker: default, chirpy, deep, robotic, songful")
        print("emotion: neutral, joy, sad, angry, surprise, calm, fear")
        print("注意: 人間の発話ではなく、言葉として聞き取れないビープ音声です。")
        print("ライセンス: MIT（モデル重みなし、商用利用可）。")
    elif settings.engine == "Irodori-TTS":
        print("Irodori-TTS は日本語向けの Flow Matching TTS です（48kHz、MIT）。")
        print(f"モデル: {settings.irodori_hf_checkpoint}")
        print(f"コーデック: {settings.irodori_codec_repo}")
        print(
            f"精度: model={settings.irodori_model_precision} / "
            f"codec={settings.irodori_codec_precision}"
        )
        if "v4" in settings.irodori_hf_checkpoint.lower():
            if "v4.1" in settings.irodori_hf_checkpoint.lower():
                print("v4.1-Small: v4-Small の Duration Predictor 改良版です。")
            else:
                print("v4-Small: 従来版チェックポイントです。")
            print("             text / reference / caption を統合したモデルです。")
            print("           text-only または参照音声による Voice cloning を利用できます。")
        print("Duration Predictor の有無はチェックポイントのメタデータから自動判定します。")
        print(f"デフォルト voice: {settings.irodori_default_voice}")
        print("voice 候補: default（参照音声なし）")
        if settings.irodori_prompt_wav:
            print(f"             clone（参照音声: {settings.irodori_prompt_wav}）")
        else:
            print("             clone は --irodori-prompt-wav を指定すると有効になります")
        print("生成音声には上流ランタイムが SilentCipher ウォーターマークを適用します。")
        print("ライセンス: コード・v1/v2/v3/v4/v4.1 重み・既定コーデックはいずれも MIT。")
        print("乱用防止: なりすまし・ディープフェイク用途には使用しないでください。")
    elif settings.engine == "Irodori-TTS-Large":
        print("Irodori-TTS-Large は公式の約32.9億パラメータ日本語TTSです（48kHz）。")
        print(f"モデル: {settings.irodori_large_hf_checkpoint}")
        print(f"コーデック: {settings.irodori_large_codec_repo}")
        print(
            f"精度: model={settings.irodori_large_model_precision} / "
            f"codec={settings.irodori_large_codec_precision}"
        )
        print(f"デフォルト voice: {settings.irodori_large_default_voice}")
        print("voice='default': instructions なし=通常TTS、あり=Voice Design")
        if settings.irodori_large_prompt_wav:
            print("voice='clone': instructions なし=Voice Clone、あり=スタイル指定付きClone")
            print(f"参照音声: {settings.irodori_large_prompt_wav}")
        else:
            print("clone は --irodori-large-prompt-wav を指定すると有効になります")
        print("参照音声の書き起こしは不要です。複数の短い音声を合計30秒程度使う方法を上流は推奨しています。")
        print("既定はINT8 weight-only量子化版です。L4ではBF16演算を使用します。")
        print("生成音声には上流ランタイムがSilentCipherウォーターマークを適用します。")
        print("ライセンス: コードはMIT、重みはGemma Terms of Use、既定コーデックはMITです。")
        print("乱用防止: 本人の同意がない声の模倣、なりすまし、誤情報用途には使用しないでください。")
    elif settings.engine == "Irodori-TTS-v5":
        print("Irodori-TTS-v5 は公式 v5-Small（約11.9億パラメータ、48kHz、MIT）です。")
        print(f"モデル: {settings.irodori_v5_hf_checkpoint}")
        print(f"コーデック: {settings.irodori_v5_codec_repo}")
        print(
            f"精度: model={settings.irodori_v5_model_precision} / "
            f"codec={settings.irodori_v5_codec_precision} / steps={settings.irodori_v5_num_steps}"
        )
        print(f"デフォルト voice: {settings.irodori_v5_default_voice}")
        print("voice='default': 参照音声なし。Voice caption（声の説明）があれば Voice Design")
        if settings.irodori_v5_voice_caption:
            print(f"  既定の Voice caption: {settings.irodori_v5_voice_caption}")
        print("  リクエストごとに拡張フィールド voice_caption で上書きできます")
        if settings.irodori_v5_prompt_wav:
            print(f"voice='clone': 参照音声 {settings.irodori_v5_prompt_wav}（書き起こし不要）")
        else:
            print("clone は --irodori-v5-prompt-wav を指定すると有効になります")
        print("instructions は Style caption（話し方・演技）として渡します。")
        if settings.irodori_v5_default_instructions:
            print(f"  既定の Style caption: {settings.irodori_v5_default_instructions}")
        print("input 内のタグで演技を指定できます: [calm, measured narration] / [soft sigh] / <whisper>...</whisper>")
        print("v4.1 までの絵文字による演技制御は廃止され、タグに置き換わりました。")
        print("生成音声には上流ランタイムが SilentCipher ウォーターマークを適用します。")
        print("ライセンス: コード・v5 重み・既定コーデックはいずれも MIT。")
        print("乱用防止: 本人の同意がない声の模倣、なりすまし、誤情報用途には使用しないでください。")
    elif settings.engine == "Irodori-TTS-v5-PDD":
        print("Irodori-TTS-v5-PDD は DeNA が v5-Small を PDD 蒸留した少ステップ版です（MIT）。")
        print(f"モデル: {settings.irodori_v5_pdd_hf_checkpoint}")
        print("  dena-ai/Irodori-TTS-v5-Small-PDD-2step に切り替えるとさらに高速（品質はやや低下）")
        print(f"コーデック: {settings.irodori_v5_pdd_codec_repo}")
        print(
            f"精度: model={settings.irodori_v5_pdd_model_precision} / "
            f"codec={settings.irodori_v5_pdd_codec_precision}"
        )
        print("ステップ数はチェックポイントから自動判定します（guidance は重みに蒸留済み）。")
        if settings.irodori_v5_pdd_decoder == "none":
            print("decoder: 元の Semantic-DACVAE decoder（w768-48k / w384-48k で蒸留 decoder に切替可）")
        else:
            print(
                f"decoder: 蒸留 decoder {settings.irodori_v5_pdd_decoder_repo}/"
                f"{settings.irodori_v5_pdd_decoder}（v4.1 の出力で学習。v5 との組み合わせは配布元未評価）"
            )
        print(f"デフォルト voice: {settings.irodori_v5_pdd_default_voice}")
        print("voice='default': 参照音声なし。Voice caption（声の説明）があれば Voice Design")
        if settings.irodori_v5_pdd_voice_caption:
            print(f"  既定の Voice caption: {settings.irodori_v5_pdd_voice_caption}")
        print("  リクエストごとに拡張フィールド voice_caption で上書きできます")
        if settings.irodori_v5_pdd_prompt_wav:
            print(f"voice='clone': 参照音声 {settings.irodori_v5_pdd_prompt_wav}（書き起こし不要）")
        else:
            print("clone は --irodori-v5-pdd-prompt-wav を指定すると有効になります")
        print("instructions は Style caption（話し方・演技）として渡します。")
        if settings.irodori_v5_pdd_default_instructions:
            print(f"  既定の Style caption: {settings.irodori_v5_pdd_default_instructions}")
        print("input 内のタグで演技を指定できます: [calm, measured narration] / <whisper>...</whisper>")
        print("生成音声には上流ランタイムが SilentCipher ウォーターマークを適用します。")
        print("ライセンス: コード・PDD 重み・既定コーデック・蒸留 decoder はいずれも MIT。")
        print("乱用防止: 本人の同意がない声の模倣、なりすまし、誤情報用途には使用しないでください。")
    elif settings.engine == "Irodori-TTS-Anime":
        print("Irodori-TTS-Anime は Irodori-TTS-v4.1-Small のアニメ調ファインチューニングです。")
        print("配布元: phasefield-audio（Aratako 公式モデルではない第三者配布）")
        print(f"モデル: {settings.irodori_anime_hf_checkpoint}")
        print(f"コーデック: {settings.irodori_anime_codec_repo}")
        print(
            f"精度: model={settings.irodori_anime_model_precision} / "
            f"codec={settings.irodori_anime_codec_precision}"
        )
        print("voice パラメータは 'default' のみ対応します。")
        print("現在の OpenAI 互換ラッパーは text-only・参照音声なしで推論します。")
        print("caption、Voice cloning、emoji による演技制御は公開していません。")
        print("生成音声には上流ランタイムが SilentCipher ウォーターマークを適用します。")
        print("ライセンス: 上流コード・モデル重み・既定コーデックはいずれも MIT。")
        print("乱用防止: なりすまし・ディープフェイク用途には使用しないでください。")
    elif settings.engine == "Irodori-TTS-MF":
        print("Irodori-TTS-MF は公式 v4.1-Small の高速版です（48kHz、MIT）。")
        print(f"モデル: {settings.irodori_mf_hf_checkpoint}")
        print(f"コーデック: {settings.irodori_mf_codec_repo}")
        print("通常4回の処理で音声を生成する推奨設定を自動選択します。")
        print(f"デフォルト voice: {settings.irodori_mf_default_voice}")
        print("voice 候補: default（参照音声なし）")
        if settings.irodori_mf_prompt_wav:
            print(f"             clone（参照音声: {settings.irodori_mf_prompt_wav}）")
        else:
            print("             clone は --irodori-mf-prompt-wav を指定すると有効になります")
        print("生成音声には上流ランタイムが SilentCipher ウォーターマークを適用します。")
        print("ライセンス: 上流コード・モデル重み・既定コーデックはいずれも MIT。")
        print("乱用防止: なりすまし・ディープフェイク用途には使用しないでください。")
    elif settings.engine == "Irodori-TTS-Lite":
        print("Irodori-TTS-Lite は Irodori-TTS の int4 量子化ランタイムです（~1GB VRAM、音質ほぼ無劣化、MIT）。")
        print(f"モデル: {settings.irodori_lite_hf_checkpoint} / file: {settings.irodori_lite_checkpoint_file}")
        print(f"コーデック: {settings.irodori_lite_codec_repo}")
        print(f"codec int4: {'有効（VRAM さらに節約）' if settings.irodori_lite_codec_int4 else '無効（fp16 codec）'}")
        print("voice パラメータは現在 'default'（voice-design に焼き込まれた話者）のみ対応です。")
        if "v3" in settings.irodori_lite_hf_checkpoint.lower():
            print("v3 int4: Duration Predictor を使用するため seconds は自動推定されます。")
        else:
            print("voice-design int4: Duration Predictor を持たないため pyopenjtalk の音素数から seconds を導出します。")
        print("注意: GPU 推奨（VRAM ~1GB）。Triton カーネル使用のため Linux + CUDA 必須。")
        print("ライセンス: コード（runtime / patch）と重み（kizuna-intelligence/*-int4）はいずれも MIT。")
        print("           ベースの Aratako/Irodori-TTS と DACVAE コーデックも MIT。")
    elif settings.engine == "Vyvo-Multilingual":
        _vyvo_en_ft = "EN-FT" in settings.vyvo_hf_model
        _vyvo_ja_ft = "JA-FT" in settings.vyvo_hf_model
        print("Vyvo-Multilingual は Vyvo の LLM ベース TTS です（Qwen3-0.6B backbone + kyutai/mimi codec）。")
        print(f"モデル: {settings.vyvo_hf_model} / codec: {settings.vyvo_mimi_repo}")
        print("選択可能な checkpoint:")
        print("  Vyvo/Vyvo-Multilingual-v0.1       … 英語 + 日本語、重みは Apache-2.0（日本語の品質は限定的）")
        print("  Vyvo/Vyvo-Multilingual-EN-FT-v0.1 … 英語専用ファインチューン（単一話者・英語高品質）、重みは MIT。ベースの派生で新世代ではありません")
        print("  Vyvo/Vyvo-Multilingual-JA-FT-v0.1 … 日本語専用ファインチューン（単一話者・日本語高品質）、重みは MIT。ベースの派生で新世代ではありません")
        print(f"temperature: {settings.vyvo_temperature} / top_p: {settings.vyvo_top_p} / repetition_penalty: {settings.vyvo_repetition_penalty}")
        print(f"max_new_tokens: {settings.vyvo_max_new_tokens} / min_new_tokens: {settings.vyvo_min_new_tokens}")
        print(f"デフォルト voice: {settings.vyvo_default_voice}")
        print("voice 候補: clone（== default。いずれも参照音声が必須）")
        if settings.vyvo_prompt_wav and settings.vyvo_prompt_text:
            print(f"             参照音声: {settings.vyvo_prompt_wav} / 書き起こし: {settings.vyvo_prompt_text}")
        else:
            print("             参照音声未設定: --vyvo-prompt-wav と --vyvo-prompt-text の両方が必須です。")
            print("             (Vyvo は内蔵スピーカーを持たないゼロショット cloning モデルで、参照なしの推論はできません。未設定時は 4xx を返します。)")
        _vyvo_langs = "英語専用" if _vyvo_en_ft else "日本語専用" if _vyvo_ja_ft else "英語 / 日本語"
        print(f"対応言語: {_vyvo_langs}。出力は 24 kHz（mimi codec）。")
        print("構成: 上流リポジトリは無く、モデルカードの transformers 推論コードを in-process で実行します。")
        print("      Python 3.12 venv で torch==2.9.1+cu128 / transformers==5.0.0 を導入します。")
        print("注意: GPU 推奨（0.9B + mimi。L4 で動作想定、VRAM ~2-4GB 程度）。初回は重み（Vyvo + kyutai/mimi）をダウンロードします。")
        _vyvo_w_lic = "MIT" if (_vyvo_en_ft or _vyvo_ja_ft) else "Apache-2.0"
        print(f"ライセンス: コードは Apache-2.0、現在選択中の重みは {_vyvo_w_lic}（いずれも商用 OK）。ただし kyutai/mimi コーデックは CC-BY-4.0 で帰属表示が必要です。")
        print("乱用防止: 参照音声は権利のあるもの（話者の同意）のみを使用してください。")
    elif settings.engine == "speech.cpp":
        _sc_qwen3 = settings.speech_cpp_model.startswith("qwen3-tts")
        print("speech.cpp は C++/ggml の単一実行ファイルで Qwen3-TTS / Irodori-TTS v4.1 の GGUF を動かすサーバです（Python・PyTorch・CUDA 不要）。")
        print(f"speech.cpp: v{settings.speech_cpp_version} / モデル: {settings.speech_cpp_model} / device: {settings.speech_cpp_device}")
        print(f"Vulkan: {'有効（libvulkan1 と NVIDIA ICD を用意、使えなければ CPU 版）' if settings.speech_cpp_use_vulkan else '無効（CPU 版）'}")
        print(f"language: {settings.speech_cpp_language or 'auto'}")
        print(f"デフォルト voice: {settings.speech_cpp_default_voice}")
        if _sc_qwen3:
            print(f"voice 候補: default（= {settings.speech_cpp_qwen3_speaker}）/ aiden / dylan / eric / ono_anna / ryan / serena / sohee / uncle_fu / vivian")
            print("             clone は非対応（Qwen3-TTS CustomVoice はクローンできません。Irodori-TTS のモデルを選んでください）")
            print("speed は 1.0 のみ。instructions（話し方の指示）は qwen3-tts-1.7b のみ対応。")
        else:
            print("voice 候補: default（参照なし。instructions で声を言葉で指定できる VoiceDesign）")
            if settings.speech_cpp_prompt_wav:
                print(f"             clone（参照音声: {settings.speech_cpp_prompt_wav}）")
            else:
                print("             clone は --speech-cpp-prompt-wav を指定すると有効になります")
            if settings.speech_cpp_instructions:
                print(f"既定の instructions: {settings.speech_cpp_instructions}")
            print(f"steps: {settings.speech_cpp_steps or 'モデル既定（MF 4 / 通常 40）'}")
            print("注意: speech.cpp 版の Irodori-TTS は SilentCipher の透かしを付けません（上流 speech.cpp が未対応）。")
            print("乱用防止: 本人の同意なく声を複製しない・ディープフェイクに使わない（Irodori-TTS のモデルカードの制限）。")
        print("ライセンス: speech.cpp のコードは MIT。Qwen3-TTS の重みは Apache-2.0、Irodori-TTS v4.1 の重みとコーデックは MIT。")
    elif settings.engine == "Drama-3-Japanese-v2":
        print(f"Drama-3-Japanese-v2（{settings.drama3_v2_model}、CUDA） Built with Fish Audio")
        print(f"既定の voice: {settings.drama3_v2_default_voice}。default は参照なし、clone は参照 WAV と書き起こしが必要です。")
        print("voice_caption は default 専用です。style_caption はどちらでも使えます。")
        print(f"入力はキャプション込みで 500 文字まで、生成はチャンクごとに最大 {settings.drama3_v2_max_seconds} 秒です。")
        print("公開 URL を他人と共有しないでください。第三者へのホスティングには Fish Audio との別途書面契約が必要です。")
    elif settings.engine == "drama3-small":
        print("drama3-small は Fish Audio Drama 3 を枝刈り・3bit 量子化した GGUF を audio.cpp で動かすエンジンです（日本語 / 英語）。Built with Fish Audio.")
        print(f"audio.cpp: {settings.drama3_audiocpp_commit[:8]} + モデル同梱パッチ（初回は CUDA ビルドに時間がかかります）")
        if settings.drama3_model == "japanese":
            print(f"モデル: {settings.drama3_japanese_hf_repo}@{settings.drama3_japanese_hf_revision[:8]}（Aratako/Drama-3-Japanese の audio.cpp 用 IQ3_XXS、約 10GB、日本語専用）")
        else:
            print(f"モデル: {settings.drama3_hf_repo}@{settings.drama3_hf_revision[:8]}（約 10.5GB）")
        print(f"デフォルト voice: {settings.drama3_default_voice}")
        print("voice 候補: default（参照音声なし。文頭の [英語の指示] や instructions で話し方を指定）")
        if settings.drama3_prompt_wav:
            print(f"             clone（参照音声: {settings.drama3_prompt_wav}）")
        else:
            print("             clone は --drama3-prompt-wav（10〜30 秒推奨）と書き起こし --drama3-prompt-text を指定すると有効になります")
        print(f"sampling: temperature={settings.drama3_temperature} / top_p={settings.drama3_top_p} / top_k={settings.drama3_top_k} / max_tokens={settings.drama3_max_tokens}")
        print(f"pause fix: max_pause_frames={settings.drama3_max_pause_frames}（0 で無効）")
        print("注意: GPU 必須（L4 推奨。VRAM は短文で約 11GB、30〜40 秒の出力で 13〜15GB）。")
        print("ライセンス: audio.cpp のコードは Apache-2.0。重みは Fish Audio Community License v1.0（研究・非商用は無料、年商 50 万ドル未満なら限定的な商用可）。")
        print("公開 URL を第三者に使わせる運用（Hosted Service）は Fish Audio との別契約が必要です。URL は自分だけで使ってください。")
        print("禁止事項: 本人の同意なく声を模倣しない・なりすまし・透かしや来歴情報の除去など（モデルカード／ライセンス IV(b)）。")
    elif settings.engine == "ACE-Music-V1-Flash":
        print("ACE Music v1 Flash は TTS ではなく音楽生成エンジンです（歌声 30 言語 / インスト、48kHz ステレオ）。ACE Music: https://acemusic.ai")
        print("input（TEST_TEXT）は読み上げる文ではなく曲の説明文です。例: Upbeat J-pop, bright female vocal, 128 BPM")
        print(f"歌詞: {settings.ace_music_lyrics!r}（空ならインスト。リクエストの lyrics で上書き可）")
        print(f"長さ: 既定 {settings.ace_music_duration:g} 秒 / 上限 {settings.ace_music_max_duration:g} 秒（L4 では曲の長さとほぼ同じ生成時間がかかり、公開 URL は約 100 秒で切断されます）")
        print(f"precision: {settings.ace_music_precision} / ABC 譜を先に書く: {settings.ace_music_abc}")
        print("利用可能 voice: default のみ（歌声は input の説明文で指定）")
        print("重みのライセンス: 音楽生成サービスとして第三者に提供するには別途契約が必要です。公開 URL は共有しないでください。")
    else:
        print(f"{settings.engine} の追加情報はありません。")


def launch_cloudflared(settings: Settings) -> str | None:
    ensure_cloudflared(settings.cloudflared_path)
    log_path = settings.log_dir / "cloudflared.log"
    log_file = open(log_path, "w")  # noqa: SIM115
    subprocess.Popen(
        [
            str(settings.cloudflared_path),
            "tunnel",
            "--url",
            f"http://127.0.0.1:{settings.app_port}",
            "--no-autoupdate",
        ],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        cwd=str(settings.root_dir),
        start_new_session=True,
    )
    public_url = None
    read_pos = 0
    start = time.time()
    while time.time() - start < 60:
        time.sleep(0.5)
        with open(log_path) as f:
            f.seek(read_pos)
            new_text = f.read()
            read_pos = f.tell()
        if new_text:
            print(new_text, end="", flush=True)
            match = re.search(r"https://[-a-zA-Z0-9]+\.trycloudflare\.com", new_text)
            if match:
                public_url = match.group(0)
                break
    return public_url


def synth_test_wav(settings: Settings, base_url: str):
    output_path = settings.output_dir / f"{settings.engine.lower().replace(' ', '-').replace('/', '-')}.wav"
    selected_voice = resolve_selected_voice(settings)
    payload = {
        "model": settings.openai_model_id or settings.engine,
        "input": settings.test_text,
        "speed": settings.test_speed,
        "response_format": "wav",
    }
    if selected_voice:
        payload["voice"] = selected_voice
    run(
        [
            "curl",
            "-sS",
            "-X",
            "POST",
            f"{base_url}/v1/audio/speech",
            "-H",
            "Content-Type: application/json",
            "-d",
            json.dumps(payload, ensure_ascii=False),
            "--output",
            str(output_path),
        ]
    )
    print(f"test wav: {output_path}")


def print_dry_run_summary(settings: Settings):
    selected_voice = resolve_selected_voice(settings)
    print("\n=== Dry Run ===")
    print("repo dir  :", settings.repo_dir)
    print("root dir  :", settings.root_dir)
    print("installer :", INSTALLERS[settings.engine].__module__)
    print("base url  :", f"http://127.0.0.1:{settings.app_port}/v1")
    print("public url:", "enabled" if settings.expose_public_url else "disabled")
    print("voice     :", selected_voice or "(default)")
    print("input     :", settings.test_text)
    print("speed     :", settings.test_speed)
    print("dry-run のため、依存導入・clone・サーバ起動は実行していません。")


def launch(settings: Settings):
    settings.ensure_directories()
    print(f"engine: {settings.engine}")
    if settings.dry_run:
        print_engine_voice_hints(settings)
        print_dry_run_summary(settings)
        return
    ensure_uv(sys.executable)
    kill_old_processes(settings.app_port, settings.piper_backend_port)
    print_engine_voice_hints(settings)

    state = INSTALLERS[settings.engine](settings)

    if not wait_http(f"http://127.0.0.1:{settings.app_port}/", timeout=180):
        tail_log(state["log_path"])
        if "backend_log_path" in state:
            tail_log(state["backend_log_path"])
        raise RuntimeError(f"{settings.engine} OpenAI wrapper did not become ready.")

    local_base_url = f"http://127.0.0.1:{settings.app_port}"
    print("\n=== Local Ready ===")
    print("Base URL :", local_base_url + "/v1")
    print("Speech   :", local_base_url + "/v1/audio/speech")
    print("Models   :", local_base_url + "/v1/models")
    print("Voices   :", local_base_url + "/v1/voices")

    pretty_print_json_url(local_base_url + "/", "Root")
    pretty_print_json_url(local_base_url + "/v1/models", "Models")
    pretty_print_json_url(local_base_url + "/v1/voices", "Voices")
    synth_test_wav(settings, local_base_url)

    public_url = None
    if settings.expose_public_url:
        public_url = launch_cloudflared(settings)

    print("\n=== Log Tail ===")
    tail_log(state["log_path"], lines=60)
    if "backend_log_path" in state:
        tail_log(state["backend_log_path"], lines=40)

    if public_url:
        print("\n=== Public Ready ===")
        print("Base URL :", public_url + "/v1")
        print("Speech   :", public_url + "/v1/audio/speech")
        print("\nTest curl:")
        print(
            "curl -X POST "
            + shlex.quote(public_url + "/v1/audio/speech")
            + " -H 'Content-Type: application/json' "
            + "-d "
            + shlex.quote(
                json.dumps(
                    {
                        "model": settings.openai_model_id or settings.engine,
                        "input": settings.test_text,
                        "speed": settings.test_speed,
                        "response_format": "wav",
                        **({"voice": resolve_selected_voice(settings)} if resolve_selected_voice(settings) else {}),
                    },
                    ensure_ascii=False,
                )
            )
            + " --output out.wav"
        )
    elif settings.expose_public_url:
        print("cloudflared のURL取得に失敗しました。ログを確認してください。")
