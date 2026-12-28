from .ace_music_v1_flash import install as install_ace_music_v1_flash
from .audio8_tts import install as install_audio8_tts
from .awa_tts import install as install_awa_tts
from .bark import install as install_bark
from .breeze_tts2 import install as install_breeze_tts2
from .chatterbox import install as install_chatterbox
from .chibi_tts import install as install_chibi_tts
from .chattts import install as install_chattts
from .cosyvoice2 import install as install_cosyvoice2
from .cosyvoice3 import install as install_cosyvoice3
from .csm import install as install_csm
from .dia import install as install_dia
from .dots_tts import install as install_dots_tts
from .drama3_japanese_v2 import install as install_drama3_japanese_v2
from .drama3_small import install as install_drama3_small
from .dramabox import install as install_dramabox
from .f5tts import install as install_f5tts
from .fish_speech import install as install_fish_speech
from .fireredtts2 import install as install_fireredtts2
from .gpt_sovits import install as install_gpt_sovits
from .higgs_audio import install as install_higgs_audio
from .higgs_v3 import install as install_higgs_v3
from .indextts2 import install as install_indextts2
from .indextts25 import install as install_indextts25
from .irodori import install as install_irodori
from .irodori_anime import install as install_irodori_anime
from .irodori_lite import install as install_irodori_lite
from .irodori_large import install as install_irodori_large
from .irodori_mf import install as install_irodori_mf
from .irodori_v5 import install as install_irodori_v5
from .irodori_v5_pdd import install as install_irodori_v5_pdd
from .kitten_tts import install as install_kitten_tts
from .kitten_tts2_mini import install as install_kitten_tts2_mini
from .kitten_tts2 import install as install_kitten_tts2
from .longtail_tts import install as install_longtail_tts
from .qwen3_tts import install as install_qwen3_tts
from .kokoro import install as install_kokoro
from .kokoro_onnx import install as install_kokoro_onnx
from .tsubu_tts import install as install_tsubu_tts
from .kome_tts import install as install_kome_tts
from .kyutai_tts import install as install_kyutai_tts
from .lfm2_audio_jp import install as install_lfm2_audio_jp
from .magpie_tts import install as install_magpie_tts
from .mame_tts import install as install_mame_tts
from .maskgct import install as install_maskgct
from .melo import install as install_melo
from .ming3_tts import install as install_ming3_tts
from .ming_omni_tts import install as install_ming_omni_tts
from .miotts import install as install_miotts
from .misotts import install as install_misotts
from .moss_tts_nano import install as install_moss_tts_nano
from .moss_tts_v1_5 import install as install_moss_tts_v1_5
from .moss_tts_local_v1_5 import install as install_moss_tts_local_v1_5
from .neutts_mini import install as install_neutts_mini
from .neutts import install as install_neutts
from .openvoice_v2 import install as install_openvoice_v2
from .omnivoice import install as install_omnivoice
from .orpheus import install as install_orpheus
from .outetts import install as install_outetts
from .piper import install as install_piper
from .piper_plus import install as install_piper_plus
from .pokka import install as install_pokka
from .pocket_tts import install as install_pocket_tts
from .phonon import install as install_phonon
from .sarashina_tts import install as install_sarashina_tts
from .scenema import install as install_scenema
from .sine_wave_tts import install as install_sine_wave_tts
from .spark_tts import install as install_spark_tts
from .speech_cpp import install as install_speech_cpp
from .style_bert import install as install_style_bert
from .styletts2 import install as install_styletts2
from .serifu_tts import install as install_serifu_tts
from .supertonic import install as install_supertonic
from .vibevoice import install as install_vibevoice
from .voxtream3 import install as install_voxtream3
from .voxcpm import install as install_voxcpm
from .tiny_tts import install as install_tiny_tts
from .tiny_voca import install as install_tiny_voca
from .voxtral import install as install_voxtral
from .vyvo_multilingual import install as install_vyvo_multilingual
from .zonos import install as install_zonos
from .zonos2 import install as install_zonos2
from .zonos3_mini import install as install_zonos3_mini
from .zerotts import install as install_zerotts


INSTALLERS = {
    "ACE-Music-V1-Flash": install_ace_music_v1_flash,
    "Audio8-TTS": install_audio8_tts,
    "awa-tts": install_awa_tts,
    "Bark": install_bark,
    "Breeze-TTS-2": install_breeze_tts2,
    "ChatTTS": install_chattts,
    "Chatterbox": install_chatterbox,
    "chibi-tts": install_chibi_tts,
    "CosyVoice2": install_cosyvoice2,
    "CosyVoice3": install_cosyvoice3,
    "CSM-1B": install_csm,
    "Dia": install_dia,
    "dots.tts": install_dots_tts,
    "Drama-3-Japanese-v2": install_drama3_japanese_v2,
    "drama3-small": install_drama3_small,
    "DramaBox": install_dramabox,
    "F5-TTS": install_f5tts,
    "Fish-Speech": install_fish_speech,
    "FireRedTTS2": install_fireredtts2,
    "GPT-SoVITS": install_gpt_sovits,
    "Higgs-Audio-v2": install_higgs_audio,
    "Higgs-Audio-v3": install_higgs_v3,
    "IndexTTS2": install_indextts2,
    "IndexTTS-2.5": install_indextts25,
    "Irodori-TTS": install_irodori,
    "Irodori-TTS-Anime": install_irodori_anime,
    "Irodori-TTS-Lite": install_irodori_lite,
    "Irodori-TTS-Large": install_irodori_large,
    "Irodori-TTS-MF": install_irodori_mf,
    "Irodori-TTS-v5": install_irodori_v5,
    "Irodori-TTS-v5-PDD": install_irodori_v5_pdd,
    "KittenTTS": install_kitten_tts,
    "KittenTTS-2-Mini": install_kitten_tts2_mini,
    "KittenTTS-2": install_kitten_tts2,
    "Kokoro": install_kokoro,
    "Kokoro-ONNX": install_kokoro_onnx,
    "tsubu-tts": install_tsubu_tts,
    "kome-tts": install_kome_tts,
    "Kyutai-TTS": install_kyutai_tts,
    "LFM2.5-Audio-JP": install_lfm2_audio_jp,
    "Magpie-TTS": install_magpie_tts,
    "mame-tts": install_mame_tts,
    "MaskGCT": install_maskgct,
    "MeloTTS": install_melo,
    "Ming-3.0-TTS": install_ming3_tts,
    "Ming-omni-TTS": install_ming_omni_tts,
    "MioTTS": install_miotts,
    "MisoTTS": install_misotts,
    "MOSS-TTS-Nano": install_moss_tts_nano,
    "MOSS-TTS-v1.5": install_moss_tts_v1_5,
    "MOSS-TTS-Local-v1.5": install_moss_tts_local_v1_5,
    "NeuTTS-Mini-1": install_neutts_mini,
    "NeuTTS": install_neutts,
    "OpenVoice-V2": install_openvoice_v2,
    "OmniVoice": install_omnivoice,
    "Orpheus-TTS": install_orpheus,
    "OuteTTS": install_outetts,
    "Style-Bert-VITS2": install_style_bert,
    "StyleTTS2": install_styletts2,
    "Serifu-TTS": install_serifu_tts,
    "Supertonic": install_supertonic,
    "Piper": install_piper,
    "Piper-Plus": install_piper_plus,
    "Pokka": install_pokka,
    "Pocket-TTS": install_pocket_tts,
    "Phonon": install_phonon,
    "LongTail-TTS": install_longtail_tts,
    "Qwen3-TTS": install_qwen3_tts,
    "Sarashina-TTS": install_sarashina_tts,
    "Scenema": install_scenema,
    "Sine-Wave-TTS": install_sine_wave_tts,
    "Spark-TTS": install_spark_tts,
    "speech.cpp": install_speech_cpp,
    "TinyTTS": install_tiny_tts,
    "tiny-voca": install_tiny_voca,
    "VibeVoice-Realtime": install_vibevoice,
    "VoXtream3": install_voxtream3,
    "VoxCPM2": install_voxcpm,
    "Voxtral-TTS": install_voxtral,
    "Vyvo-Multilingual": install_vyvo_multilingual,
    "ZeroTTS": install_zerotts,
    "Zonos": install_zonos,
    "ZONOS2": install_zonos2,
    "ZONOS3-Mini": install_zonos3_mini,
}
