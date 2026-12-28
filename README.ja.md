# local-tts-on-google-colab

![Logo](./images/logo.png)

[English](README.md) | **日本語**

Google Colab 上で選択したローカル TTS を一時的に OpenAI 互換 `/v1/audio/speech` として起動し、動作確認できるようにするためのサンプルです。

対象エンジン:

| エンジン | Colab 動作確認 | 言語 | 商用利用 |
|---|---|---|---|
| ACE-Music-V1-Flash | Colab L4 で動作確認済み（公開URL経由で確認。GPU 必須、VRAM 約15GB。**TTS ではなく音楽生成**で、`input` に曲の説明、`lyrics` に歌詞を書く。曲の長さは既定で60秒まで。T4 は未確認。**別契約なしで第三者に音楽生成サービスとして提供することは不可**） | 日本語・英語を含む30言語の歌、またはインストゥルメンタル | 条件付き（年間売上50万ドル超、または音楽生成をサービスとして提供する場合は別契約） |
| Audio8-TTS | Preview・Realistic Air ともに Colab L4 で動作確認済み（GPU、Realistic Air の VRAM は約 2.6 GB） | Preview は11言語、Realistic Air は23言語。いずれも日本語対応 | OK |
| Breeze-TTS-2 | L4 で動作確認済み（eager経路、約8.9GB VRAM、4モード検証済み） | 英語 / 中国語 | セルフホストでは不可 |
| Kokoro | 動作OK | 日本語 / 英語 / 中国語 他 | OK |
| Kokoro-ONNX | 動作OK | 日本語 / 英語 / 中国語 他 | OK |
| Irodori-TTS | L4 で動作確認済み（GPU 必須、デフォルトは v4.1-Small、v4-Small も選択可能） | 日本語 | OK |
| Irodori-TTS-Anime | L4 で動作確認済み（GPU 必須、v4.1 Anime） | 日本語 | OK |
| Irodori-TTS-Large | L4 で動作確認済み（3.29B、デフォルトは INT8 weight-only、4モード検証済み、使用VRAM約7.3GiB） | 日本語 | 条件付き（Gemma規約） |
| Irodori-TTS-Lite | 動作OK（GPU 必須、VRAM ~1GB、int4 量子化） | 日本語 | OK |
| Irodori-TTS-MF | L4 で動作確認済み（GPU 必須、通常 4 回の高速生成） | 日本語 | OK |
| Irodori-TTS-v5 | T4 で動作確認済み（GPU 必須、公式 v5-Small・約11.9億パラメータ、VRAM 約7.5GiB） | 日本語 | OK |
| Irodori-TTS-v5-PDD | T4 で動作確認済み（GPU 必須、DeNA による v5-Small の 4/2 ステップ蒸留版、VRAM 約7.4GiB） | 日本語 | OK |
| Piper | 動作OK | 英語（デフォルト）/ 多言語 | 既定は不可（既定音声が研究用途のみ） |
| Piper-Plus | 動作OK | 日本語 / 英語 / 中国語 他 6言語 | OK |
| LongTail-TTS | Colab L4 で動作確認済み（BF16 対応 GPU が必要、VRAM 約 4.6 GiB） | 日本語 | 不可 |
| Qwen3-TTS | 動作OK (GPU必須) | 日本語 / 英語 / 中国語 他 10言語 | OK |
| VoXtream3 | Colab L4 で動作確認済み（GPU 必須、VRAM 約 2.5 GiB） | 日本語を含む80言語 | 不可（重みは非商用限定） |
| VoxCPM2 | 動作OK (GPU必須) | 日本語 / 英語 / 中国語 他 30言語 | OK |
| MOSS-TTS-Nano | 動作（出力が約2秒で切れる） | 日本語 / 英語 / 中国語 他 20言語 | OK |
| MOSS-TTS-v1.5 | A100 で動作確認（L4 22GB は VRAM 不足：モデル+activation+音声トークナイザーで超過） | 日本語 / 英語 / 中国語 / 韓国語 他 31言語 | OK |
| MOSS-TTS-Local-v1.5 | L4 で動作確認（~4B MossTTSLocal、~12.4GB VRAM。8B 版が OOM する L4 でも動作） | 日本語 / 英語 / 中国語 / 韓国語 他 31言語 | OK |
| NeuTTS-Mini-1 | Colab 動作確認待ち | 日本語 / 英語 / フランス語 / ドイツ語 / スペイン語 / ポルトガル語 / イタリア語 / 韓国語 / 中国語 | 条件付き（生成音声も対象。年商100万米ドル以上は要確認） |
| NeuTTS | 動作OK (CPU可・voice cloning) | 英語 / スペイン語 / ドイツ語 / フランス語 | 条件付き（既定Airは可 / Nanoは年商$5M未満） |
| TinyTTS | 動作OK | 英語 | OK |
| awa-tts | Colab の CPU ランタイムで動作確認済み（GPU なし） | 日本語 | OK（Apache-2.0） |
| chibi-tts | Colab L4 環境で動作確認済み（CPU のみ、VRAM 0 GB） | 日本語 | OK |
| tsubu-tts | Colab の CPU ランタイムで動作確認済み（GPU なし） | 日本語 | 要確認（声のデータ単独のライセンス表記なし） |
| kome-tts | Colab L4 環境で動作確認済み（CPU のみ、VRAM 0 GB） | 日本語 | OK |
| mame-tts | Colab L4 環境で動作確認済み（CPU のみ、VRAM 0 GB） | 日本語 / 英語 | OK |
| tiny-voca | Colab L4 環境で動作確認済み（CPU のみ、VRAM 0 GB） | 英語 | OK |
| KittenTTS | 動作OK（CPU のみ・ONNX・15M〜80M params） | 英語 | OK |
| KittenTTS-2-Mini | Colab L4 環境で動作確認済み（CPU のみ、VRAM 0 GB） | 日本語を含む16言語 | OK（Apache-2.0） |
| KittenTTS-2 | L4 で動作確認（1.7B の音声言語モデル、約5.1GB VRAM、組み込み voice 115種、ボイスクローン対応） | 日本語・英語を含む16言語 | 条件付き（商用は登録が必要。年商または累計調達額が100万ドルを超えると失効） |
| Sine-Wave-TTS | 動作OK（CPU のみ・モデル重みなし・Node.js 20+） | 日本語の電子音声（言葉としては聞き取れない） | OK |
| Serifu-TTS | Colab L4 環境で動作確認済み（CPU のみ、VRAM 0 GB） | 日本語 | 条件付き（CC BY-SA 4.0、デコーダーは MIT） |
| Supertonic | 動作OK (CPU可・ONNX・~99M params) | 英語 / 日本語 / 韓国語 他 31言語 | OK |
| Voxtral-TTS | 動作OK (GPU必須・VRAM 16GB+) | 英語 / フランス語 / スペイン語 他 9言語 | 不可 |
| Sarashina-TTS | 動作OK (GPU必須・VRAM ~6GB) | 日本語 / 英語 | 不可 |
| F5-TTS | 動作OK (GPU必須) | 英語 / 中国語（日本語は別モデル） | 不可 |
| Chatterbox Multilingual V3 | 動作OK (GPU推奨・0.5B) | 日本語 / 英語 / 中国語 他 23言語 | OK |
| ZeroTTS | Colab で動作確認済み（CPU/ONNX、約900MB取得） | ベトナム語 | OK |
| Zonos | 動作OK (GPU必須・VRAM ~6GB) | 日本語 / 英語 / 中国語 / フランス語 / ドイツ語 | OK |
| ZONOS2 | 動作OK (L4検証済・sm_80+必須) | 41言語 (tier-1: 日本語 / 英語 / 中国語) | OK |
| ZONOS3-Mini | Colab L4 で動作確認済み（GPU、VRAM 約 2.9 GB） | 日本語を含む43言語 | OK |
| OuteTTS | 動作OK (CPU可) | 日本語 / 英語 / 中国語 他 多言語 | 条件付き（既定0.6Bは可 / 1Bは不可） |
| Dia | 動作OK (GPU推奨) | 英語（マルチスピーカー対話） | OK |
| Kyutai-TTS | 動作OK (GPU推奨) | 英語 / フランス語 | 条件付き（要クレジット） |
| Pokka | Colab L4 環境で動作確認済み（CPU のみ、VRAM 0 GB） | 日本語を含む25言語（Mini は15言語） | 条件付き（Mimi と話者の表示義務を確認） |
| Pocket-TTS | 動作OK (CPU可・~6x realtime) | 英語 / 仏 / 独 / 伊 / 葡 / 西 | 条件付き（要クレジット / 音声ごとに要確認） |
| Phonon | Colab L4 環境で動作確認済み（CPU のみ、VRAM 0 GB） | 英語 | OK |
| Orpheus-TTS | 動作不可（HF gated 重み・Llama 3.2 ライセンス同意 + `HF_TOKEN` 必須） | 英語（Llama-3.2-3B ベース、vLLM） | 条件付き（Llama Community License） |
| CosyVoice2 | 動作OK (GPU推奨・Python 3.10 venv) | 日本語 / 英語 / 中 / 韓 / 独 他 9言語 | OK |
| CosyVoice3 | 動作OK (GPU推奨・Python 3.10 venv) | 日本語 / 英語 / 中 / 韓 / 独 他 9言語 + 中国方言 | OK |
| Spark-TTS | 動作OK (GPU推奨) | 英語 / 中国語（重みは非商用） | 不可 |
| OpenVoice-V2 | 動作不可（Python 3.13 で `av==10` がビルドできない） | 日本語 / 英語 / 西 / 仏 / 中 / 韓 | OK |
| VibeVoice-Realtime | 動作OK (GPU必須・0.5B・単一話者) | 英語、実験的に日本語 / 独 / 仏 / 伊 / 韓 / 蘭 / 波 / 葡 / 西 | 不可（研究/R&D用途に限定） |
| OmniVoice | Colab L4動作確認済み（GPU推奨、CPU実行可だが低速、0.6B、VRAM約2.35GB） | 日本語 / 英語 / 中国語など600言語以上 | 不可 |
| FireRedTTS2 | Colab L4動作確認済み（CUDA GPU必須、1.5B、bf16、VRAM約8.8GB） | 日本語 / 英語 / 中国語 / 韓国語 / フランス語 / ドイツ語 / ロシア語 | 条件付き（ゼロショットクローンは学術用途のみ） |
| IndexTTS2 | Colab L4動作確認済み（GPU推奨、CPUは上流対応・未検証、fp16、VRAM約7.1GB） | 英語 / 中国語 | 不可 |
| IndexTTS-2.5 | Colab L4 で動作確認済み（GPU、VRAM 約 5.9 GB） | 日本語 / 英語 / 中国語 / スペイン語 / アラビア語 | 条件付き |
| Fish-Speech | 動作不可 | 日本語 / 英語 / 中国語 他 80言語以上 | OK |
| MeloTTS | 動作不可 | - | OK |
| Style-Bert-VITS2 | 動作不可 | - | 条件付き（コピーレフト: AGPL-3.0 / CC-BY-SA-4.0） |
| Bark | Colab 動作確認済み (GPU推奨・~12GB / small=8GB) | 英語 / 日本語 / 中国語 他 13言語 | OK |
| ChatTTS | Colab 動作確認済み (GPU推奨・**商用不可**) | 英語 / 中国語 | 不可 |
| CSM-1B | デフォルトで動作不可（`sesame/csm-1b` と `meta-llama/Llama-3.2-1B` の HF gated。両方のライセンス同意 + `HF_TOKEN` が必要） | 英語（Llama-3.2-1B ベース + Mimi codec） | OK |
| MisoTTS | A100 で動作・`HF_TOKEN` 不要（Llama 3.2 トークナイザは ungated な `unsloth/Llama-3.2-1B` ミラーから取得。8B の Sesame-CSM フォーク、~32GB F32 ckpt → GPU 上 bf16 ~16GB。T4/L4 は OOM 想定） | 英語中心（Llama 8B ベース + Mimi codec。その他言語は upstream 未記載） | OK |
| StyleTTS2 | Colab 動作確認済み (GPU推奨・Python 3.11 venv) | 英語 | 条件付き（要開示 / クローンは同意必須） |
| MaskGCT | Colab 動作確認済み (GPU必須・~10-12GB・**商用不可**) | 英語 / 中国語 | 不可 |
| GPT-SoVITS | Colab でエンジン起動確認済み（synthesis には参照音声必須・default speaker モード非対応・`--gpt-sovits-prompt-wav` と `--gpt-sovits-prompt-text` を指定） | 中 / 英 / 日 / 韓 / 粤 | OK |
| Higgs-Audio-v2 | デフォルトで動作不可（HF 上の checkpoint が未リリースの `boson_multimodal` / transformers 5.x を要求。エンジンは起動するが audio tokenizer ロード時に上流コードと config schema が一致せず推論失敗） | 英語 | 条件付き（>100k MAUは追加ライセンス） |
| Higgs-Audio-v3 | Colab L4 / A100 動作確認済み（GPU 必須、ロード時 ~19.9GB。T4 非対応、SGLang-Omni 経由で初回起動が遅い ~10-12 分、**非商用の重み — hosted API 不可**） | 100+ 言語（日本語含む） | 不可（重みが非商用） |
| dots.tts | Colab L4 動作確認済み（GPU 必須、bf16 常駐 ~5.4GB、出力 48 kHz。重みは ungated で `HF_TOKEN` 不要。ゼロショット cloning モデルのため `default` は話者がランダム、安定した声色は `clone` を使用） | 24 言語（日本語含む） | OK |
| LFM2.5-Audio-JP | Colab L4 動作確認済み（GPU 必須、VRAM 常駐 ~6.3GB。重みは ungated で `HF_TOKEN` 不要。内蔵の日本語ボイス1種のみ、cloning 非対応。出力 24 kHz） | 日本語 | 条件付き（年商上限あり） |
| Magpie-TTS | Colab L4 で動作確認済み（NVIDIA GPU 必須、VRAM 約 3.9 GB） | 日本語を含む12言語 | ライセンス条件の範囲で可 |
| Ming-3.0-TTS | Colab L4 で動作確認済み（BF16 対応 GPU が必要、VRAM 約 3.2 GiB） | 日本語 / 韓国語 / ドイツ語 / フランス語 / スペイン語 / 中国語 / 英語 | OK |
| Ming-omni-TTS | Colab A100 動作確認済み（**A100 40GB 必須** — 16.8B-A3B MoE、ロード時 ~35GB VRAM。40GB に収めるため `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` が必要で L4 24GB では動かない。重みは ungated で `HF_TOKEN` 不要。zero-shot cloning。出力 44.1 kHz） | 中国語 / 英語が中心（広東語などの方言制御あり） | OK |
| Drama-3-Japanese-v2 | Colab L4 で動作確認済み（PRQ2_G16、VRAM 約 15.7 GiB、初回起動 約12分） | 日本語 | 条件付き |
| drama3-small | Colab L4 動作確認済み（公開URL経由で確認。既定モデルと `--drama3-model japanese` の両方。GPU 必須、VRAM 常駐 約10GB。固定コミットの audio.cpp にモデル同梱のパッチを当てて**初回起動時に CUDA でビルド（約10分）**し、2回目以降はビルドを再利用。Fish Audio Drama 3 を枝刈り・IQ3_XXS 量子化した GGUF で約10.5GB。`default` は話者がランダムで数秒の無音が入ることがあるため、声をそろえるなら `clone` を使用。**Fish Audio Community License のため、第三者向けの Hosted Service は不可**） | 日本語 / 英語 | 条件付き（非商用、または年商50万ドル未満） |
| DramaBox | Colab A100 動作確認済み（GPU 必須、VRAM ~24GB ピーク、**LTX-2 Community License — 非競合条項あり**） | 英語 | 条件付き（年商$10M以上は要商用ライセンス） |
| Scenema | **Colab A100（40GB VRAM）必須**。初回起動時に約 38GB ダウンロード。音声モデルは LTX-2.3 派生のため **LTX-2 Community License**（DramaBox と同じ）。Gemma 3 12B IT 利用（HF gated、`HF_TOKEN` 必須） | 英語中心の多言語 | 条件付き（年商$10M以上は要商用ライセンス / Gemma規約） |
| MioTTS | Colab L4 動作確認済み（GPU 必須、**VRAM 約4.6GB** 常駐 — LLM 約3.2GB + codec 約1.4GB。T4 16GB でも十分。LLM ベース — Qwen3-1.7B-Base GGUF をプリビルド llama-cpp-python CUDA wheel で host し MioCodec トークン[25Hz]を生成 → 44.1kHz。**実時間の約4倍速、RTF ≈ 0.25**。重みは ungated で `HF_TOKEN` 不要。プリセット音声 / ゼロショットクローン。**デフォルトプリセットは商用利用不可** — 商用時は自分の音声で clone） | 日本語 / 英語 | 既定は不可（自分の声でcloneすれば可） |
| Vyvo-Multilingual | Colab T4 動作確認済み（公開URL経由で end-to-end 確認。GPU 推奨、VRAM 約2-4GB。0.9B の Qwen3-0.6B backbone LLM-TTS で kyutai/mimi トークンを生成 → 24kHz。上流リポジトリ無し、transformers で in-process 実行。重みは ungated で `HF_TOKEN` 不要）。`--vyvo-hf-model` で3つの ungated checkpoint を選択: `Vyvo-Multilingual-v0.1`（EN/JA、Apache-2.0、日本語は品質限定的）、`Vyvo-Multilingual-EN-FT-v0.1`（英語専用FT、MIT）、`Vyvo-Multilingual-JA-FT-v0.1`（日本語専用FT、MIT。⚠️ 当方では正常な品質の日本語生成を確認できず。日本語には base checkpoint を推奨）。**ゼロショットクローン専用 — 内蔵スピーカー無し**: 各リクエストで `--vyvo-prompt-wav` + `--vyvo-prompt-text` が必須（未設定は 4xx）。コードは Apache-2.0、kyutai/mimi コーデックは CC-BY-4.0（帰属表示要） | 英語 / 日本語（base）、英語（EN-FT）、日本語（JA-FT） | 条件付き（codecに要クレジット） |
| speech.cpp | Colab L4 の Vulkan で動作確認済み（公開URL経由で確認。ビルド済みの C++ 実行ファイル1つで動き、Python・PyTorch・CUDA の導入は不要。GPU では NVIDIA の ICD 経由で Vulkan、使えなければ CPU。Qwen3-TTS 0.6B / 1.7B と Irodori-TTS v4.1 MF / Small の GGUF を選べる。**このエンジンの Irodori-TTS には SilentCipher の透かしが付きません**） | 日本語 / 英語 / 中国語など10言語（Qwen3-TTS）、日本語（Irodori-TTS） | OK |

> 上表の **商用利用** は、各エンジンの**既定モデル / 既定音声**での判定です。モデルサイズや音声を変えると判定が変わることがあります（例: `OuteTTS` の 1B、`MioTTS` のプリセット）。モデル単位の内訳は [ライセンス](#ライセンス) を参照してください。


`MeloTTS`、`Style-Bert-VITS2` は Colab の uv + venv 環境で依存解決に問題があり、現時点では動作しません。

`Fish-Speech` は VRAM 24GB 以上が必要で A100/L4 GPU を想定していますが、Colab 環境ではモデルロード時に OOM（メモリ不足）でランタイムがクラッシュするため、現時点では動作しません。

`VOICEVOX` は含めていません。

## AIエージェントを用いた Colab 接続方法について

このリポジトリではAIエージェントからの利用を想定して [.mcp.json](.mcp.json) を含めています。デフォルトでは [shinshin86/colab-mcp-go](https://github.com/shinshin86/colab-mcp-go) を使う設定です。

`colab-mcp-go` は [googlecolab/colab-mcp](https://github.com/googlecolab/colab-mcp) のローカルブリッジを Go で移植した非公式プロジェクトで、このリポジトリでは Codex や Claude Code などのエージェントから Colab を扱う用途を想定しています。  
（公式 Colab MCP の Codex 対応状況は変わる可能性がありますが、このリポジトリでは Codex でも扱いやすい選択肢として Go 版をデフォルトにしています）

ただし、このリポジトリ自体は特定の Colab 接続手段に依存していません。

公式 `colab-mcp` をはじめ、別の手段に置き換えることも可能です。その際は `.mcp.json` を書き換えてご利用ください。

## 使い方

### 最短手順 — WebUI コマンドジェネレーター

`#@param` フォームを手で触りたくない場合は、GitHub Pages の
**Colab セルジェネレーター**を使ってください:

👉 **<https://shinshin86.github.io/local-tts-on-google-colab/>**

エンジンを選択し、必要なオプションをフォームで設定（選んだエンジンに関係する
項目だけが表示されます）し、**Copy cell** を押します。
[Colab スクラッチパッド](https://colab.research.google.com/notebooks/empty.ipynb)
（ファイルは Drive に自動保存されない一時ノートブック）を開いて
貼り付け・実行するだけです。各エンジンの Colab 動作状況、対応言語、
ライセンス上の注意点も画面に表示されるので、起動前に確認できます。

WebUI は静的サイト (`docs/`) で、
[multi_tts_openai_colab.py](multi_tts_openai_colab.py) から
`tools/sync_webui.py` 経由で生成されます。生成されるセルは下の正準セルと
同じ `colab/bootstrap.py` を呼び出します。

### 手動セル（正準フォーム）

Colab では、以下のコードを 1 つのコードセルにそのまま貼り付けて実行するのを推奨します。

このセルは以下を自動で行います。

- 指定した `REPO_URL` / `REPO_REF` を clone / checkout
- `colab/bootstrap.py` を呼び出して選択した TTS を起動
- 必要なら `trycloudflare` の公開 URL も作成

`REPO_REF` には `main`、タグ、commit SHA を指定できます。再現性のため、常用時はタグか commit SHA を推奨します。

要点:

- まずは `ENGINE` と `REPO_REF` だけ触れば十分です
- 細かい engine 別パラメータは必要になったときだけ変更します
- 同内容のセルは [multi_tts_openai_colab.py](multi_tts_openai_colab.py) にあります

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

### Hugging Face のトークンが必要なエンジン

Orpheus-TTS、CSM-1B、Scenema は、利用条件への同意が必要なモデルをダウンロードします。MisoTTS も、公式のトークナイザーに切り替えた場合は同様です。これらのエンジンは環境変数 `HF_TOKEN` からトークンを読みます。Colab のシークレットに登録しただけでは、この環境変数は設定されません。

1. 各エンジンの説明にあるモデルページで、利用条件に同意します。
2. <https://huggingface.co/settings/tokens> で読み取り用のトークンを発行します。
3. Colab のシークレットに `HF_TOKEN` という名前で登録し、ノートブックからのアクセスを許可します。
4. 起動セルの前に、別のセルで次のコードを実行します。ランタイムを再起動したときは、もう一度実行してください。

```python
import os
from google.colab import userdata

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN").strip()
```

トークンの値はセルに直接書かないでください。この手順はコードを読んで確認したもので、これらのエンジンを使った Colab での動作は未検証です。NeuTTS-Mini-1 はシークレットを直接読むため、手順4は不要です。

### 実行後の確認

成功すると、以下が順に表示されます。

- ローカル URL
- `/v1/models`
- `/v1/voices`
- テスト WAV の出力先
- 必要なら `trycloudflare` の公開 URL

最初に確認するなら `Kokoro` を推奨します。

この実装は「1ランタイムで1エンジンずつ」の運用を前提にしています。別エンジンを試すときは、ランタイムを再起動してから再実行する想定です。

### 上級者向け

すでに clone 済みのリポジトリ上で直接起動したい場合は `colab/bootstrap.py` を呼べます。

```python
!python colab/bootstrap.py --engine Kokoro --expose-public-url
```

依存導入やサーバ起動を行わずに設定だけ確認したい場合は `--dry-run` を使います。

```python
!python colab/bootstrap.py --engine Kokoro --dry-run
```

### 試したサンプルを手元に保存して聞き直す

一度試したエンジンを、Colab を開き直さずに聞き直したい場合は、サンプルを手元に保存できます。保存はコマンドを自分で実行したときだけ行われます。

Colab のセルを実行して `trycloudflare` の URL が表示されている間に、手元のマシンで次を実行します。

```bash
python3 tools/fetch_samples.py --url https://xxxx.trycloudflare.com
```

- `tools/sample_texts.json` の固定セリフ(日本語5文・英語5文)を `/v1/audio/speech` に送り、返ってきた WAV を `samples/<engine>/<日時>_<voice>/` に保存します。`samples/` は git 管理外です。
- `--lang ja` / `--lang en` でセリフの言語を絞れます(既定は `all`)。片方の言語にしか対応していないエンジンで使ってください。
- `--voice clone` など `voice` の値はそのまま渡せます。`--instructions` を付けると、対応しているエンジンに OpenAI の `instructions` フィールドを送ります(Irodori-TTS の VoiceDesign の caption など)。`--engine` を省略するとサーバーの `GET /` の応答から読み取ります。`--note` に書いたメモは試聴画面に表示されます。
- このスクリプトは公開 URL に HTTP リクエストを送るだけで、エンジンは Colab 上で動きます。

聞くときは試聴用の画面を起動します(localhost のみで待ち受け、オフラインでも使えます)。

```bash
python3 tools/serve_samples.py --open   # http://127.0.0.1:8000
```

セリフを行、エンジンの実行を列にしたグリッドで再生できます。言語とエンジンで絞り込めて、既定ではエンジンと voice の組み合わせごとに最新の実行だけを表示します。

`clone` で生成したサンプルには参照音声の声が含まれます。また、非商用ライセンスの重みもあります。保存したサンプルは手元で聞くためだけに使い、再配布しないでください。

## OpenAI 互換の範囲

対応エンドポイント:

- `GET /`
- `GET /v1/models`
- `GET /v1/voices`
- `POST /v1/audio/speech`

互換対象の主な入力:

- `model`
- `input`
- `voice`
- `instructions`（Breeze-TTS-2のVoice Design / Direction）
- `speed`
- `response_format`

このサンプルは `wav` 固定です。`mp3` などへの変換は行っていません（ACE-Music-V1-Flash は上流のサービスがエンコードした `mp3` と `flac` も返せます）。

## エンジンごとの補足

### ACE-Music-V1-Flash

[ACE Music](https://acemusic.ai) v1 Flash（[コード](https://github.com/ACE-Music/ACE-Music-V1-Flash)、[重み](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)）は TTS ではなく、**文章から曲を作る音楽生成モデル**です。48kHz ステレオで、30言語の歌声入りの曲とインストゥルメンタルを生成できます。Qwen3.5-2B-Base から派生した 2B の言語モデルが曲の設計、ABC 記法の楽譜、音楽トークンを順に書き、DiT と音声デコーダーが音声に変換します。

`input` には読み上げる文ではなく、**曲の説明**（ジャンル、楽器、雰囲気、歌声、テンポ）を書きます。歌わせる言葉は、拡張フィールドの `lyrics` に入れます。起動時のスモークテストも `TEST_TEXT` を曲の説明として使うので、`Warm jazz piano, brushed drums` のような文に変えてください。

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

| フィールド | 説明 |
|---|---|
| `input` | 曲の説明（必須） |
| `lyrics` | `[Verse]` / `[Chorus]` などのタグを付けた歌詞。空ならインストゥルメンタル。既定値は `--ace-music-lyrics` |
| `duration` | 曲の長さ（秒）。既定は 30（`--ace-music-duration`）、上限は `--ace-music-max-duration`（60） |
| `seed` | 乱数シード。実際に使った値は `x-ace-music-seed` ヘッダーで返します |
| `abc` | 音声の前に ABC 譜を書くかどうか。上流と同じく既定でオン。オフ（`--no-ace-music-abc`）にすると生成が速くなります |
| `score` | 指定した ABC 譜に沿って生成します |
| `bpm`、`keyscale`、`timesignature` | テンポ、調（`"E major"`）、1小節の拍数を指定します |

`voice` は `default` だけで、歌声は `input` の説明で指定します。`speed` は 1.0 だけを受け付けます。`response_format` には `wav`（24bit、既定）、`flac`、`mp3` を指定できます。**公開 URL 経由では `mp3` をおすすめします。** 60秒の曲は WAV で 17MB、MP3 で 2.4MB になり、quick tunnel の転送は遅いことがあります（検証時は 40〜100KB/秒ほど）。

**楽譜の編集。** レスポンスヘッダーの `x-ace-music-song-id` が曲の ID です。`GET /v1/audio/scores/{song_id}` で ABC 譜をテキストとして取得し、編集したものを `score` に入れて送ると、その楽譜で曲を作り直せます。

**長さの上限。** L4 では曲の長さと同じくらいの生成時間がかかります（30秒の曲で36秒、60秒の曲で59〜73秒、120秒の曲で119秒）。譜面の長さは曲の長さに比例せず、10秒の曲で譜面に39秒かかった例もあります。生成時間をそろえたいときは `abc` をオフにしてください。Cloudflare は約100秒応答がないリクエストを切断するため、既定の上限を60秒にしています。`--ace-music-max-duration` を上げるのは、Colab ランタイムの中から呼び出す場合だけにしてください（モデル自体の上限は600秒）。

**セットアップ。** インストーラーは `acemusic` v0.1.1 をダウンロードして公開チェックサムと比較し、`setup`（vLLM と PyTorch の導入）と `download`（約 10GB）を実行します。モデルの読み込みとウォームアップは起動のたびに行います。L4 では新しいランタイムで4〜5分、2回目以降の起動で約80秒かかります。`--ace-music-precision auto` では、上流のプログラムが GPU メモリに応じて言語モデルの精度を選びます（L4 では BF16）。

**Colab での検証（L4）。**
- 新しいランタイムで正規のセルを実行し、約7分で公開 URL が立ち上がりました。再起動では約4分でした。VRAM は約15GB です。
- 公開 `trycloudflare` URL 経由では、30秒の曲（日本語ボーカル、譜面なしのインスト）に37〜45秒、60秒のインストに86秒かかりました。MP3 のダウンロードを含む時間です。出力は 48kHz ステレオでした。
- ボーカル入りの2曲を faster-whisper（small）で書き起こすと、1曲で末尾の助詞が1つ抜けた以外は歌詞と一致しました。
- 返ってきた譜面の `Q:1/4=129` を `Q:1/4=90` に書き換えて `score` で送ると、推定テンポが 129 BPM から 89 BPM に変わりました。
- `clone`、`speed` 1.3、`response_format` の `opus`、`duration` 61、空の `input` は HTTP 400 を返しました。
- 未確認: T4 などほかの GPU、BF16 以外の精度、このラッパー経由での `flac` 出力と `bpm` / `keyscale` / `timesignature` の指定。

**ライセンス。** コードは Apache-2.0 です。重みには [ACE Music v1 Flash Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE) が適用されます。これはオープンソースライセンスではありません。
- 商用利用できます。年間売上が50万米ドルを超えた場合は、ライセンサーへの通知と別契約が必要です。
- **音楽生成を主な目的とするサービス（API、Web サイト、ホスティングなど）として他者に提供するには、売上に関係なく別の書面契約が必要です。** 無償・非収益の研究やデモは例外ですが、本番サービスや API として見せないことが条件です。`trycloudflare` の URL は自分だけで使ってください。
- このモデルを使った製品やサービスを他者に提供するときは、https://acemusic.ai へリンクした「ACE Music」の表示が必要です。
- 実在の歌手やアーティストを同意なく模倣すること、モデルや出力を他の AI モデルの学習に使うことは禁止されています。

### Audio8-TTS

Audio8-TTS は、2種類の 0.6B DualAR モデルを共通の Transformers API で動かします。どちらにも 44.1 kHz のニューラルコーデックが含まれます。初期設定の [Audio8 TTS Preview 0.6B](https://huggingface.co/Audio8/Audio8-TTS-Preview-0.6b) は、日本語、英語、中国語、広東語、韓国語など11言語に対応します。[Audio8-TTS-Realistic-Air](https://huggingface.co/Edge0/Audio8-TTS-Realistic-Air) は、Preview の11言語を含む23言語に対応します。

Realistic Air を使うには、エンジンに `Audio8-TTS` を選び、Colab フォームまたは WebUI のモデル欄（`AUDIO8_HF_MODEL`）に `Edge0/Audio8-TTS-Realistic-Air` を入力します。CLI では `--audio8-hf-model Edge0/Audio8-TTS-Realistic-Air` を指定します。Preview では、開発元が1回の入力を150文字以内に収めることを推奨しています。

OpenAI互換ラッパーでは、参照音声なしの`voice="default"`と、ゼロショットVoice cloningの`voice="clone"`を提供します。cloneは`AUDIO8_PROMPT_WAV`と、その音声に一致する書き起こし`AUDIO8_PROMPT_TEXT`の両方を設定した場合だけ有効になり、未設定時は暗黙にdefaultへ切り替えずHTTP 400を返します。ColabではCUDA GPU + BF16を既定とし、CPU時はFP32を使用します。NVIDIA L4で既定構成を検証し、公開`trycloudflare`経由でHTTP 200と正常な44.1kHzモノラルWAVが返ること、`/v1/voices`に`default`が公開されることを確認しました。

Realistic Air の初回起動は Colab L4 で約76秒、稼働中の VRAM 使用量は約 2.6 GB でした。公開 `trycloudflare` URL から、日本語・英語・ベトナム語を `voice="default"` で合成し、参照 WAV と書き起こしを指定した `clone` でも 44.1 kHz WAV が返ることを確認しました。参照未設定の `clone` は HTTP 400 を返しました。起動ログでも Realistic Air の読み込みを確認しました。Preview との速度・音質比較と T4 での動作は未検証です。

コードと重みはいずれもApache-2.0です。必要に応じて上流`NOTICE`の帰属表示を維持してください。Voice cloningには本人の同意を得て、必要な場面では合成音声であることを明示してください。

### Breeze-TTS-2

[Breeze TTS 2](https://github.com/breezeblue-ai/breeze-tts) は、通常TTS、自然言語で声を指定するVoice Design、参照音声によるVoice Clone、クローン音声の話し方を指示するVoice Directionを備えた英語・中国語対応モデルです。この実装では、ほかのローカルエンジンと同じ`voice`の扱いを維持しつつ、OpenAI Speech APIの任意フィールド`instructions`を追加しています。

| `voice` | `instructions` | Breezeのモード |
|---|---|---|
| `default` | 省略または空 | 通常TTS |
| `default` | 指定あり | Voice Design |
| `clone` | 省略または空 | Voice Clone |
| `clone` | 指定あり | Voice Direction |

`voice="clone"`は、`BREEZE_TTS2_PROMPT_WAV`と参照音声に一致する書き起こし`BREEZE_TTS2_PROMPT_TEXT`の両方を設定した場合だけ利用できます。`BREEZE_TTS2_DEFAULT_INSTRUCTIONS`で起動時の既定指示を設定でき、リクエストで明示的に空の`instructions`を渡すと無効化できます。Breeze固有の任意JSONフィールド`seed`と`cfg_scale`にも対応します。現在はWAV出力と`speed=1.0`だけに対応し、速度は`instructions`内で指示します。笑い、咳、ため息など、上流モデルが対応するイベント表現も上流の記法に従って合成テキストへ含められます。

インストーラーは上流の推論コードと既定モデル`BreezeBlue/Breeze-TTS-2`のリビジョンを固定し、上流のeager attentionサーバーを使用します。eager経路のVRAM使用量は約7.7GBで、上流は12GB以上のNVIDIA GPUを推奨しています。より高速な最適化経路はVRAM要件が大きいため、この実装では有効化していません。

ColabのNVIDIA L4で、公開`trycloudflare` URLまで含めて動作を確認しました。通常TTS、Voice Design、Voice Clone、Voice Directionの4モードすべてがHTTP 200となり、24kHz mono PCM16のWAVを返しました。推論後のGPUメモリ使用量は約8.9GBでした。CloneとDirectionでは、今回生成した音声を参照音声として使い、その合成に用いた文章を正確な書き起こしとして指定しました。

**ライセンス上の注意:** 上流ソースコードはApache-2.0ですが、公開モデル重み、派生物、セルフホストで生成した音声には**BreezeBlue Research and Non-Commercial License v1.1**が適用されます。公開重みやセルフホスト出力を商用利用するには別途許諾が必要です。有料のBreezeBlueホストサービスで生成した出力には、ホストサービス側の別条件が適用されます。Voice cloningには話者本人の同意を得た音声だけを使用してください。

### Kokoro

[hexgrad/kokoro](https://github.com/hexgrad/kokoro) を使った日本語・英語・中国語対応の軽量 TTS です。デフォルト voice は日本語の `jf_alpha` で、フォームから 9 種類の voice を選べます。

### Kokoro-ONNX

NVIDIA が Kokoro-82M を ONNX 化したモデル（[nvidia/kokoro-82M-onnx-opt](https://huggingface.co/nvidia/kokoro-82M-onnx-opt)）を、PyTorch ではなく `onnxruntime` で実行するエンジンです。モデル同梱の `voices.bin` から 53 種類すべての preset voice を公開し、Kokoro と同じ 9 言語（米/英英語・スペイン語・フランス語・ヒンディー語・イタリア語・日本語・ブラジルポルトガル語・中国語）に対応します。言語は voice 名の接頭辞（`a`/`b`=英語, `e`=西語, `f`=仏語, `h`=ヒンディー, `i`=伊語, `j`=日本語, `p`=ポルトガル語, `z`=中国語）から自動判定します。

音素化には Kokoro 公式の G2P である [misaki](https://github.com/hexgrad/misaki) を使用します（日本語=`ja`、中国語=`zh`、英語=`en`+espeak-ng フォールバック、スペイン/フランス/ヒンディー/イタリア/ポルトガル=espeak-ng）。NVIDIA は本モデルを Windows/ONNXRuntime-EP 向けの独自フォニマイザ資産付きで配布しているため、本ラッパーは ONNX グラフ（`tokens` / `style` / `speed` → `audio`）を直接駆動し、音素は misaki から供給することで Colab(Linux) で動く形にしています。

`KOKORO_ONNX_PROVIDER` で実行プロバイダを選べます。`auto`（デフォルト）と `cuda` は GPU 優先・CPU フォールバック、`cpu` は CPU 強制です。82M と軽量なため GPU でも CPU でも快適に動作します。デフォルト voice は日本語の `jf_alpha` で、全 voice は `/v1/voices` で確認できます。Voice cloning は非対応（preset のみ）です。PyTorch 版の `Kokoro` とは別エンジンなので、両方を個別に選択できます。

### Irodori-TTS

[Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS) を使った日本語 TTS です。デフォルトは約 766M パラメータの `Aratako/Irodori-TTS-v4.1-Small` です。v4-Small の Duration Predictor だけを置き換えて再学習した互換アップデートで、自動的な音声尺の推定を改善し、尺の過大推定による生成エラーを減らしています。従来の v4-Small と、公開済みの v3 / v2 / v1 も引き続き選択できます。出力は高音質な 48kHz です。`IRODORI_PROMPT_WAV` に参照音声を設定して `voice="clone"` を選ぶと、その話者に近い声を生成できます。参照音声の書き起こしは不要です。参照音声を使わない場合は、`voice="default"` で従来どおりテキストだけから生成します。

バージョンごとの差はラッパー側で自動処理します:

- **Duration Predictor**: リポジトリ名から推測せず、チェックポイントのメタデータを参照します。これにより v4.1 / v4 / v3 は出力長を自動推定し、従来の固定長チェックポイントは 30 秒枠を維持します。
- **SilentCipher ウォーターマーク統合**: v4.1 / v4 / v3 は上流の `InferenceRuntime` 内で [SilentCipher](https://github.com/sony/silentcipher) を初期化します。SilentCipher の重みが利用できる場合、生成音声にはウォーターマークが入ります。**ウォーターマークを除去しないでください**（モデルリリースの一部です）。

v4.1-Small は、v4-Small の VoiceDesign caption、スタイルを指定できる Voice cloning、合計最大 120 秒の参照音声への対応を引き継いでいます。このラッパーでは、OpenAI Speech API の任意フィールド `instructions` を Irodori の caption に渡します。`default` で instructions なしなら通常TTS、ありならVoice Design、`clone` で instructions なしならVoice Clone、ありなら声質を保ったスタイル指定になります。参照 WAV を設定した場合だけ `/v1/voices` に `clone` を表示します。設定せずに `clone` を要求した場合は、標準音声へ自動で切り替えず HTTP 400 を返します。FP32 チェックポイントは約 3 GB のため GPU 利用を推奨します。v4.1-Small のデフォルト構成は NVIDIA L4 の Colab ランタイムでエンドツーエンド検証済みです。インストールと起動が完了し、OpenAI 互換 `/v1/audio/speech` がローカルおよび公開 `trycloudflare` 経由で正常な 48 kHz モノラル WAV を返すことを確認しました。従来の v4-Small も引き続き選択でき、以前の検証では上流ランタイムを直接使用した caption-only の VoiceDesign も確認しています。

### Irodori-TTS-Anime

[`phasefield-audio/Irodori-TTS-v4.1-Anime`](https://huggingface.co/phasefield-audio/Irodori-TTS-v4.1-Anime) を使用する独立エンジンです。`Aratako/Irodori-TTS-v4.1-Small` をアニメ調の音声データで追加学習したモデルですが、配布元は第三者の `phasefield-audio` であり、Aratako公式リリースではありません。そのため、公式 `Irodori-TTS` のチェックポイント選択肢とは分離しています。推論には上流のIrodori-TTSランタイムと `Aratako/Semantic-DACVAE-Japanese-32dim` コーデックを再利用します。

OpenAI互換ラッパーが提供するのはtext-only・参照音声なしの推論で、`voice="default"` のみを受け付けます。caption条件付け、参照音声によるVoice cloning、emojiによる演技制御は公開していません。またモデルカードには、学習データのアノテーションを独自に行ったため、上流ランタイムを直接使用した場合でもcaptionやemojiの挙動がベースモデルと異なる可能性があると記載されています。

フル精度チェックポイントは約3.06GBです。本ColabラッパーではGPU必須です。デフォルト構成は NVIDIA L4 の Colab ランタイムでエンドツーエンド検証済みです。インストールと起動が完了し、ローカルおよび公開`trycloudflare`経由のリクエストが正常な48 kHzモノラルWAVを返すこと、未対応voiceが想定どおりHTTP 400を返すことを確認しました。上流コード、モデル重み、コーデックはいずれもMITです。元モデルと同じ、無断のなりすましや誤解を招くディープフェイクを禁止する倫理制限を引き継ぎ、生成音声には上流のSilentCipherウォーターマーク処理を維持します。

### Irodori-TTS-Large

公式の [`Aratako/Irodori-TTS-v4-Large`](https://huggingface.co/Aratako/Irodori-TTS-v4-Large) を使う独立エンジンです。v4の構成を約7.66億から32.9億パラメータへ拡大し、テキストとcaptionのエンコーダーにT5Gemma 2を採用しています。通常の日本語TTS、文章によるVoice Design、参照音声からのVoice Clone、クローンした声へのスタイル指定、絵文字による演技制御に対応します。参照音声は合計120秒まで使用でき、書き起こしは不要です。

OpenAI互換APIでは、Breeze-TTS-2と同じ `voice` と `instructions` の組み合わせを使います。`default` でinstructionsなしなら通常TTS、ありならVoice Design、`clone` でinstructionsなしならVoice Clone、ありなら声質を保ったスタイル指定になります。`speed` は0.25から4.0まで受け付け、Irodoriのduration scaleへ反転して渡します。出力は48kHzで、上流のSilentCipherウォーターマーク処理を維持します。

デフォルトのINT8構成は、NVIDIA L4のColabランタイムから公開`trycloudflare`エンドポイントまで通して検証しました。通常TTS、Voice Design、Voice Clone、クローンした声へのスタイル指定は、いずれもHTTP 200で正常な48kHzモノラルWAVを返しました。通信時間を含む所要時間は順に10.52秒、18.85秒、11.30秒、11.52秒で、生成後のGPUメモリ使用量は約7.3GiBでした。Voice CloneにはVoice Designで作った架空のアニメ風音声を使い、実在する人物の声は使用していません。

デフォルトは公式量子化版 [`Aratako/Irodori-TTS-v4-Large-Quantized`](https://huggingface.co/Aratako/Irodori-TTS-v4-Large-Quantized) の `int8-weight-only` です。チェックポイントは約3.66GiBで、演算にはBF16を使います。INT4、FP8、約12.25GiBのフル版も選択できます。コードとDACVAEコーデックはMITです。モデル重みには、T5Gemma 2由来の共有エンコーダーを含むためGemma利用規約が適用されます。商用利用は禁止されていませんが、再配布やHosted Serviceとして提供する場合はGemma規約に従う必要があります。モデルカードでは、本人の同意がない声の模倣、なりすまし、誤解を招く合成音声も禁止されています。

### Irodori-TTS-MF

公式の [`Aratako/Irodori-TTS-v4.1-Small-MF`](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-MF) を使用する独立エンジンです。v4.1-Small をもとに、通常 4 回の処理で音声を生成できるようにした高速版です。`IRODORI_MF_PROMPT_WAV` に参照音声を設定して `voice="clone"` を選ぶと、その話者に近い声を生成できます。参照音声の書き起こしは不要です。参照音声を使わない `voice="default"` も引き続き利用できます。参照音声を設定した場合だけ `/v1/voices` に `clone` を表示します。任意の `instructions` はcaptionとして渡し、Voice Designまたはクローンした声へのスタイル指定に使います。

コード、モデル重み、既定のDACVAEコーデックはいずれもMITです。SilentCipherウォーターマークと、無断のなりすまし・誤解を招くディープフェイクを禁止する上流の倫理制限を維持します。NVIDIA L4で既定構成を検証し、公開`trycloudflare`経由でHTTP 200と正常な48kHzモノラルWAVが返ることを確認しました。

### Irodori-TTS-v5

公式の [`Aratako/Irodori-TTS-v5-Small`](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)（約11.9億パラメータ、48kHz）を使う独立エンジンです。v5 では条件の与え方が変わりました。v4 の caption は **Voice caption**（誰が話すか: 年齢・性別・音域・声質）と **Style caption**（どう話すか）の2つに分かれ、絵文字による演技制御は **テキスト内のタグ** に置き換わりました。1回の生成で最大60秒まで出力できます。上流の報告では、読みの正確さとクローンの類似度が v4.1-Small・v4-Large を上回っています。

上流の `main` は v5 のチェックポイントしか読み込めなくなりました。このため本エンジンは [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS) の v5 リリースコミットに固定しています。v4.1 以前を使うエンジン（`Irodori-TTS`、`Irodori-TTS-MF`、`Irodori-TTS-Anime`、`Irodori-TTS-Lite`）は上流の `v4` タグに固定しています。

OpenAI 形式のリクエストとの対応:

- `voice="default"`: 参照音声なし。Voice caption（起動時の `IRODORI_V5_VOICE_CAPTION`、または OpenAI 仕様外のリクエストフィールド `voice_caption`）があれば、その説明から声を作ります（Voice Design）。なければ声は固定されず、毎回変わります。caption を指定しても話者は1人に固まりません。気に入った声を使い続けたい場合は、その出力を保存して clone の参照音声にしてください。
- `voice="clone"`: `IRODORI_V5_PROMPT_WAV` の声をクローンします。書き起こしは不要で、上流はノイズの少ない30秒程度の音声を推奨しています。Voice caption とは併用できません（HTTP 400）。
- `instructions`: Style caption として渡します（省略時は `IRODORI_V5_DEFAULT_INSTRUCTIONS`。`""` を送ると既定値を使いません）。
- `input` 内のタグ: `[calm, measured narration]`、`[soft sigh]`、`[brief pause]` のような英語の自由記述タグと、`<soft>` `<whisper>` `<slow>` `<fast>` `<forceful>` `<emphasis>` `<stress>` の範囲タグが使えます。上流によると、タグのないテキストは平板な読みになりやすいそうです。詳しくは上流の [推論ガイド](https://github.com/Aratako/Irodori-TTS/blob/main/docs/inference.md) を参照してください。
- `speed`（0.25〜4.0）は duration scale の逆数に変換します。`seed`（OpenAI 仕様外）を指定すると同じ結果を再現できます。

guidance scale は上流の既定値（text 3、参照 5、Voice 3、Style 5、タグ 5）、サンプリングは40ステップ（`IRODORI_V5_NUM_STEPS`）です。FP32 チェックポイントは約4.75GBです。省メモリ用の torchao 量子化版が [`Aratako/Irodori-TTS-v5-Small-Quantized`](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-Quantized) で公開されています（例: `Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only`）が、このラッパーでは未検証です。出力には上流ランタイムが SilentCipher ウォーターマークを適用し、ラッパー側で無効化はしません。コード・重み・既定コーデックはいずれも MIT です。モデルカードは、本人の同意がない声の模倣、ディープフェイク、誤情報への利用を禁じています。

既定設定は Colab の Tesla T4 ランタイムで、公開 `trycloudflare` URL 経由で確認しました。通常 TTS、タグ入りテキスト、Style caption 付き Voice Design、`speed=1.5`（5.24秒 → 3.48秒）、Voice Clone、Style caption 付き Clone はいずれも HTTP 200 で有効な 48kHz モノラル WAV を返しました。Whisper の書き起こしは入力テキストと一致し、タグは読み上げられていません。clone 未設定時の `clone`、未知の voice、`clone` と `voice_caption` の併用は HTTP 400 を返しました。モデル読み込み後のリクエストは約4〜10秒、GPU メモリ使用量は約7.5GiB でした。クローンの参照音声には Voice Design で作ったオリジナルの合成音声を使い、実在の人物の声は使っていません。

### Irodori-TTS-v5-PDD

DeNA が公開した Irodori-TTS v5-Small の少ステップ版です。[`dena-ai/Irodori-TTS-v5-Small-PDD-4step`](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-4step)（既定）と [`dena-ai/Irodori-TTS-v5-Small-PDD-2step`](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step) を使えます。[Parallel Decoding Distillation](https://arxiv.org/abs/2607.26004)（PDD）で蒸留したのは DiT だけで、テキスト・caption のエンコーダ、Duration Predictor、コーデックは v5-Small のままです。classifier-free guidance も重みに蒸留されているため、1ステップあたりの DiT 評価は1回です。配布元の計測（RTX 6000 Ada）では、40ステップの元モデルに比べて TTS 全体の処理時間が 4ステップ版で 3.8〜5.6倍、2ステップ版で 4.5〜7.4倍短くなります。読み誤り率は元モデルとほぼ同じ（対象漢字の CER 4.57% / 4.70%、元モデル 4.53%）で、話者類似度はわずかに下がります。詳細は [DeNA のエンジニアリングブログ](https://engineering.dena.com/blog/2026/12/irodori-tts-pdd-distillation/) を参照してください。

上流のランタイムには PDD 用のサンプラーがないため、このエンジンはモデルカードの手順に従います。[Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS) をモデルカードの動作確認リビジョン（`671c62b`）に固定し、DiT のクラスをステップごとに速度 head を持つ出力層のものに、Euler サンプラーを PDD サンプラーに差し替えます。ステップ数はチェックポイントから読み取ります（4 または 2）。`num_steps` と guidance scale は使いません。

OpenAI リクエストの対応は `Irodori-TTS-v5` と同じです（`voice="default"` と任意の Voice caption、`IRODORI_V5_PDD_PROMPT_WAV` を使う `voice="clone"`、Style caption としての `instructions`、`input` 内のタグ、`speed`、`seed`）。`GET /v1/pdd` で、読み込んだチェックポイント、ステップ数、decoder を確認できます。

`IRODORI_V5_PDD_DECODER` を指定すると、コーデックの decoder を DeNA の [蒸留 decoder](https://huggingface.co/dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder) に差し替えます（[解説記事](https://engineering.dena.com/blog/2026/12/irodori-decoder-distill/)）。

- `none`（既定）: 元の Semantic-DACVAE decoder
- `w768-48k`: 1,910万パラメータ。計算量は元の decoder の約1/4で、UTMOS は元と同等
- `w384-48k`: 620万パラメータ。計算量は約1/16で、UTMOS は約0.07低い

ランタイムの出力が 48kHz 固定のため、24kHz 版は選べません。蒸留 decoder の学習と評価には Irodori-TTS v4.1-Small の潜在表現だけが使われており、v5 との組み合わせは配布元で評価されていません。使う前に出力を聴いて確認してください。decoder の差し替えによる短縮は少ステップのモデルほど大きく、配布元の計測では 4ステップのモデルで TTS 全体が 30〜41% 短くなる一方、40ステップの元モデルでは 4〜6% にとどまります。

蒸留 decoder を使う場合も、上流ランタイムはデコード後に SilentCipher ウォーターマークを適用し、ラッパー側では無効化しません。コード、PDD 重み、コーデック、蒸留 decoder はいずれも MIT です（コーデックは Apache-2.0 の `facebook/dacvae-watermarked` が元になっています）。モデルカードは、本人の同意がない声の模倣、ディープフェイク、誤情報への利用を禁じています。

Colab の Tesla T4（FP32）で、`trycloudflare` の公開 URL 経由で動作を確認しました。下表のすべての構成で HTTP 200 と 48kHz モノラル WAV が返り、女性の声を指定した Voice caption による Voice Design、タグ付きの Style caption、`<whisper>` も動きました。参照音声なしの `voice="clone"` は HTTP 400 になります。Whisper による書き起こしは、どの構成でも入力文と一致しました。同じ Voice caption と seed で、5.7秒と15.5秒の発話を生成したときのサーバー側の処理時間（3回の中央値）は次のとおりです。

| 構成 | 5.7秒 | 15.5秒 |
|---|---|---|
| `Irodori-TTS-v5`（40ステップ、比較用） | 3.33秒 | 9.04秒 |
| PDD 4ステップ、`none` | 0.75秒 | 1.64秒 |
| PDD 4ステップ、`w768-48k` | 0.53秒 | 1.11秒 |
| PDD 4ステップ、`w384-48k` | 0.50秒 | 0.99秒 |
| PDD 2ステップ、`none` | 0.63秒 | 1.35秒 |
| PDD 2ステップ、`w384-48k` | 0.41秒 | 0.80秒 |

GPU メモリの使用量は約7.2〜7.5GiB でした。公開 URL 経由ではリクエスト時間の大半が WAV の転送で（この長さでそれぞれ約6秒と約14秒）、リモートから使う場合の構成間の差はこの表より小さくなります。

### Irodori-TTS-Lite

[kizuna-intelligence/Irodori-TTS-Lite](https://github.com/kizuna-intelligence/Irodori-TTS-Lite) を使った Irodori-TTS の int4 量子化推論ランタイムです。`irodori_tts.inference_runtime.InferenceRuntime.from_key` をモンキーパッチして、4-bit safetensors を Triton の `FusedInt4Linear` カーネルで直接読み込めるようにします。エンドツーエンドのピーク VRAM は約 1 GB（fp32 パスの ~2 GB から削減）で、音質はほぼ劣化しません。

利用可能な int4 チェックポイントは 2 種類:

- **`kizuna-intelligence/Irodori-TTS-Lite-int4`**（デフォルト）: voice-design int4（話者は重みに焼き込み、Duration Predictor なし）。ラッパー側で `pyopenjtalk` の音素数から `seconds` を導出します。
- **`kizuna-intelligence/Irodori-TTS-500M-v3-int4`**: v3 ベースの int4（Duration Predictor 付き）。利用するには `IRODORI_LITE_HF_CHECKPOINT=kizuna-intelligence/Irodori-TTS-500M-v3-int4` **かつ** `IRODORI_LITE_CHECKPOINT_FILE=model.safetensors` を指定してください。

Irodori-TTS-Lite は話者がチェックポイントに組み込まれているため、voice の切り替えには対応していません。DACVAE コーデックは `Aratako/Semantic-DACVAE-Japanese-32dim`（fp16）をデフォルトで使用します。`IRODORI_LITE_CODEC_INT4=1` を指定するとコーデックも int4 化され、デコード遅延が約 150 ms 増える代わりにピーク VRAM が約 500 MB 削減されます。

GPU 必須: int4 パスは Triton カーネルを使用するため、Linux + CUDA（= Colab GPU ランタイム）が必要です。

### Piper

[piper-tts](https://github.com/OHF-Voice/piper1-gpl) の内蔵 HTTP サーバーをバックエンドとして起動し、その前段に OpenAI 互換ラッパーを載せています。デフォルトは英語の `en_US-lessac-medium` です。依存が軽く、セットアップが安定しています。

### Piper-Plus

[ayutaz/piper-plus](https://github.com/ayutaz/piper-plus) をベースにした日本語対応の軽量 TTS です。元の Piper から日本語品質（OpenJTalk + プロソディ）と GPL フリー（MIT ライセンス）の方向で強化されています。GPU 不要で、CPU でも高速に動作します。デフォルトモデルは `tsukuyomi`（日本語女性）です。

### LongTail-TTS

[LongTail-TTS by Sakana AI](https://huggingface.co/SakanaAI/longtail-tts/blob/3b3882787e4ca1bf8ee3d2768d42c7f34fcd37b2/README.md) は、難読語や文語表現を含む日本語を読み上げる Qwen3-TTS 1.7B ベースのモデルです。内蔵話者は `ref_audio` のみで、`voice` の省略時と `default` でも同じ声を使います。参照音声の指定や音声クローンには対応していません。出力は 24 kHz のモノラル WAV（16 ビット PCM）、`speed` は 1.0 固定です。

**公開 URL は他人と共有しないでください。** [利用条件](https://huggingface.co/SakanaAI/longtail-tts/blob/3b3882787e4ca1bf8ee3d2768d42c7f34fcd37b2/LICENSE)（第 1.5(e) 項、第 4.2 項）では、第三者に API やウェブサービスなどで推論機能を提供することを、無料の場合も含めて禁止しています。外部から接続する必要がなければ `EXPOSE_PUBLIC_URL=False` にしてください。

- 重み、話者データ、派生モデル、生成音声を含む出力は非商用限定です。社内業務、商用化に向けた試作、後から収益化する動画などへの利用には、事前に Sakana AI との別途書面契約が必要です。非商用でも、他のモデルの開発や改良には使えません。
- 出力の公開・共有、モデルや派生モデルの再配布、研究結果の公表・発表時には「LongTail-TTS by Sakana AI」と明記してください。音声を他の人に提供する際は、AI が合成した音声であることも分かりやすく表示してください。非公開のブラインド評価や匿名査読の例外は第 5.3 項を参照してください。
- 特定の個人の声を再現した音声を公開する場合は、生成と公開の両方について、本人または正当な権限を持つ人から事前に許可を得てください。モデルの再配布には、同じライセンスの適用、全文と [NOTICE](https://huggingface.co/SakanaAI/longtail-tts/blob/3b3882787e4ca1bf8ee3d2768d42c7f34fcd37b2/NOTICE) などの同梱、変更内容の明示も必要です。

[Sakana AI の推論コード](https://github.com/SakanaAI/longtail-tts/blob/e64d128e071ade6980b260755713e7fcbeebb3e9/longtail_tts/inference.py) は vLLM-Omni を使います。このラッパーでは Python 3.12 と `qwen-tts==0.1.1` の CustomVoice を使い、全角数字をそのまま渡します。言語は `Auto`、非ストリーミングで、初期値は `LONGTAIL_TTS_SEED=42`、`LONGTAIL_TTS_MAX_NEW_TOKENS=2048`（1〜2048）です。BF16 対応の CUDA GPU が必要です。重みと音声トークナイザーのファイルは合計約 4.52 GB です。

Colab の L4 で、検証者だけが使う公開 `trycloudflare` URL 経由で確認しました。VRAM 使用量は約 4.6 GiB、起動は約94秒でした。24 kHz WAV が返り、生成には音声1秒あたり約2.5秒かかりました。難読語（躊躇い、懐）や全角数字を含む文でも、Whisper large-v3-turbo の書き起こしが読みどおりになりました。`clone`、参照音声の指定、1.0 以外の `speed` は HTTP 400 を返しました。

### Qwen3-TTS

[QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) を使った多言語高品質 TTS です。9 種類の話者を内蔵し、日本語を含む 10 言語に対応しています。GPU ランタイム（T4 以上）が必要です。デフォルトは 0.6B モデル（軽量）で、フォームから 1.7B モデルも選べます。Apache 2.0 ライセンスです。

### VoXtream3

[VoXtream3](https://huggingface.co/herimor/voxtream3/blob/85b52c66842b2b6547455be1c258a25d306b09b4/README.md) は日本語を含む80言語に対応しています。**非商用限定です。** Nikita Torgashov、Gustav Eje Henter、Gabriel Skantze による[重み](https://huggingface.co/herimor/voxtream3/blob/85b52c66842b2b6547455be1c258a25d306b09b4/README.md)には [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.ja)、[推論コード](https://github.com/herimor/voxtream/blob/5035127fae089522327a28834be59c49495d85fc/LICENSE-MIT)には MIT が適用されます。SesameAI の部品に関する Apache-2.0 の記載は[バージョン2.5未満](https://github.com/herimor/voxtream/blob/5035127fae089522327a28834be59c49495d85fc/README.md#license)が対象です。

- 合成には参照音声が必要です。`VOXTREAM3_DEFAULT_VOICE` で `ja-female`（既定）、`ja-male`、`clone` から選びます。`voice` を省略するか `default` にすると、この設定を使います。インストーラーは [herimor/voxtream3-prompts](https://huggingface.co/datasets/herimor/voxtream3-prompts/blob/4a5ec4e45db13c1f0c27c9b406fbe7f96dcc82e4/README.md) から日本語の録音2件を取得します。配布元が M. Ma ほかによる Google FLEURS-R の音声を24 kHz に変換し、音量を正規化したものです。このインストーラーでは配布版をそのまま使います（[出典と音声 ID](https://huggingface.co/datasets/herimor/voxtream3-prompts/blob/4a5ec4e45db13c1f0c27c9b406fbe7f96dcc82e4/metadata.jsonl)、[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ja)）。
- `clone` を使う場合は、使用許可のある WAV のローカルパスを起動時に `VOXTREAM3_PROMPT_WAV` に指定します。録音の言語は自由で、書き起こしは不要です。明瞭な音声を3〜15秒用意してください。モデルカードには上限20秒とありますが、[0.3.1 の設定](https://github.com/herimor/voxtream/blob/5035127fae089522327a28834be59c49495d85fc/configs/generator.json)では1秒以上の音声を受け付け、30秒を超えた部分を切り捨てます。未設定で `clone` を指定すると HTTP 400 を返し、既定の声が `clone` なら起動時に停止します。公開 URL を知っている人は登録した声を使えるため、公開が不要なら `EXPOSE_PUBLIC_URL=False` にしてください。
- [読み上げる言語](https://huggingface.co/herimor/voxtream3/blob/85b52c66842b2b6547455be1c258a25d306b09b4/config.json)は `VOXTREAM3_LANGUAGE` またはリクエストの `language` で指定します（既定は `ja`）。この API は音声をまとめて24 kHz モノラル WAV で返します。上流では毎秒の音節数で速さを指定するため、この API の `speed` は1.0固定です。
- Colab では GPU ランタイムを選んでください。Python 3.12、voxtream 0.3.1、PyTorch 2.8.0（CUDA 12.8）を使います。[公式の目安](https://github.com/herimor/voxtream/blob/5035127fae089522327a28834be59c49495d85fc/README.md)は VRAM 3 GB で、参照音声の補正を有効にするとさらに2 GB 必要です。ここでは補正と `torch.compile` を無効にしています。初回はモデルの取得や CUDA グラフの準備に時間がかかり、llama-cpp-python のビルドが発生する場合もあります。公式には具体的な待ち時間の記載がありません。上流の CPU 用 GGUF にはこの API では対応していません。
- 英語の発音処理用に `apt-get install espeak-ng libespeak-ng1` を実行します。一部の言語では `espeakng-loader` 同梱のライブラリを使い、日本語には `pyopenjtalk-plus` を使います。[eSpeak NG](https://github.com/espeak-ng/espeak-ng/blob/1.52.0/README.md#license-information) は GPL-3.0-or-later です。ライブラリは起動時に導入し、ctypes で読み込みます。実行環境をまとめて再配布する場合は GPL の条件を確認してください。

Colab の L4 で、公開 `trycloudflare` URL 経由で確認しました。VRAM 使用量は約 2.5 GiB、初回起動は約4分でした。`ja-female`、`ja-male`、`clone` から 24 kHz WAV が返り、3〜6秒の音声の生成は2〜4秒でした。日本語だけの文では、Whisper large-v3-turbo の書き起こしが同音異字を除いて入力文と一致しました。「Google Colab」を含む日本語文では、この名前と日本語の1語が別の語になりました。英語では文末の「Colab」だけが別の語になりました。日本語と英語以外は未検証です。

### VoxCPM2

[OpenBMB/VoxCPM](https://github.com/OpenBMB/VoxCPM) を使った高品質 TTS です。2B パラメータのモデルで、日本語を含む 30 言語に対応しており、言語を自動検出します。ゼロショット TTS、声デザイン（テキスト記述から声生成）、音声クローニングなどの機能を持ちます。GPU ランタイム（T4 以上、VRAM ~8GB）が必要です。ライセンス: Apache 2.0。

### MOSS-TTS-Nano

[OpenMOSS/MOSS-TTS-Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano) を使った軽量多言語 TTS です。わずか 0.1B（100M）パラメータで、日本語・英語・中国語を含む 20 言語に対応し、GPU 不要・CPU のみで動作します。デフォルトの Hugging Face モデルは `OpenMOSS-Team/MOSS-TTS-Nano-100M`。`continuation` モード（プロンプト音声なしの plain TTS）で起動します。出力は 48 kHz ステレオ。ライセンス: Apache-2.0。注意: 音声自体は正常に生成されますが、現状では入力テキストの長さに関わらず出力が先頭 2 秒程度で切れてしまいます。ラッパーは MOSS-TTS-Nano の `model.inference()` に生成を委譲しているだけなので、修正には上流 `inference()` API 側で生成長パラメータを露出させる必要がありそうです。

### MOSS-TTS-v1.5

[OpenMOSS/MOSS-TTS](https://github.com/OpenMOSS/MOSS-TTS) の 8B パラメータ LLM ベース多言語 TTS で、Hugging Face の `OpenMOSS-Team/MOSS-TTS-v1.5` を使用します。中国語、広東語、英語、アラビア語、チェコ語、デンマーク語、オランダ語、フィンランド語、フランス語、ドイツ語、ギリシャ語、ヘブライ語、ヒンディー語、ハンガリー語、イタリア語、**日本語**、韓国語、マケドニア語、マレー語、ペルシャ語、ポーランド語、ポルトガル語、ルーマニア語、ロシア語、スペイン語、スワヒリ語、スウェーデン語、タガログ語、タイ語、トルコ語、ベトナム語の **31 言語**に対応します。フォームの `MOSS_TTS_V1_5_LANGUAGE` で言語タグを明示できます。`MOSS_TTS_V1_5_PROMPT_WAV` に参照音声を指定して `voice="clone"` を選ぶことでゼロショット voice cloning も使えます。**Colab A100 が必須**です — bf16 重みは公称 16 GB ですが、transformers の `device_map=` 経由ロードで KV cache / attention buffer まで先取り確保される結果、音声トークナイザーを GPU に移す前で既に約 22 GB を占有し、L4 (22 GB) ではこの段階で OOM します（Colab A100 で end-to-end 確認済み、L4 で OOM 再現済み）。A100 では合成は 1 リクエストあたり約 4 秒（24 kHz mono）で完了します。インストーラは専用の Python 3.12 venv を作成し、上流の `[torch-runtime]` extra（`torch==2.9.1+cu128` / `transformers==5.0.0`）と `accelerate`（`device_map=` に必要）を導入します。`attn_implementation` のデフォルトは `sdpa` で、`flash_attention_2` に切り替える場合は別途 `flash-attn` のインストールが必要です。ライセンス: コード・重みとも **Apache 2.0**（商用利用 OK）。

### MOSS-TTS-Local-v1.5

[OpenMOSS/MOSS-TTS](https://github.com/OpenMOSS/MOSS-TTS) の ~4B パラメータ `MossTTSLocal` 系チェックポイントで、Hugging Face の `OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5` を使用します。OpenAI 互換ラッパーと **31 言語**（中国語、広東語、英語、アラビア語、チェコ語、デンマーク語、オランダ語、フィンランド語、フランス語、ドイツ語、ギリシャ語、ヘブライ語、ヒンディー語、ハンガリー語、イタリア語、**日本語**、韓国語、マケドニア語、マレー語、ペルシャ語、ポーランド語、ポルトガル語、ルーマニア語、ロシア語、スペイン語、スワヒリ語、スウェーデン語、タガログ語、タイ語、トルコ語、ベトナム語）、ゼロショット voice cloning は 8B の `MOSS-TTS-v1.5` と共通で、`MOSS_LOCAL_V1_5_LANGUAGE` フォームフィールドおよび `MOSS_LOCAL_V1_5_PROMPT_WAV` + `voice="clone"` で制御します。大きな違いはアーキテクチャとサイズで、8B の `MossTTSDelay` ではなく時間同期型の `MossTTSLocal`（RVQ depth transformer）を ~4B パラメータで採用し、MOSS-Audio-Tokenizer-v2 を介してネイティブ 48 kHz ステレオで出力します。8B 版のおよそ半分のサイズなので、Colab L4 の 22 GB VRAM に余裕を持って収まります — Colab L4 で end-to-end 確認済み（resident ~12.4 GB。8B 版が OOM する L4 でも動作。出力はネイティブ 48 kHz ステレオ WAV、1 文で約 6 秒）。インストーラは v1.5 と同じ構成で、専用の Python 3.12 venv に上流の `[torch-runtime]` extra（`torch==2.9.1+cu128` / `transformers==5.0.0`）と `accelerate`（`device_map=` に必要）を導入します。`attn_implementation` のデフォルトは `sdpa` で、`flash_attention_2` に切り替える場合は別途 `flash-attn` のインストールが必要です。ライセンス: コード・重みとも **Apache 2.0**（商用利用 OK）。

### NeuTTS-Mini-1

[NeuTTS Mini 1](https://huggingface.co/neuphonic/neutts-mini-1) は CPU で9言語を読み上げます。内蔵の22話者から選べます。日本語の既定は `haruka` で、`kenji` も使えます。

1. モデルページで利用条件に同意してアクセス権を取得します。同じアカウントの読み取り用トークンを Colab のシークレット `HF_TOKEN` に登録し、ノートブックからのアクセスを許可してください。環境変数 `HF_TOKEN` も使えます。セルに値を貼り付ける必要はありません。
2. `NEUTTS_MINI_LANGUAGE` で言語を選びます（`ja`、`en`、`fr`、`de`、`es`、`pt`、`it`、`ko`、`zh`）。リクエストの `language` でも変更できます。`voice` を省略するか `default` にすると `NEUTTS_MINI_DEFAULT_VOICE` を使います。この設定も `default` なら、その言語の先頭の話者を選びます。話者一覧は `GET /v1/voices` で確認できます。
3. `clone` を使う場合は録音の言語を選び、使用許可のある明瞭な音声のローカルパスを `NEUTTS_MINI_PROMPT_WAV` に、書き起こしを `NEUTTS_MINI_PROMPT_TEXT` に指定して起動します。上流の推奨は5〜8秒、上限は20秒です。公開 URL を知っている人は登録した声を使えるため、公開が不要なら `EXPOSE_PUBLIC_URL=False` にしてください。

Linux x86-64（AVX2）で Python 3.12、`neutts[watermark]` 2.0.1、CPU 版 PyTorch / torchaudio 2.10.0 を使います。日本語辞書（約107 MB）は起動時に用意し、音声エンコーダーはクローンを設定した場合だけ取得します。上流のオプションである Perth 透かしを有効にしています。出力は24 kHz モノラル WAV、`speed=1.0` 固定です。生成音声が30秒を超えると末尾が切れることがあるので、長文は分けてください。

公式の[NeuTTS Open License 1.1](https://github.com/neuphonic/neutts/blob/508ae30ef672c0c523365d1671fbbd29851ada4d/LICENSE) はコードと重みに適用されます。非商用・研究目的で利用できます。商用利用には生成音声の利用も含まれ、支配関係にある企業を含む事業体の年商が100万米ドル未満なら利用でき、超える場合は別契約が必要です。ちょうど100万米ドルの場合は第1条と第5条の表現が異なるため、Neuphonic に確認してください。公開条文にはホスティング固有の禁止や生成音声への一律の出典表示義務は見当たりません。商用サービスにも売上条件が適用されます。再配布時は第4条に従い、ライセンスを同梱し、変更したファイルにその旨を記し、該当する権利表示と NOTICE を残してください。アクセス制限のあるモデル同梱の LICENSE との一致は未確認です。利用前にモデルページでも条件を確認してください。

[第三者のライセンス](https://github.com/neuphonic/neutts/blob/508ae30ef672c0c523365d1671fbbd29851ada4d/THIRD_PARTY_NOTICES.md) も確認してください。音声エンコーダーは Apache-2.0、日本語辞書は BSD-3-Clause、内蔵音声のうち Google FLEURS の20件は CC BY 4.0（元の FLoRes テキストは CC BY-SA 4.0）、Common Voice の `amelia` と `oscar` は CC0 1.0 です。

### NeuTTS

[neuphonic/neutts](https://github.com/neuphonic/neutts) を使ったオンデバイス TTS です。**インスタント voice cloning** を採用しており、リクエストごとに参照音声の声色で合成します（プリセット話者という概念はありません）。upstream リポジトリに同梱されている 5 つの参照音声を OpenAI 互換 API の `voice` パラメータから指定できます:

| voice | 言語 | 性別 |
|---|---|---|
| `dave`     | 英語 | 男性 |
| `jo`       | 英語 | 女性 |
| `mateo`    | スペイン語 | 男性 |
| `greta`    | ドイツ語 | 女性 |
| `juliette` | フランス語 | 女性 |

デフォルト backbone は `neuphonic/neutts-air`（約 360M パラメータ、英語のみ、Apache 2.0）。他言語には Nano 系の言語別 backbone（`neuphonic/neutts-nano-french` / `-german` / `-spanish`、NeuTTS Open License 1.0）が用意されています。**参照音声の言語と backbone の言語は揃える必要があります** — 揃えないと不自然なアクセントや崩れた音声になります。ラッパーは初回利用時に参照音声を遅延エンコードしてメモリにキャッシュします。日本語は **非対応**。ライセンス: コードは Apache-2.0、モデル重みは backbone により異なります（下記参照）。独自の参照音声を追加することも技術的には可能ですが、必ず権利を持っている音声（本人の同意がある音声）でのみ行ってください。

### TinyTTS

[ecyht2/tiny-tts](https://github.com/ecyht2/tiny-tts) を使った超軽量の英語 TTS です。モデルはわずか 1.6M パラメータ（約 3.4MB）で、GPU 不要・CPU のみで 53 倍速のリアルタイム合成が可能です。音声は 44.1kHz で出力されます。voice の切り替え機能はありません。ライセンス: Apache 2.0。

### awa-tts

[awa-tts](https://github.com/sizumita/awa-tts/blob/af1a0b2173c25994cdaa5096a0d455ed5d60714e/README.md) は CPU で日本語を読み上げます。インストーラーは固定したコミットから `awa-g2p`（単体動作版）と `awa-tts` だけをビルドし、同じコミットでは実行ファイルを再利用します。最初に Clang、次に C++20 と `-Oz` に対応した g++ を試します。必要に応じて Colab に Clang とビルド用のツールを導入します。

- `AWA_TTS_VOICE_MODEL` で `awa-voice-2kb`（既定）と `awa-voice-2kb-s1` を選べます。`voice` は省略するか `default` を指定してください。ボイスクローンには対応していません。出力は24 kHz モノラル WAV、`speed=1.0` 固定です。
- `AWA_TTS_G2P_MODEL` で漢字の読みとアクセントを推定するモデルを選びます。`5kb`（既定）は1,050字、`6kb` は1,200字の漢字に対応します。公式 README によると、未知の文での精度はそれぞれ90.65%と92.00%です。評価基準の記載はありません。
- [読みの変換処理](https://github.com/sizumita/awa-tts/blob/af1a0b2173c25994cdaa5096a0d455ed5d60714e/src/awa_g2p.cpp)は半角・全角の英数字に対応します。英字はカタカナに変換し、先頭が0の複数桁の数字や13桁以上の数字は一桁ずつ読みます。空白や改行だけでは間が入らないことがあるため、区切りには句読点を使ってください。読み飛ばされる漢字は、かなで入力してください。
- [音声合成処理](https://github.com/sizumita/awa-tts/blob/af1a0b2173c25994cdaa5096a0d455ed5d60714e/src/awa_tts.cpp)は文全体の音声をメモリに保持します。この API ではメモリ使用量を抑えるため、1回の入力を500文字までとしています。英字の変換には128バイトの作業領域を使い、長い単語の末尾が切れることがあるため、半角・全角の英字は連続127文字までです。上限を超えた場合や、NUL 文字を含む場合、読みを取得できない場合は HTTP 400 を返します。

コードと同梱モデルのライセンスは [Apache-2.0](https://github.com/sizumita/awa-tts/blob/af1a0b2173c25994cdaa5096a0d455ed5d60714e/LICENSE) です。公式 README では kome-tts と chibi-tts に着想を得たと説明しています。学習に使った音声は明記されていません。

Colab の CPU ランタイム（GPU なし、g++ 13.3 でビルド）で、公開 `trycloudflare` URL 経由で確認しました。音声モデルと読みのモデルの全4通りで 24 kHz WAV が返りました。初回起動はビルドを含めて約17秒でした。ランタイム内での合成時間は音声1秒あたり約0.02秒ですが、応答時間の大半はトンネル経由の転送にかかります。約10秒の音声で約4.5秒、500文字の入力で34〜47秒でした。`clone`、1.0 以外の速度、WAV 以外の形式、文字数の超過は HTTP 400 を返しました。

音声の聞き取りやすさには限界があります。Whisper large-v3-turbo の書き起こしは、短いあいさつでは入力と一致し、日時を含む文でもほぼ一致しました。それ以外のテスト文では、かなだけの文も含めてすべてに聞き違いがありました。「Google Colab」も正しく書き起こされませんでした。

### chibi-tts

[chibi-tts](https://github.com/simulacra-inc/chibi-tts) は CPU で動く日本語の音声合成モデルです。chibi-yomi が読みとアクセントを決め、24 kHz のモノラル WAV（16 ビット PCM）で音声を返します。

起動時に `CHIBI_TTS_MODEL`（`--chibi-tts-model`）でモデルを選びます。最初は表の一番上のモデルを使います。リクエストで `voice` を省略するか `default` を指定すると、`CHIBI_TTS_DEFAULT_VOICE`（`--chibi-tts-default-voice`）の設定を使います。この設定も `default` なら、表の右端の話者が読み上げます。

| モデル | 指定できる voice | 初期設定の話者 |
|---|---|---|
| `simulacra-inc/chibi-tts` | `yamato`, `mio` | `yamato` |
| `tlano/chibi-tts-torano` | `torano` | `torano` |
| `pipolll/chibi-tts-shitora` | `yamato`, `mio`, `shitora` | `shitora` |
| `AILogDev/chibi-tts-ailog` | `あいろぐ` | `あいろぐ` |

`speed` は 0.25〜4.0 の範囲で指定できます。音声クローンには対応していません。`clone` や選択中のモデルにない話者をリクエストすると HTTP 400 を返します。

基本モデルの学習には Irodori-TTS v4.1-Small の合成音声を使っています。Irodori-TTS の公式実装は出力に SilentCipher の透かしを入れます。今回使う chibi-tts の推論コードには、透かしを追加する処理は見当たりませんでした。

Colab の L4 環境（CPU で実行）で、公開 `trycloudflare` URL 経由で確認しました。4つのモデルすべてで 24 kHz WAV が返りました。`chibi-tts-shitora` の `mio` 以外は、全話者を試しています。初回起動は約34秒、5〜6秒の音声の生成は2〜4秒でした。Whisper large-v3-turbo の書き起こしは、同音異字を除いて入力文と一致しました。`clone`、空の `voice`、範囲外の `speed`、`mp3` は HTTP 400 を返しました。

### tsubu-tts

[tsubu-tts](https://github.com/852wa/tsubu-tts/blob/aff8c6dca8f4094919c431901ad62fe468e97e73/README.md) は CPU で日本語を読み上げます。声はささやき声の1種類で、声のデータ `sasayaki.tsubu` は505バイトです。起動時に Node.js の常駐プロセスが声のデータと同梱の漢字読み取り用プログラムを読み込みます。

- `TSUBU_TTS_PITCH` で声の高さを−6〜＋6半音の範囲で調整できます（既定は0）。ただし、このささやき声はほとんどが息の音なので、値を変えても音はほぼ変わりません。`voice` は省略するか `default` を指定してください。ボイスクローンには対応していません。`speed` は0.6〜1.6、出力は24 kHz モノラル16ビット WAV です。
- 1件ずつ処理し、合成が終わるまで音声全体をメモリに保持するため、この API では1回の入力を500文字までに制限しています。文は「。」「！」「？」「!」「?」と改行で分け、読点は文中の間として扱います。1文が7,000フレーム（約75秒）に達すると HTTP 400 を返します。長い文は句点か改行で分けてください。
- 作者が手元の900文で試したところ、全文を正しく読めたのは約46%でした。誤読する箇所はひらがなで入力してください。この API では同梱の辞書を使います。

[プログラムのライセンス](https://github.com/852wa/tsubu-tts/blob/aff8c6dca8f4094919c431901ad62fe468e97e73/LICENSE)は Apache-2.0 です。公式 README に `sasayaki.tsubu` 単独のライセンス表記はありません。商用利用の前に声のデータの利用条件を確認してください。再配布時は [NOTICE.txt](https://github.com/852wa/tsubu-tts/blob/aff8c6dca8f4094919c431901ad62fe468e97e73/NOTICE.txt) を保持してください。これによると、awa-tts の漢字読み取り用プログラムと辞書はそのまま使い、かなの処理は JavaScript に移植して改変しています。音素の種類とアクセント処理は chibi-tts に倣っています。学習用の音声は VoxCPM2 で生成され、VoxCPM2 本体は含まれていません。

Colab の CPU ランタイム（2コア、GPU なし、Node.js 22）で、公開 `trycloudflare` URL 経由で確認しました。漢字、かな、英字混じり、数字、改行を含む入力のほか、`speed` の0.6と1.6、高さの−6と＋6でも 24 kHz WAV が返りました。起動は約16秒でした。約10秒の音声の合成は、ランタイム内で約1.3秒、トンネル経由で約5秒でした。500文字の入力では74秒の音声ができ、トンネル経由で約37秒かかりました。Node.js のプロセスを強制終了しても、次のリクエストで復旧しました。`clone`、範囲外の速度、WAV 以外の形式、文字数の超過は HTTP 400 を返しました。

音声の聞き取りやすさには限界があります。Whisper large-v3-turbo の書き起こしが正しかったのは短い2文の入力1件だけで、それ以外のテスト文では、かなだけの文も含めてすべてに聞き違いがありました。`speed=1.6` では、元の文が分からない書き起こしになりました。

### kome-tts

[kome-tts](https://github.com/satoru-net/kome-tts/blob/244108d8cb5993b39b908f722d8a200032b3c92a/README.md) は、日本語の音声合成エンジンの試作版です。Colab では OS の辞書に依存しない[辞書内蔵版](https://github.com/satoru-net/kome-tts/blob/244108d8cb5993b39b908f722d8a200032b3c92a/standalone/README.md)を使い、mame-yomi が漢字の読みとアクセントを決めます。Node.js 20.12 以降と WebAssembly SIMD が必要です。CPU で合成し、24 kHz のモノラル WAV（16 ビット PCM）を返します。

話者は mio ひとりです。`voice` で音響モデルのサイズを選びます。辞書内蔵版に付属する最小モデルに加え、同じリポジトリの残り2サイズも使えます。

- `mio`（58.9 KB、初期設定）
- `mio-30k`（30.4 KB）
- `mio-min`（15.8 KB）

`voice` を省略するか `default` を指定すると、`KOME_TTS_DEFAULT_VOICE`（`--kome-tts-default-voice`）の設定を使います。`speed` は 0.25〜4.0 の範囲で指定できます。音声クローンには対応していません。

開発元によると、辞書内蔵版の評価結果は JSUT 1,000 文で読みの文正解率が 79.6%、アクセント一致率が 80.8% です。開発元が動作を確認したのは macOS の Node.js 26 と Chrome です。

Colab の L4 環境（CPU で実行、Linux、Node.js 22）で、公開 `trycloudflare` URL 経由で確認しました。3サイズすべてと `speed=1.5` で 24 kHz WAV が返りました。起動は約14秒、約6秒の音声の生成は3秒前後でした。Whisper large-v3-turbo の書き起こしは、同音異字を除いて入力文と一致しました。Node.js のワーカーを強制終了しても、次のリクエストで復旧しました。`clone` は HTTP 400 を返しました。

### mame-tts

[mame-tts](https://github.com/shunmoridev/mame-tts/blob/f44c29d238e4d8ee122990a276c34e3d9fbbbfb8/README.md) は日本語と英語に対応した音声合成エンジンです。chibi-tts から派生した非公式の音響モデルを使います。Node.js 20.12 以降の CPU 環境で動き、24 kHz のモノラル WAV（16 ビット PCM）を返します。

言語は文ごとに判定します。英語だけの文は英語で発音し、日本語の文に含まれる英単語はカタカナで読みます。

`voice` には `yamato`、`mio`、`heart`、`michael` を指定できます。`heart` と `michael` は、Kokoro-82M の `af_heart` と `am_michael` で合成した英語音声に由来します。この2話者も日本語を読めますが、[学習データ](https://github.com/shunmoridev/mame-tts/blob/f44c29d238e4d8ee122990a276c34e3d9fbbbfb8/docs/DATA.md)に日本語音声は含まれていません。

`voice` を省略するか `default` を指定すると、`MAME_TTS_DEFAULT_VOICE`（`--mame-tts-default-voice`、初期値は `yamato`）の設定を使います。`speed` は 0.25〜4.0 の範囲で指定できます。音声クローンには対応していません。

開発元は JSUT コーパスの 1,000 文で日本語の読みを評価しました。長音の表記をそろえてから比較した結果、mame-yomi の読みが文全体で正解と一致した割合は 79.6% でした。

Colab の L4 環境（CPU で実行、Node.js 22）で、公開 `trycloudflare` URL 経由で確認しました。4話者とも日本語と英語で 24 kHz WAV が返りました。起動は約13秒、4〜6秒の音声の生成は2〜3秒でした。Whisper large-v3-turbo の書き起こしは、日本語では同音異字を除いて入力文と一致しました。英語では、3話者で文末の「Colab」だけが別の語になりました。`clone` は HTTP 400 を返しました。

### tiny-voca

[tiny-voca](https://huggingface.co/n4ze3m/tiny-voca) は、450万パラメータの米国英語向けモデルです。公式の PyTorch CPU 推論と、テキストを音素に変換する dizione を使います。長い入力は文ごとに分けて合成し、24 kHz のモノラル PCM WAV を返します。

`voice` に `F2` または `M2` を指定します。省略時や `default` の場合は、`TINY_VOCA_DEFAULT_VOICE` または `--tiny-voca-default-voice` の設定（初期値は F2）を使います。公開モデルの話者はこの2種類で、音声クローンには対応していません。リクエストの `speed` は 0.25〜4.0 を指定できます。Colab の動作確認用 `TEST_TEXT` には英語の文を入力してください。

Colab では初回起動に約22秒かかりました。実行には CPU を使い、GPU プロセスはありませんでした。公開 `trycloudflare` URL から、既定の F2 と `speed=1.3` を指定した M2 で英語の 24 kHz WAV が返ることを確認しました。`clone` は HTTP 400 を返しました。

### KittenTTS

[KittenML/KittenTTS](https://github.com/KittenML/KittenTTS) v0.8 は、ONNX Runtime により完全に CPU で動く軽量な英語 TTS です。選択できる公式チェックポイントは 15M〜80M パラメータ（約 25〜80MB）で、`HF_TOKEN` は不要、24kHz WAV を出力します。KittenTTS は API が変更される可能性のある Developer preview のため、本ラッパーは上流 v0.8.1 wheel に固定しています。

OpenAI 互換の `voice` パラメータでは、内蔵 8 プリセット（`Bella`, `Jasper`, `Luna`, `Bruno`, `Rosie`, `Hugo`, `Kiki`, `Leo`）を選択できます。`default` は `--kitten-tts-default-voice`（既定 `Jasper`）へ割り当てられ、`speed` は上流の合成速度へ渡されます。既定チェックポイントは `KittenML/kitten-tts-mini-0.8` で、Micro、Nano FP32、Nano INT8 も選べます。上流は INT8 チェックポイントについて一部利用者から問題が報告されている旨を注記しています。対応言語は英語のみ。コードと選択可能な公式 v0.8 重みはすべて Apache 2.0 です。

### KittenTTS-2-Mini

[KittenTTS-2-Mini](https://huggingface.co/KittenML/kitten-tts-2-mini/blob/8e89ae2a718ee4bb893c67d67657e520e6112faf/README.md) は CPU で動く8,200万パラメータのモデルで、16言語に対応しています。日本語の話者は `Yuki`（既定）、`Sakura`、`Haruka`、`Aoi`、`Haruto` の5人です。Mini で使えるのは内蔵話者のみです。17億パラメータの KittenTTS-2 とは実行環境と設定を分けています。

- `KITTEN_TTS2_MINI_WEIGHTS` で `int8`（既定）と `int4` を選べます。公式の記載では ONNX ファイルのサイズはそれぞれ82.7 MB と47.5 MB です。話者データや依存パッケージは別途必要です。どちらも CPU 版 ONNX Runtime で合成します。英語の発音処理用に CPU 版 PyTorch を導入し、日本語の読みには `kittenml[ja]` 0.9.9 の依存パッケージである Misaki と UniDic Lite を使います。
- `voice` を省略するか `default` にすると、`KITTEN_TTS2_MINI_DEFAULT_VOICE` を使います。[話者と言語の組み合わせ](https://huggingface.co/KittenML/kitten-tts-2-mini/blob/8e89ae2a718ee4bb893c67d67657e520e6112faf/config.json)は118通りです。`GET /v1/voices` は同名の話者をまとめ、73種類の名前とそれぞれの対応言語を返します。通常は話者名で言語が決まります。例えば複数の言語を話せる `Eleanor` は、`language` に `de` を指定するとドイツ語、省略すると英語で読み上げます。
- 出力は24 kHz モノラル WAV です。この API では `speed` を0.5〜2.0の範囲で指定できます。`clone`、参照音声、話者が対応していない言語を指定すると HTTP 400 を返します。

[コード](https://github.com/KittenML/KittenTTS/blob/7dbd28f8d5183a2c1657675977813c91fb6d2c0c/LICENSE)と[重み・話者データ・同梱の発音変換用ファイル](https://huggingface.co/KittenML/kitten-tts-2-mini/blob/8e89ae2a718ee4bb893c67d67657e520e6112faf/README.md#license)のライセンスは Apache-2.0 です。

Colab の L4 環境（CPU で実行）で、公開 `trycloudflare` URL 経由で確認しました。`int8` は日本語の5話者すべて、`int4` は `Yuki` と `Haruto`、英語は両方とも `Eleanor` で試しました。初回起動は約99秒でした。約4秒の日本語音声の生成は3〜5秒、最初の英語リクエストは約17秒かかりました。`speed=1.0` で日本語だけの文を読ませると、Whisper large-v3-turbo の書き起こしは同音異字を除いて入力文と一致しました。日本語文中の「Google Colab」は正しく聞き取れず、`speed=1.5` では一部の単語が別の語になりました。ほかの言語は未検証です。

### KittenTTS-2

[KittenML/kitten-tts-2](https://huggingface.co/KittenML/kitten-tts-2) は 1.7B の音声言語モデルです。S3 コーデックのトークンを出力し、Chatterbox-Turbo の s3gen デコーダ（`ResembleAI/chatterbox-turbo`、MIT）が 24kHz の音声に変換します。組み込み voice は16言語で115種あり、そのうち4種が日本語です。5〜30秒の参照音声から声をクローンすることもできます。本ラッパーは `kittenml==0.9.7`（Apache 2.0）をインストールし、モデルのリポジトリを固定リビジョンで取得します。ダウンロードするのは選んだ重みとデコーダに必要なファイルだけで、同じリポジトリにある llama.cpp 用のファイルは取得しません。英語専用の v0.8 ONNX モデルを動かす `KittenTTS` とは別のエンジンです。

Colab の L4 で、trycloudflare の URL 経由で動作を確認しました。サーバーの VRAM 使用量は約5.1GBです。43文字の日本語（音声で約8秒）の生成に11〜13秒かかりました。日本語 voice 4種の出力を Whisper large-v3-turbo で書き起こすと、どれも入力どおりの文になりました。`clone` は `--kitten-tts2-prompt-text` の有無どちらでも動きます。書き起こしを渡さない場合、最初の `clone` リクエストは Whisper large-v3 のダウンロードを含めて約37秒かかり、VRAM は約9.4GBまで増えます。

- **`voice`**: `default` は `--kitten-tts2-default-voice` に対応します。本ラッパーの既定は `JapaneseAnimeHeroine` で、上流の既定は `Bruno` です。`/v1/voices` に出てくる名前はすべて指定でき、たとえば `JapaneseGrandma`、`JapaneseSalarymanApology`、`JapaneseTrainConductor`、`Bruno`、`Claire` が使えます。`clone` は `--kitten-tts2-prompt-wav` の音声を使い、参照音声が設定されていなければ 400 を返します。
- **参照音声の書き起こし**: `--kitten-tts2-prompt-text` で渡してください。空のままだと、最初の `clone` リクエストのときに上流が Whisper large-v3 で書き起こすため、大きな追加ダウンロードが発生します。
- **テキストの正規化**: 上流の正規化は英語向けで、モデルカードは英語以外では無効にするよう勧めています。本ラッパーは、入力が ASCII 文字だけのときにだけ正規化します。`"normalize": true` または `false` を送ると上書きできます。
- **リクエストのフィールド**: OpenAI のフィールドに加えて、`preset`（`stable` / `expressive`）、`seed`、`normalize` を受け付けます。`speed` は 1.0 以外だと 400 を返し、出力は WAV のみです。
- **重みとデコーダ**: `--kitten-tts2-weights` で言語モデルの形式を選びます。`packed`（954MB、劣化なし、既定）、`emb4`（469MB、埋め込みのみ非可逆）、`full`（3.5GB、bf16）の3つです。`--kitten-tts2-decoder student_w4` にすると 39MB の量子化デコーダを使い、音質と引き換えにサイズを抑えます。
- **ウォーターマーク**: 上流の `kittenml` は音声にウォーターマークを入れません。依存関係に `resemble-perth` がありますが呼び出しておらず、Chatterbox からは s3gen デコーダだけを使っていて、Perth を入れる Chatterbox の生成処理は通りません。本ラッパーもウォーターマークの追加や除去はしていません。
- **ライセンス**: コードは Apache 2.0、重みは Stellon Labs Community License です。研究と非商用の利用は無料です。商用利用には Stellon Labs への登録が必要で、本人または関連会社の年商か累計調達額が100万ドルを超えた時点でライセンスが終了します。配布するときは、ライセンス本文と所定の通知文を添え、「Powered by KittenML」を表示する必要があります。出力を他のモデルの学習や蒸留に使うことは禁止されています。`speaker/` の埋め込みモデルは MIT です。

### Sine-Wave-TTS

[shinshin86/sine-wave-tts](https://github.com/shinshin86/sine-wave-tts) は、日本語テキストをロボット・マスコット・ゲームキャラクター向けの決定論的なサイン波ビープ音へ変換します。Kuromoji で日本語の読みとアクセントを解析し、44.1kHz・モノラル・16bit WAV を出力します。GPUとモデル重みは不要で、デフォルトでは上流の `v0.1.0` タグに固定します。

このエンジンは **人間の音声ではなく、言葉としては聞き取れない電子音声** です。OpenAI API の `voice` には、5話者（`default`, `chirpy`, `deep`, `robotic`, `songful`）と7感情（`neutral`, `joy`, `sad`, `angry`, `surprise`, `calm`, `fear`）を `speaker:emotion` 形式で指定します（例: `chirpy:joy`）。同じテキストと設定からは毎回同じ音が生成されます。

上流の Node.js サーバーが `/v1/audio/speech` を実装済みで、本プロジェクトでは共通ランチャー用のルートと `/v1/voices` を薄い互換ラッパーで追加します。WAVと44.1kHz・モノラル・16bitのraw PCMに対応します。ライセンスはMITで、モデル重みはありません。

### Serifu-TTS

[Serifu-TTS](https://huggingface.co/erlidev/serifu-tts/blob/543ccd5c647bf3d3bd1caba38d334b9536131ab6/README.md) は日本語専用の音声合成モデルです。CPU 版 ONNX Runtime で動作し、GPU は不要です。`SERIFU_TTS_DEFAULT_VOICE` で `Shiori`（栞、既定）、`Nagi`（凪）、`Koharu`（小春）、`Rin`（凛）、`Toya`（冬弥）、`Gen`（玄）から選べます。`voice` を省略するか `default` にすると、この設定を使います。

- `SERIFU_TTS_SEED` には0以上の整数を指定します（既定は0）。この API では `speed` を0.5〜2.0の範囲で指定できます。出力は24 kHz モノラル WAV です。ボイスクローンと感情指定には対応していません。
- [公式の参照コード](https://huggingface.co/erlidev/serifu-tts/blob/543ccd5c647bf3d3bd1caba38d334b9536131ab6/reference/serifu_voice.py) には単語の読みとアクセントを指定できる Python メソッド `word()` があります。この API は `sentence()` と `say()` を使い、文の読みとアクセントを自動で推定します。公式の説明では、未知の漢字や英字の読みを誤ったり、低い声で音がかすれたりすることがあります。「Colab」のように辞書にない英単語を含む文は、該当する語を示して HTTP 400 を返します。その語をカナで書いてください。空白と改行は上流のコードではエラーになるため、この API では読点に置き換えて読みます。
- 読みとアクセントの推定には **`haqumei==0.12.4`** が必要です。インストーラーでは Python 3.12、NumPy 2.3.5、ONNX Runtime 1.24.4、huggingface-hub 1.7.2 を使います。

Serifu TTS by erlidev, https://huggingface.co/erlidev/serifu-tts, CC BY-SA 4.0

インストーラーは上流のファイルを改変せずに取得します。[公式ライセンス](https://huggingface.co/erlidev/serifu-tts/blob/543ccd5c647bf3d3bd1caba38d334b9536131ab6/LICENSE)によると、参照コードや重みを含む上流リポジトリの全ファイルに、`models/decoder.onnx` を除き [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.ja) が適用されます。商用利用も可能です。出典と変更点を明示し、改変版を共有する場合は同じライセンスを適用してください。Aratako のデコーダーは MIT です。複製物や実質的な部分には著作権表示と許諾文を含めてください。生成音声すべてに出典表示や同一ライセンスでの共有が必要かどうかは、公式ライセンスとモデルカードに明記されていません。

Colab の L4 環境（CPU で実行）で、公開 `trycloudflare` URL 経由で確認しました。6話者すべてと `speed=1.5` で 24 kHz WAV が返りました。初回起動は約35秒、5〜6秒の音声の生成は2〜4秒でした。日付、時刻、小数、「GoogleのAPI」を含む文でも、Whisper large-v3-turbo の書き起こしは同音異字を除いて入力文と一致しました。`clone`、`emotion` の指定、未知の話者は HTTP 400 を返しました。

### Supertonic

Supertone Inc. の [supertone-inc/supertonic](https://github.com/supertone-inc/supertonic) を使った超軽量オンデバイス TTS です。`supertonic-3` モデル（約 99M params、ONNX アセット約 305MB）は英語・日本語・韓国語を含む 31 言語に対応し、未対応テキスト向けに `na` フォールバックも持ちます。ONNX Runtime で完全に CPU 動作（GPU 不要）。本ラッパーは初回リクエストでモデルをロードし、voice style はリクエスト間でキャッシュします。

`voice` パラメータは内蔵 10 プリセットを公開します:

| voice | 説明 |
|---|---|
| `M1` – `M5` | 男性プリセット（M1: 明るく前向き / M2: 落ち着いた低音 / M3: 信頼感のあるビジネス / M4: 柔らかく親しみやすい / M5: 暖かみのあるナレーション） |
| `F1` – `F5` | 女性プリセット（F1: 落ち着き / F2: 明るく若々しい / F3: アナウンサー調 / F4: 自信のあるビジネス / F5: 優しいウェルネス） |
| `default` | `--supertonic-default-voice` のエイリアス（既定は `M1`） |

公式 Python SDK は voice cloning に対応していません（クローン音声は Supertone の Voice Builder サービスで作成する想定）。`voice=clone` を指定すると明示的に 4xx を返します。

Supertonic-3 は合成時に言語ヒントが必要ですが、OpenAI 互換の `/v1/audio/speech` には `language` フィールドが無いため、本ラッパーは JSON body に拡張フィールド `language` を受け付けます。`language` が省略された場合は入力テキストのスクリプトから簡易判定（ひらがな・カタカナ・CJK → `ja`、ハングル → `ko`）し、それ以外は `--supertonic-default-lang`（既定 `en`）にフォールバックします。言語が分からないテキストは `"na"` を指定してください。

ライセンス: **コードは MIT**（https://github.com/supertone-inc/supertonic）、**重みは OpenRAIL-M**（https://huggingface.co/Supertone/supertonic-3）。商用利用 OK。なりすまし・ディープフェイク・誹謗中傷など、OpenRAIL-M の use-based ethical restrictions は適用されます（詳細はライセンス本文を参照）。

### Voxtral-TTS

[mistralai/Voxtral-4B-TTS-2603](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603) を使った多言語 TTS です。4B パラメータのモデルで、英語・フランス語・スペイン語・ドイツ語・イタリア語・ポルトガル語・オランダ語・アラビア語・ヒンディー語の 9 言語に対応しています。20 種類のプリセットボイスを内蔵し、wav / mp3 / flac / aac / opus など複数フォーマットに対応しています。バックエンドに vLLM + vllm-omni を使用します。GPU ランタイム（VRAM 16GB 以上）が必要です。Colab A100（VRAM 40GB）で動作確認済みですが、無料枠の T4（15GB）では VRAM 不足のため動作しない可能性があります。ライセンス: CC BY-NC 4.0（非商用のみ）。

### Sarashina-TTS

SB Intuitions の [sbintuitions/sarashina2.2-tts](https://huggingface.co/sbintuitions/sarashina2.2-tts) を使った日本語中心の TTS です。0.8B パラメータの LLM ベース TTS で、日本語（メイン）と英語に対応し、ゼロショット音声クローン機能を備えています。デフォルトの Hugging Face モデルは `sbintuitions/sarashina2.2-tts`。HuggingFace transformers バックエンドで VRAM ~6GB（Colab T4 で動作可能）、`--sarashina-use-vllm` を有効にすると vLLM バックエンドが使われ、より多くの VRAM を消費する代わりに高速になります。出力は 24kHz で、デフォルトでは SilentCipher の不可聴ウォーターマークが埋め込まれます — 上流モデル規約により除去・無効化は禁止されているのでそのまま利用してください。**ライセンス: Sarashina Model NonCommercial License Agreement（商用利用不可）。**

`voice` パラメータには次の値を指定できます。

| voice | 説明 |
|---|---|
| `default` | 参照音声なしの plain TTS（ゼロショットクローンなし） |
| `clone` | ゼロショット音声クローン。`--sarashina-prompt-wav` と `--sarashina-prompt-text` の両方を指定したときのみ有効。テキストは参照音声の書き起こしを正確に渡してください |

音声クローンを使う場合は、必ず権利を持っている音声（本人の同意がある音声）でのみ行ってください。

### F5-TTS

[SWivid/F5-TTS](https://github.com/SWivid/F5-TTS) を使ったゼロショット音声クローニング TTS です。参照音声の声質を模倣して音声を生成します。パッケージ同梱のデフォルト参照音声（英語女性）を使用します。日本語モデルを使う場合は `--f5tts-ckpt-file` / `--f5tts-vocab-file` でコミュニティ提供の日本語チェックポイントを指定してください。GPU ランタイム（T4 以上）が必要です。ライセンス: コード MIT / モデル CC-BY-NC。

### Chatterbox

この統合は Resemble AI の [Chatterbox Multilingual V3](https://github.com/resemble-ai/chatterbox)（0.5B、現行の汎用多言語チェックポイント）を既定にします。V3 は日本語・英語・中国語・フランス語・ドイツ語・スペイン語・韓国語など 23 言語への対応を維持しつつ、V2 より話者類似度・自然さ・安定性を高め、不要な継続や反復を低減しています。旧版との比較が必要な場合だけ `CHATTERBOX_T3_MODEL="v2"` を選択してください。V3 API は PyPI `0.1.7` より新しいため、インストーラは `master` 追従ではなく、確認済みの公式GitHubコミットへ固定します。

デフォルト言語は `ja`（日本語）。`--chatterbox-prompt-wav` を指定すると `clone` voice が有効になり、参照音声の声色で合成されます。GPU 推奨。Colab L4 での検証時は、1回の音声合成後に Chatterbox プロセスが 3,606 MiB を使用しました。実際の使用量はハードウェア、ソフトウェア構成、入力に依存します。生成音声には Resemble AI の不可聴 Perth ウォーターマークをそのまま保持します。ライセンスはコード・V3 重みとも MIT です。

`voice` パラメータには次の値を指定できます。

| voice | 説明 |
|---|---|
| `default` | 参照音声なしの plain TTS |
| `clone` | ゼロショット音声クローン。`--chatterbox-prompt-wav` を指定したときのみ有効 |

音声クローンを使う場合は、必ず権利を持っている音声（本人の同意がある音声）でのみ行ってください。

### ZeroTTS

[ZeroTTS](https://github.com/zeroweight-ai/ZeroTTS) はONNX Runtimeを使用し、CPUでのリアルタイム推論を想定した軽量なベトナム語TTSです。約900MBのFP32重みを取得し、48kHz音声を生成します。OpenAI互換ラッパーでは、同梱の話者latent presetを`voice`パラメータで選択できます。既定は`maichi`で、現在の一覧は`/v1/voices`から取得できます。

上流プロジェクトはzero-shotを掲げていますが、公開Pythonパッケージにはvoice encoderが含まれないため、参照音声から新しいvoiceを作成できません。同梱または別途入手したvoice packの読み込みだけに対応するため、この統合には意図的に`clone`を設けていません。ベトナム語向けであり、ベトナム語文中の英単語は扱えますが、一般的な英語TTSとしては未評価です。長い文章は短い発話へ分割してください。ColabのCPU/ONNXパスを検証し、公開`trycloudflare`経由でHTTP 200と正常な48kHzモノラルWAVが返ること、`/v1/voices`に同梱8presetが返ることを確認しました。

コードと重みはMITで、同梱のMOSS-Audio-Tokenizer-Nano decoderはApache-2.0です。なりすましや聞き手を欺く目的には使用せず、本物の音声と受け取られる可能性がある場面では合成音声であることを明示してください。

### Zonos

[Zyphra/Zonos](https://github.com/Zyphra/Zonos) を使った多言語 TTS です。英語・日本語・中国語・フランス語・ドイツ語に対応し、ゼロショット音声クローニングを備えています。デフォルトモデルは `Zyphra/Zonos-v0.1-transformer`（Apache 2.0）。音素化に `espeak-ng` を利用するため、インストーラが自動で `apt-get install espeak-ng` を実行します。デフォルト voice では upstream に同梱の `assets/exampleaudio.mp3` を参照音声として使用し、`--zonos-prompt-wav` を指定すると独自参照の `clone` voice が有効になります。GPU 必須（VRAM 6GB+、T4 動作可）。Hybrid backbone は Ampere 世代以降の GPU と `mamba-ssm` 依存を要求するため、ポータビリティのためデフォルトでは Transformer backbone を使用します。ライセンス: Apache 2.0（コードと重み）。

`voice` パラメータには次の値を指定できます。

| voice | 説明 |
|---|---|
| `default` | upstream に同梱の参照音声をそのまま使用 |
| `clone` | ゼロショット音声クローン。`--zonos-prompt-wav` を指定したときのみ有効 |

音声クローンを使う場合は、必ず権利を持っている音声（本人の同意がある音声）でのみ行ってください。

### ZONOS2

Zyphra の最新 TTS、[Zyphra/ZONOS2](https://github.com/Zyphra/Zonos2) です。Mixture-of-Experts バックボーンが、NeMo で正規化した UTF-8 バイト列と ECAPA-TDNN 話者埋め込みから DAC トークンを生成します（600万時間以上の多言語音声で学習）。3 つの tier で計 41 言語に対応し（tier-1: 英語・中国語・日本語）、高忠実度のゼロショット音声クローンを備えています。デフォルトモデルは `Zyphra/ZONOS2`。

インプロセスで動く Zonos v0.1 と異なり、ZONOS2 は [Mini-SGLang](https://github.com/sgl-project/mini-sglang) ベースの推論サーバのみを提供します。インストーラはリポジトリを clone し、`uv sync` でプロジェクト環境を構築したうえで `uv run python -m zonos2` を `--zonos2-backend-port`（既定 5003）でバックエンド起動します。薄い OpenAI 互換プロキシが `/v1/audio/speech` をバックエンドの `/tts/generate` に転送し、返ってくる 44.1kHz float32 PCM を WAV に変換します。

**GPU は compute capability sm_80+（L4 / A100）が必須です。** バックボーンが `flashinfer` / `sgl_kernel` / `cutlass` カーネルに依存するため、T4（sm_75）では動作しません。初回起動は遅く、`uv sync` での GPU カーネル取得に加え、初回生成時に重みがダウンロードされます。

`voice` パラメータには次の値を指定できます。

| voice | 説明 |
|---|---|
| `default` | 同梱の参照音声（`default_voices/<--zonos2-default-ref>`、例: `AmericanFemale.mp3`）を使用。クロスリンガルにクローンするため、`--zonos2-language ja` で日本語も話せます |
| `clone` | ゼロショット音声クローン。`--zonos2-prompt-wav` を指定したときのみ有効 |

`--zonos2-accurate-mode`（既定 ON）は声質再現を重視し、`--zonos2-no-accurate-mode` で表現力重視になります。`--zonos2-seed` に 0 以上を指定すると出力が再現可能になります。音声クローンを使う場合は、必ず権利を持っている音声（本人の同意がある音声）でのみ行ってください。ライセンス: コードは MIT（pyproject）、重みは Apache 2.0（HF モデルカード）。いずれも商用利用可。

### ZONOS3-Mini

Zyphra の ZONOS3-Mini は、日本語を含む43言語に対応します。公式の Transformers 版に、ZAC-1 デコーダと MECT-B2 話者エンコーダが含まれます。Colab では bfloat16 に対応する L4 を選んでください。初回起動時に約 2.4 GB のモデル重みをダウンロードします。 [モデルカードと対応言語コード](https://huggingface.co/Zyphra/ZONOS3-Mini-hf)

`/v1/audio/speech` は 44.1 kHz のモノラル PCM WAV を返します。`voice="default"` では同梱の Savannah を使います。声をクローンするには、使用許可のある参照音声を `--zonos3-mini-prompt-wav` で指定し、`voice="clone"` を送ります。話者エンコーダが使うのは音声の先頭60秒までです。参照音声の指定がなければ、`clone` のリクエストは HTTP 400 を返します。

`--zonos3-mini-language` はテキスト正規化に使う言語を指定します（初期値は `ja`）。発話速度は `--zonos3-mini-speaking-rate` に UTF-8 のバイト数/秒で指定します（0 は指定なし）。リクエストの `speed` は 1.0 のまま使います。`--zonos3-mini-speaker-cfg-scale` を 1 より大きくすると、話者の特徴が強く反映され、生成ステップごとに推論が1回増えます。

Colab L4 では初回起動に約71秒かかり、稼働中の VRAM 使用量は約 2.9 GB でした。公開 `trycloudflare` URL から、日本語・英語の `voice="default"` と参照 WAV を指定した `clone` で 44.1 kHz WAV が返ることを確認しました。参照未設定の `clone`、未対応の `voice`、1.0 以外の `speed` は HTTP 400 を返しました。発話速度と話者 CFG を既定値から変えた場合、および T4 での動作は未検証です。

### OuteTTS

[edwko/OuteTTS](https://github.com/edwko/OuteTTS) を使った軽量多言語 TTS です。日本語を含む多言語に対応し、モデルサイズ（`0.6B` / `1B`）と backend（`HF` = transformers / `LLAMACPP` = GGUF）を選択できます。`--outetts-prompt-wav`（必要なら `--outetts-prompt-text` も）で voice cloning を有効にできます。デフォルト voice は `--outetts-default-speaker`（例: `EN-FEMALE-1-NEUTRAL`）で内蔵 speaker プロファイルを切り替えられます。日本語を発話させる場合は、日本語の参照音声から `clone` で speaker プロファイルを作るのが推奨です。CPU / GPU の両方で動作します。

**ライセンス（モデルサイズで異なります）:**

| モデル | コード | モデル重み | 商用利用 |
|---|---|---|---|
| `OuteAI/OuteTTS-1.0-0.6B` | Apache 2.0 | Apache 2.0 | OK |
| `OuteAI/Llama-OuteTTS-1.0-1B` | Apache 2.0 | CC-BY-NC-SA-4.0 + Llama 3.2 Community License | **不可** |

このラッパーのデフォルトサイズは `0.6B`（Apache 2.0）です。`1B` に切り替えると重みが非商用ライセンスになります。

`voice` パラメータには次の値を指定できます。

| voice | 説明 |
|---|---|
| `default` | `--outetts-default-speaker` で選んだ内蔵 speaker プロファイルで合成 |
| `clone` | 音声クローン。`--outetts-prompt-wav` を指定したときのみ有効 |

音声クローンを使う場合は、必ず権利を持っている音声（本人の同意がある音声）でのみ行ってください。

### Dia

[nari-labs/dia](https://github.com/nari-labs/dia) を使った対話特化 TTS です。1.6B パラメータのモデルで、`[S1]` / `[S2]` 話者タグをプロンプトに含めることで、マルチスピーカー対話を 1 パスで生成します。現状は英語のみ対応。入力に話者タグが無い場合はラッパーが先頭に `[S1]` を自動挿入するので、シングルスピーカーの平文 TTS としても利用できます。デフォルトモデル: `nari-labs/Dia-1.6B-0626`。`--dia-prompt-wav` と `--dia-prompt-text` の両方を指定すると `clone` voice が有効になり、参照音声で声色を条件付けられます。GPU 推奨（VRAM ~4.4GB at float16/bfloat16、~7.9GB at float32）。ライセンス: Apache 2.0（コードと重み）。

`voice` パラメータには次の値を指定できます。

| voice | 説明 |
|---|---|
| `default` | 参照音声なしの plain TTS。`input` に `[S1]` / `[S2]` を含めるとマルチスピーカー対話になります |
| `clone` | 音声クローン。`--dia-prompt-wav` と `--dia-prompt-text` の両方が必要 |

音声クローンを使う場合は、必ず権利を持っている音声（本人の同意がある音声）でのみ行ってください。

### Kyutai-TTS

[kyutai-labs/delayed-streams-modeling](https://github.com/kyutai-labs/delayed-streams-modeling) を使った Kyutai Labs の英語 / フランス語 TTS です。Delayed Streams Modeling (DSM) フレームワーク上に実装されており、ストリーミング推論に対応しています。デフォルトモデルは `kyutai/tts-1.6b-en_fr`（1.6B パラメータ、英語 + フランス語）。voice は別の Hugging Face リポ（デフォルト `kyutai/tts-voices`）から読み込まれ、`default` voice では `KYUTAI_VOICE`（デフォルト `expresso/ex03-ex01_happy_001_channel1_334s.wav`）が参照されます。`--kyutai-prompt-wav`（ローカルの `.wav` または事前計算済みの `.safetensors` voice cache）を指定すると `clone` voice が有効になります。任意の voice repo 内パスを `voice` パラメータに直接指定することも可能です。GPU 推奨（CUDA、VRAM ~6GB）。日本語は **非対応**。ライセンス: コードは MIT (Python) / Apache 2.0 (Rust)、モデル重みは CC-BY-4.0。

### Pokka

[Pokka](https://huggingface.co/bgub/pokka/blob/b446ce463298e0b45565b8885c6ab5d74b5e141e/README.md) は CPU で動作し、25言語・40話者に対応しています。`POKKA_VARIANT` で `pokka`（既定）と `mini`（15言語・30話者）を選べます。日本語はどちらも `ja`（男性・既定）と `ja-f`（女性）を使えます。

- 言語は `POKKA_LANGUAGE` で選びます。リクエストごとに `language` で変更できます。[言語一覧](https://huggingface.co/bgub/pokka/blob/b446ce463298e0b45565b8885c6ab5d74b5e141e/docs/languages.md) で各モデルの対応を確認してください。言語と話者の選択肢の末尾10件（`tr` から `bn` まで）は通常版専用です。
- `voice` を省略するか `default` にすると、`POKKA_DEFAULT_VOICE` を使います。この設定も `default` なら、指定した言語の既定話者を選びます。`GET /v1/voices` で使用中のモデルの話者、音声の出典、ライセンスを確認できます。
- `clone` を使う場合は、使用許可のある明瞭な録音（3〜5秒）のローカルパスを起動時に `POKKA_PROMPT_WAV` に指定します。書き起こしは不要です。公開 URL を知っている人は登録した声を使えるため、公開が不要なら `EXPOSE_PUBLIC_URL=False` にしてください。
- 出力は24 kHz モノラル WAV、`speed=1.0` 固定です。Python 3.12 と `pokka-tts[cjk]` 1.0.8 を使い、Rust の CPU バックエンドで合成します。[日本語の読み](https://github.com/bgub/pokka/blob/6a4f6f812abaf599062b551a53387ab70b23e760/pokka/frontend/cjk.py) には Open JTalk のフルコンテキストラベルを使い、音素を取得できない場合はカナ読みに切り替えます。[mecab-naist-jdic を基にした独自辞書](https://github.com/tsukumijima/pyopenjtalk-plus/tree/a55a62281b9e091cc3f7754747c5be36ef882040/pyopenjtalk/dictionary) は `pyopenjtalk-plus` 0.4.1.post11 の wheel に含まれています。

[コード](https://github.com/bgub/pokka/blob/6a4f6f812abaf599062b551a53387ab70b23e760/LICENSE)と[重み](https://huggingface.co/bgub/pokka/blob/b446ce463298e0b45565b8885c6ab5d74b5e141e/LICENSE)は Apache-2.0、[Kyutai Mimi](https://huggingface.co/kyutai/mimi) は CC-BY-4.0 です。内蔵話者には CC0-1.0、CC-BY-4.0、Apache-2.0 のいずれかが適用されます。商用利用や再配布の際は[話者別の条件とクレジット](https://huggingface.co/bgub/pokka/blob/b446ce463298e0b45565b8885c6ab5d74b5e141e/docs/voice-attribution.md)を確認し、必要な著作権表示や出典を残してください。日本語の `ja` は Google FLEURS-R（話者1615）、`ja-f` は Lami の Lux Japanese Speech Corpus が出典で、どちらも CC-BY-4.0 です。

Colab の L4 環境（CPU で実行）で、公開 `trycloudflare` URL 経由で確認しました。通常版と Mini の両方で、`ja`、`ja-f`、英語の既定話者、`clone` から 24 kHz WAV が返りました。通常版の起動は約28秒、5〜6秒の音声の生成は3〜5秒でした。Whisper large-v3-turbo の書き起こしは、同音異字を除いて入力文と一致しました。`voice` へのファイルパスの指定、1.0 以外の `speed`、Mini が対応していない言語は HTTP 400 を返しました。日本語と英語以外は未検証です。

### Pocket-TTS

[kyutai-labs/pocket-tts](https://github.com/kyutai-labs/pocket-tts) を使った Kyutai Labs の超軽量 CPU TTS です。100M パラメータで、MacBook Air M4 の CPU 2 コアだけで ~6x realtime で動作します。**GPU 不要**。デフォルトの Hugging Face モデルは `kyutai/pocket-tts`、voice は `kyutai/tts-voices` から取得。言語別モデルが用意されており（`english` / `english_2026-01` / `english_2026-04` / `french_24l` / `german_24l` / `italian` / `portuguese` / `spanish_24l`）、`--pocket-language` で選択します。`default` voice は `POCKET_DEFAULT_SPEAKER`（デフォルト: `alba`）の内蔵プリセットを使用、`--pocket-prompt-wav` を指定すると独自音声からの `clone` voice が有効になります。21 種類の内蔵プリセット名（`alba`、`anna`、`charles` ...）を `voice` パラメータに直接渡すこともできます。ライセンス: コードは MIT、モデル重みは CC-BY-4.0、**voice ごとに個別ライセンス**（[kyutai/tts-voices](https://huggingface.co/kyutai/tts-voices) を参照）。**Prohibited use:** 上流規約により、合意のない voice impersonation や偽情報の生成は禁止されています。

### Phonon

Gradium の [Phonon 31M 英語版](https://huggingface.co/gradium/phonon-31m-en) を公式の `ptts` ランタイムで CPU 上で実行します。約 64.5 MB の Q8 重みを初回にダウンロードします。Hugging Face のトークンは不要です。出力は 24 kHz のモノラル PCM WAV です。

同梱の話者を使うには `voice="default"` を指定します。`speed` は 1.0 です。Colab セルを実行する前に、動作確認用の `TEST_TEXT` に英語の文を入力してください。サンプリング温度は初期値が `0.3` で、`PHONON_TEMPERATURE` または `--phonon-temperature` で変更できます。

Colab では初回起動に約19秒かかりました。実行には CPU を使い、GPU プロセスはありませんでした。公開 `trycloudflare` URL から、英語の `voice="default"` で 24 kHz WAV が返ることを確認しました。`clone` は HTTP 400 を返しました。

### Spark-TTS

[SparkAudio/Spark-TTS](https://github.com/SparkAudio/Spark-TTS) を使った 0.5B パラメータの Qwen2.5 ベース LLM-TTS です。**英語 / 中国語のみ**（日本語は **非対応**）対応で、ゼロショット voice cloning と、参照音声なしでの gender / pitch / speed 制御生成の 2 モードを持ちます。出力は 16 kHz モノラル WAV。GPU 推奨（VRAM ~4GB）。

`voice` パラメータ:

| voice | 説明 |
|---|---|
| `default` | 参照音声なしのプレーン TTS。`--spark-default-gender`（`male` / `female`）、`--spark-default-pitch`（`very_low` / `low` / `moderate` / `high` / `very_high`）、`--spark-default-speed`（同 5 段階）で制御します。 |
| `clone` | ゼロショット voice cloning。`--spark-prompt-wav` を必須とし、`--spark-prompt-text`（参照音声の書き起こし、任意）を一緒に渡すと品質が安定します。 |

voice cloning では、必ず権利を持つ参照音声（話者本人の同意）のみを使用してください。

**ライセンス注意:** コードは Apache 2.0 ですが、**`Spark-TTS-0.5B` の重みは CC BY-NC-SA 4.0（非商用のみ）** に変更されています（学習データのライセンス制約のため、当初 Apache 2.0 だったところを上流で再ライセンス）。Sarashina-TTS / OuteTTS 1B / Voxtral-TTS と同じ扱いになります — 研究・個人利用は OK、商用利用は不可。上流モデルカードでも、合意のない voice cloning・なりすまし・詐欺・違法利用は禁止されています。

### Orpheus-TTS（現在動作不可 — HF gated 重み）

[canopyai/Orpheus-TTS](https://github.com/canopyai/Orpheus-TTS) を使う構成で、`meta-llama/Llama-3.2-3B-Instruct` をベースに `orpheus-speech` 経由で vLLM 上にホスティングする英語 LLM-TTS として実装しています。デフォルトチェックポイント `canopylabs/orpheus-tts-0.1-finetune-prod` には英語 voice が 8 種類同梱されています: `tara`、`leah`、`jess`、`leo`、`dan`、`mia`、`zac`、`zoe`。出力は 24 kHz モノラル WAV。日本語は **非対応**。

**Colab で素のままでは動かない理由:** 重みの実体である `canopylabs/orpheus-3b-0.1-ft` が **Hugging Face の gated リポジトリ**になっています（Meta の `Llama-3.2-3B-Instruct` をベースにした fine-tune モデルのため、Llama 3.2 Community License 同意が必須）。トークン未設定だと vLLM がモデルロード時に下記で失敗します:

```
OSError: You are trying to access a gated repo.
Access to model canopylabs/orpheus-3b-0.1-ft is restricted. You must have access to it and be authenticated to access it.
```

**動かすにはセル実行前に以下をすべて済ませる必要があります:**

1. Hugging Face にログインして、**両方**のリポジトリでアクセス申請を行う（フォーム送信後ほぼ即承認）:
   - <https://huggingface.co/canopylabs/orpheus-3b-0.1-ft>
   - <https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct>
2. Meta のリポジトリで **Llama 3.2 Community License に同意**する。Orpheus の重みリポは Apache 2.0 表記ですが、ベースが Llama-3.2 のため、Meta の Acceptable Use Policy など Llama 側のライセンスも実質的に適用されます。
3. <https://huggingface.co/settings/tokens> でアクセストークンを発行し、環境変数 `HF_TOKEN` に設定する。Colab のシークレットに登録しただけでは渡らないため、[Hugging Face のトークンが必要なエンジン](#hugging-face-のトークンが必要なエンジン)の手順に従ってください。

ラッパーは `vllm==0.7.3` をピン（新しい 0.7.x で Orpheus のストリーミング生成を壊す regression あり）、Python 3.12 の venv を強制します（`xgrammar==0.1.11` は cp313 wheel 未提供のため）。GPU 必須、L4 / A100 推奨（3B 重み + vLLM KV キャッシュで VRAM ~10–12GB）。

**ライセンス（アクセス取得後）:** コードは Apache 2.0。重みリポジトリも Apache 2.0 表記ですが、`meta-llama/Llama-3.2-3B-Instruct` から fine-tune されているため、**Llama 3.2 Community License も実質的に適用されます**（OuteTTS 1B と同じ状況）。商用利用前に両方の規約を必ず確認してください。

### OpenVoice-V2 (現在動作不可)

[myshell-ai/OpenVoice](https://github.com/myshell-ai/OpenVoice) V2 を使う構成で、2 段階の voice cloning TTS（MeloTTS でベース合成 → ToneColorConverter で声色変換）として実装しています。コード・重みともに MIT で商用利用可。

**Colab で動かない理由**: OpenVoice の `pyproject.toml` が `faster-whisper==0.9.0` をハードピンしており、その推移依存で `av>=10.dev0,<11.dev0` も固定されます。`av` の 10.x 系列は Python 3.13（現在の Colab の既定）向けに wheel が無く、Cython 3.x ではソースのビルドにも失敗します:

```
av/logging.pyx:216:22: Cannot assign type 'const char *(void *) except?
NULL nogil' to 'const char *(*)(void *) noexcept nogil'.
```

`faster-whisper>=1.0`（`av==17.x` で py3.13 wheel あり）を先に入れても、uv が OpenVoice 側のピンを優先して 0.9.0 に巻き戻すため改善しません。回避するには `--no-deps` で入れて OpenVoice + MeloTTS の依存ツリーを手動で再構成する必要があり、その過程で本リポの MeloTTS 単体エンジンも壊している Rust ツールチェーン問題まで巻き込みます。

upstream がピンを緩めた段階で再アクティベートできるよう、ラッパー側のコードはそのまま残しています。**ライセンス（仮に動いた場合）:** コード・重みとも MIT（2024-04 以降）。

### VibeVoice-Realtime

[microsoft/VibeVoice-Realtime-0.5B](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B) は、[microsoft/VibeVoice](https://github.com/microsoft/VibeVoice) の軽量な単一話者ストリーミング版です。[固定している上流モデルカード](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B/blob/6bce5f06044837fe6d2c5d7a71a84f0416bd57e4/README.md)は、ネイティブのストリーミング経路における初回可聴音声までの時間を約300ms（ハードウェア依存）としています。内部ではストリーミングテキスト入力、最大約10分の長尺生成に対応します。本OpenAI互換ラッパーは上流WebSocketの逐次配信ではなく完成したWAVを返すため、この初回可聴時間は本ラッパーの実測値ではありません。

Microsoft提供の事前計算済み `.pt` prompt cacheを使用します。`voice="default"` は `VIBEVOICE_DEFAULT_SPEAKER` を選択し、`/v1/voices` に出るIDも直接指定できます。デフォルトは実験的日本語プリセット `jp-Spk1_woman` です。独自参照音声によるvoice cloning、マルチスピーカー、速度変更は非対応です。正式対象は英語で、日本語・独語・仏語・伊語・韓国語・蘭語・波語・葡語・西語は実験的なため、出力が不安定な可能性があります。依存するQwen2.5-0.5B tokenizerも別途固定し、そのファイルはApache 2.0です。さらに[上流issue #392](https://github.com/microsoft/VibeVoice/issues/392)のPyTorch互換問題に対して、[上流PR #397](https://github.com/microsoft/VibeVoice/pull/397)で提案されたrestricted unpicklerを取り込み、任意のpickle globalを信頼しないallowlistを維持します。

コードと重みの表記はMITですが、モデルカードは意図する用途を研究開発に限定し、記録された同意のないなりすまし、偽情報、低遅延voice conversion、安全策の回避、非対応言語などを対象外としています。Microsoftは商用・実運用を推奨していません。生成音声にはAI生成を示す可聴ディスクレーマーと不可聴の来歴ウォーターマークが入るため、除去・回避しないでください。

### OmniVoice

[k2-fsa/OmniVoice](https://github.com/k2-fsa/OmniVoice) は、日本語を含む600言語以上に対応する0.6Bのdiffusion language model型TTSです。参照不要の `auto`、性別・年齢・ピッチ・アクセント・囁き等を指定する `design`、3〜10秒の参照音声と書き起こしを使う `clone` の3モードがあります。インストーラはソースcommit `38e992b` とモデルrevision `c5fdb5c` を固定し、`HF_TOKEN` 不要のungated checkpointを取得して、Python 3.12 + PyTorch 2.8.0/CUDA 12.8の専用環境を作ります。GPU推奨ですがCPU経路もあり、CPUでは大幅に低速です。

OpenAIの `voice` は既定で `auto` です。`--omnivoice-instruct` を設定すると `design`、`--omnivoice-prompt-wav` と `--omnivoice-prompt-text` の両方を設定すると `clone` が有効になります。`--omnivoice-language` は既定 `ja` で、言語を明示した方がlanguage-agnostic推論より性能が安定します。`speed` は0.5〜1.5、品質と計算量は `--omnivoice-num-steps`（既定32）と `--omnivoice-guidance-scale`（既定2.0）で調整できます。voice designの主な学習言語は中国語・英語のため、それ以外では不安定な場合があります。音声クローンは必ず本人の明示的な許可がある音声だけに使用してください。

**ライセンス警告:** リポジトリのコードはApache-2.0ですが、主モデル重みはEmilia等の学習データ制約により **CC-BY-NC** で、商用利用できません。またcheckpoint同梱のHiggs Audio 2 tokenizerには **Boson Higgs Audio 2 Community License** が適用され、再配布・帰属表示義務、年間アクティブユーザー10万人超での追加許諾、出力を他LLMの改善へ使うことの禁止があります。同梱tokenizerのモデルカード自体にはlicense記載がないため、このコンポーネントは `audio_tokenizer/LICENSE` の規約を基準にしています。

プッシュ済みfeature branchからColab L4でend-to-end検証済みです。公開trycloudflareの `/v1/audio/speech` は有効な24kHz mono WAVを返し、GPU使用量は約2.35GB、日本語テスト文はWhisperで完全一致しました。

### FireRedTTS2

[FireRedTeam/FireRedTTS2](https://github.com/FireRedTeam/FireRedTTS2) は、monologueと最大4話者の文脈付きdialogueに対応する1.5Bの長尺streaming TTSです。英語・中国語・日本語・韓国語・フランス語・ドイツ語・ロシア語に対応し、cross-lingual/code-switchingのzero-shot cloningも備えます。インストーラはソースcommit `404f3f6` とモデルrevision `4af3f5c` を固定し、上流推奨のPython 3.11 + PyTorch 2.7.1/CUDA 12.6構成で、LLMを既定bf16で読み込みます。

既定の `--fireredtts2-generation-mode monologue` は8.27GBのpretrain checkpointを取得し、`voice="random"` を提供します。`--fireredtts2-prompt-wav` と `--fireredtts2-prompt-text` の両方を設定すると `voice="clone"` も有効になります。`dialogue` は別の8.27GB post-train checkpointを取得し、入力内の `[S1]`〜`[S4]` タグで話者を切り替えます。タグなし入力は `[S1]` として扱います。共通codecのダウンロードは約4.30GBで、出力は24kHz mono WAVです。20.8GBのモデルrepo全体ではなく、選択モードに必要な大容量checkpointだけを取得します。上流は `speed` を公開していませんが、temperatureとtop-kは設定できます。

コード・重み・同梱Qwen2.5-1.5B tokenizerはいずれもApache-2.0です。ただし上流のusage disclaimerはzero-shot voice cloningを学術研究目的に限定し、違法利用を禁止しています。FireRedTeamから別の明示がない限り `clone` は研究用途限定として扱い、必ず話者本人の明示的な同意がある参照音声だけを使用してください。

プッシュ済みfeature branchからColab L4でend-to-end検証済みです。公開trycloudflareの `/v1/audio/speech` は24kHz mono WAVを返し、GPU使用量は約8.8GB、warm-up後は5.36秒の日本語音声を11.44秒で生成しました。Whisperでは単語1箇所の誤認識を除いて文を復元でき、macOSへ取得したWAVの実再生にも成功しています。

### IndexTTS2

[index-tts/index-tts](https://github.com/index-tts/index-tts) は、話者の音色と感情表現を分離して制御できる英語・中国語向けzero-shot TTSです。ラッパーはソースcommit `90ca4d6`、`IndexTeam/IndexTTS-2` revision `740dcaf` に加え、必須のW2V-BERT、MaskGCT semantic codec、CAMPPlus、BigVGANも固定revisionで取得します。Python 3.11 + PyTorch 2.8/CUDA 12.8の専用環境を使い、GPUではfp16が既定です。上流のCPU経路も残していますが、大幅に低速になる想定です。

`voice="default"` は公式IndexTTS2 demo Spaceの `voice_01.wav` を固定revisionから使います。本人の同意を得た参照音声を `INDEXTTS2_PROMPT_WAV` に設定すると `voice="clone"` が有効になります。感情は `INDEXTTS2_EMOTION_WAV`、自然言語の `INDEXTTS2_EMOTION_TEXT`、または `[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]` 順の8値 `INDEXTTS2_EMOTION_VECTOR` のいずれかで音色と独立に制御できます。リクエストごとに `emotion_text`、`emotion_vector`、`emotion_weight`、`emotion_random` の拡張フィールドでも上書きできます。感情ソースは同時に1つだけ使用します。

IndexTTS2は尺制御を特徴とする研究ですが、公式READMEは精密なduration controlが公開releaseでは未有効だと明記しています。そのため本ラッパーは未対応機能を提供済みと扱わず、`speed` が `1.0` 以外のリクエストを拒否します。

**ライセンス警告:** IndexTTS2のコードと重みはApache-2.0ではなく、独自の **Bilibili Model Use License** です。利用者または関連会社が月間アクティブユーザー1億人超、または年間売上10億元超の場合は別途許諾が必要です。再配布時のライセンス保持、モデルや出力を他の商用AIモデル改善に使うことの制限、コンプライアンスおよびhigh-risk useに関する追加条件もあります。さらに実行時に必須の `amphion/MaskGCT` semantic codecは **CC-BY-NC-4.0** のため、このリポジトリでのIndexTTS2実効stackは **非商用** です。参照音声は必ず話者本人の明示的な同意があるものだけを使用してください。

プッシュ済みfeature branchからColab L4でend-to-end検証済みです。感情vector付きの公開trycloudflareリクエストは有効な22.05kHz・16-bit・mono WAVを返し、GPU使用量は約7.1GB、warm-up後は5.06秒の音声を10.15秒で生成しました。Whisperは英語テスト文を正しく復元し、macOS側でもWAVの取得・形式確認・実再生まで成功しています。CPU経路は上流実装を利用できますが、今回の検証ではbenchmarkしていません。

### IndexTTS-2.5

[IndexTTS-2.5](https://huggingface.co/IndexTeam/IndexTTS-2.5) は、日本語、英語、中国語、スペイン語、アラビア語に対応します。上流の多言語推論コードと同梱の音声コーデックを使います。

言語はフォームの `INDEXTTS25_LANGUAGE` または CLI の `--indextts25-language` で指定します（初期値は `ja`）。日本語の前処理では数字や日付が読み上げ用に展開されないため、読ませたいとおりに書いてください。

`voice="default"` では公式デモの参照音声を使います。使用許可のある音声でクローンする場合は `INDEXTTS25_PROMPT_WAV` に音声ファイルを設定し、`voice="clone"` を指定します。参照音声の指定がなければ HTTP 400 を返します。出力は 22.05 kHz のモノラル PCM WAV で、リクエストの `speed` は 0.5〜2.0 を指定できます。

Colab L4 では初回起動に約193秒かかり、稼働中の VRAM 使用量は約 5.9 GB でした。公開 `trycloudflare` URL から、日本語の既定話者、`speed=1.3` の指定、参照 WAV を使った `clone` で 22.05 kHz WAV が返ることを確認しました。参照未設定の `clone` は HTTP 400 を返しました。日本語以外の言語と T4 での動作は未検証です。

上流コードと同梱コーデックを含む重みには、bilibili の利用規約が適用されます。第2.2条では、利用者または関連会社が前暦月の月間アクティブユーザー1億人、または前暦年の売上10億元（人民元）を超えた場合、書面での別途許諾が必要です。帰属表示、再配布、他のAIモデルの改良、高リスク用途にも条件があります。上流プロジェクトは、商用利用の際に `indexspeech@bilibili.com` へ連絡するよう案内しています。 [利用規約](https://huggingface.co/IndexTeam/IndexTTS-2.5/blob/main/LICENSE) [上流プロジェクト](https://github.com/index-tts/index-tts)

### Fish-Speech (現在動作不可)

[fishaudio/fish-speech](https://github.com/fishaudio/fish-speech) を使った高品質 TTS です。日本語は Tier 1 サポート（最高品質）で、80 言語以上に対応しています。VRAM 24GB 以上が必要で A100/L4 GPU を想定していますが、Colab 環境ではモデルロード時に OOM（メモリ不足）でランタイムがクラッシュするため、現時点では動作しません。ライセンス: Apache 2.0。

### CosyVoice2

[FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice) を使った Alibaba FunAudioLLM の多言語ゼロショット voice cloning TTS です。0.5B パラメータの v2 チェックポイント（`FunAudioLLM/CosyVoice2-0.5B`）は **日本語**・英語・中国語・韓国語・独語・西語・仏語・伊語・露語の 9 言語に加えて中国方言 18 種類以上をサポートし、cross-lingual のゼロショットクローンが可能です。本ラッパーは上流の pin（`torch==2.3.1`、`openai-whisper==20231117`、`onnxruntime-gpu==1.18.0` 等）が Colab デフォルトの Python 3.12 で解決しないため、**Python 3.10 の venv を強制**します（`uv venv --python 3.10`）。`Matcha-TTS` サブモジュールが必要なので `--recursive` で clone します。GPU 推奨（VRAM ~4GB）。

`voice` パラメータ:

| voice | 説明 |
|---|---|
| `default` | 上流同梱の `asset/zero_shot_prompt.wav`（中国語女性）を参照音声として `inference_cross_lingual` を呼びます。入力言語と参照言語が違っても動作します。 |
| `clone` | `--cosyvoice-prompt-wav` で参照音声を指定したときに有効。`--cosyvoice-prompt-text` も併記すると `inference_zero_shot`（書き起こし一致のときに高品質）、未指定なら `inference_cross_lingual` にフォールバックします。 |

voice cloning では、必ず権利を持つ参照音声（話者本人の同意）のみを使用してください。

ライセンス: コード（CosyVoice リポジトリ）も重み（`CosyVoice2-0.5B`、HF モデルカード明記）も Apache 2.0。

### CosyVoice3

0.5B パラメータの [Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) は、[FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice) の内容一貫性・話者類似度・韻律制御を強化したモデルです。日本語・英語・中国語・韓国語・独語・西語・仏語・伊語・露語の9言語と中国方言18種類以上に対応します。上流ソースとモデルのリビジョンを固定し、CosyVoice2とは別のPython 3.10 venvへ導入します。

`voice` は、同梱参照音声によるcross-lingual推論の `default` と、`--cosyvoice3-prompt-wav` を使う `clone` を提供します。参照音声の書き起こしを `--cosyvoice3-prompt-text` に指定するとzero-shot推論になります。`--cosyvoice3-instruct` では、感情・速度・音量・言語・方言などのV3 instruction制御を有効化できます。voice cloningには話者本人の同意がある音声だけを使用してください。

**日本語入力の注意:** 上流仕様では、合成前に日本語テキストを**カタカナへ変換**する必要があります。本ラッパーは自動変換しません。

ライセンス: ソースコード・モデル重みともApache 2.0。上流READMEには、例示をacademic/demo目的とする説明とtakedown requestも別途記載されています。配備前にライセンスと併せて確認してください。

### Bark

[suno-ai/bark](https://github.com/suno-ai/bark) を使った Suno の生成的 text-to-audio モデルです。13 言語対応（英 / 独 / 西 / 仏 / ヒンディー / 伊 / **日本語** / 韓 / ポーランド / 葡 / 露 / トルコ / 簡体中）で、笑い声・ため息などのノンバーバル音や簡単な効果音も生成できます。voice プリセットは upstream の Speaker Library 名 `v2/<lang>_speaker_<n>`（言語ごとに 10 話者）です。

フル版は VRAM ~12GB、`BARK_USE_SMALL_MODELS=True`（または `--bark-use-small-models`）を指定すると ~8GB に収まります。生成プロセスはランダム性があり、同じ入力でも結果が変わります。

ライセンス: コードと重みとも MIT（商用 OK）。著者は研究目的での提供を明記しており、悪用の可能性を認識しているため責任ある利用を推奨しています。

### ChatTTS

[2noise/ChatTTS](https://github.com/2noise/ChatTTS) を使った 2noise の対話特化 TTS です。日常会話用に設計され、笑い声 / ためらい / ポーズなどを表現します。英語 / 中国語のみ対応。

`voice` パラメータ:

| voice | 説明 |
|---|---|
| `default` | `--chattts-seed`（デフォルト 2）から再現可能な話者を生成。同じ seed なら同じ話者になります。 |
| `random` | リクエストのたびに `chat.sample_random_speaker()` でランダム話者を生成。 |

**ライセンス警告（重要）:** コードは **AGPL-3.0+**、**重みは CC BY-NC 4.0** で、本エンジンは **研究 / 教育目的のみ — 商用利用は不可** です。重みには乱用防止のため学習時に意図的な高周波ノイズが加えられており、音質はやや劣化します。

### CSM-1B (Sesame Conversational Speech Model)

[SesameAILabs/csm](https://github.com/SesameAILabs/csm) を使った Sesame の対話特化 TTS です。アーキテクチャは Llama-3.2-1B backbone + Mimi codec を出力する音声デコーダ（Kyutai-TTS と同じ codec 系統）。英語のみ対応。

本ラッパーは上流の pin（`torch==2.4.0`、`torchtune==0.4.0`、`torchao==0.9.0`）に合わせて **Python 3.11 の venv** を強制し、上流 README に従って `NO_TORCH_COMPILE=1` を設定します。GPU 推奨（VRAM ~6GB）。

**HF gated 重み** — モデルカードで条件への同意が必要な上、Llama-3.2-1B ベースモデルも Llama 3.2 Community License で gated です。Colab で利用する場合:

1. `https://huggingface.co/sesame/csm-1b` で条件に同意。
2. `https://huggingface.co/meta-llama/Llama-3.2-1B` で Llama 3.2 Community License に同意。
3. [Hugging Face のトークンが必要なエンジン](#hugging-face-のトークンが必要なエンジン)の手順で、環境変数 `HF_TOKEN` を設定。

`voice` パラメータ:

| voice | 説明 |
|---|---|
| `default` | `--csm-default-speaker`（デフォルト 0）の speaker_id で合成。 |
| `speaker_<int>` | speaker_id を直接指定（例: `speaker_1`）。 |

ライセンス: コードと CSM-1B の重みは Apache 2.0、Llama-3.2-1B ベースは Llama 3.2 Community License。

### MisoTTS

[MisoLabsAI/MisoTTS](https://github.com/MisoLabsAI/MisoTTS) を使った Miso Labs の対話特化 8B TTS で、Hugging Face の `MisoLabs/MisoTTS` 重みを利用します。**Sesame CSM のフォーク**であり、Llama 系の 8B backbone + ~300M の音声デコーダが 24kHz の Mimi codec 音声を出力します。そのため API は CSM と同型です（`load_miso_8b` / `Segment` / `generate(text, speaker, context, max_audio_length_ms, temperature, topk)`）。

本ラッパーは CSM と同じ上流 pin（`torch==2.4.0`、`torchtune==0.4.0`、`torchao==0.9.0`、加えて `moshi` / `silentcipher`）に合わせて **Python 3.11 の venv** を強制し、上流 run スクリプトに従って `NO_TORCH_COMPILE=1` を設定します。**Colab A100 必須** — チェックポイントはディスク上 ~32GB（F32 の `model.safetensors`）で、bf16（~16GB）としてロードされ、Mimi codec と活性化を合わせると T4/L4 の VRAM を超えます（小型 Colab GPU では OOM の想定）。

**トークナイザ（既定で HF gating 不要）** — `generator.py` はテキストトークナイザを `AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")` とハードコードしており、これは HF gated です（そのままだと初回リクエストで `OSError: gated repo ... 401`）。本ラッパーはこの読み込みを **バイト同一のトークナイザファイルを持つ ungated ミラー**にリダイレクトします（`MISOTTS_TOKENIZER_REPO`、既定は [`unsloth/Llama-3.2-1B`](https://huggingface.co/unsloth/Llama-3.2-1B) — 128k の Llama 3 語彙・特殊トークン ID とも同一なのでトークン ID は一致し、出力は変わりません）。そのため **`HF_TOKEN` もライセンス同意（クリック）も不要**で動きます。MisoTTS の重み自体も公開です。公式ソースを使いたい場合は、`https://huggingface.co/meta-llama/Llama-3.2-1B` で Llama 3.2 Community License に同意し、[Hugging Face のトークンが必要なエンジン](#hugging-face-のトークンが必要なエンジン)の手順で環境変数 `HF_TOKEN` を設定した上で `--misotts-tokenizer-repo meta-llama/Llama-3.2-1B` を指定してください。

`voice` パラメータ:

| voice | 説明 |
|---|---|
| `default` | `--misotts-default-speaker`（デフォルト 0）の speaker_id で合成。 |
| `speaker_<int>` | speaker_id を直接指定（例: `speaker_1`）。 |
| `clone` | ゼロショット音声クローン。`--misotts-prompt-wav`（任意で参照書き起こし `--misotts-prompt-text`）が必須。未指定の場合は 400 を返します。 |

Sesame CSM 同様、`generate()` は出力に **不可聴の SilentCipher ウォーターマーク**（`MISO_TTS_WATERMARK`）を埋め込み、AI 生成であることを示します。このウォーターマークは除去禁止です。

ライセンス: MisoTTS のコード / 重みとも **Modified MIT**（標準 MIT に 1 条項追加 — MAU 5,000万超 または 月商 $1,000万超の製品は UI に "Miso Labs" を明示する義務）。それ以外は商用利用可。なお実行時に読み込む Llama 3.2 トークナイザ（ungated な `unsloth/Llama-3.2-1B` ミラー、または公式の `meta-llama/Llama-3.2-1B`）は **Llama 3.2 Community License** の対象です。ungated ミラーで回避できるのは HF のアクセス申請ゲートのみで、ライセンス自体は引き続き実効スタックに適用されます。

### StyleTTS2

[yl4579/StyleTTS2](https://github.com/yl4579/StyleTTS2) の拡散 + SLM 敵対学習による高品質 TTS です。本ラッパーは [sidharthrajaram/StyleTTS2](https://github.com/sidharthrajaram/StyleTTS2) の pip パッケージを使用し、上流の **phonemizer (GPL-3.0)** ではなく **gruut (MIT)** に置き換えることで GPL の伝播を回避しています。

英語のみ対応（gruut は英語中心）。sidharthrajaram 版の legacy pin を分離するため **Python 3.11 venv** を使用します。

`voice` パラメータ:

| voice | 説明 |
|---|---|
| `default` | 拡散からランダムスタイルをサンプリング（参照音声なし）。 |
| `clone` | 音声クローン。`--styletts2-prompt-wav` を指定したときのみ有効。 |

`--styletts2-alpha` は参照音声への音色類似度（0=完全に参照、1=完全にサンプリング）、`--styletts2-beta` は韻律類似度を制御します。`--styletts2-diffusion-steps` と `--styletts2-embedding-scale` は変動性と感情強度の上流ノブです。

**ライセンス警告:** コード（upstream / pip 版とも）は MIT ですが、LibriTTS 重み（`yl4579/StyleTTS2-LibriTTS`）は **Custom ライセンスで合成であることの開示が要求されます**。voice cloning には話者の明示的な同意が必要です。

### MaskGCT

[open-mmlab/Amphion](https://github.com/open-mmlab/Amphion/tree/main/models/tts/maskgct) の Masked Generative Codec Transformer TTS です（Amphion）。完全な non-autoregressive で明示的なアラインメントが不要。ゼロショット voice cloning で、毎リクエストに参照音声が必要です。英 / 中（`prompt_lang` / `target_lang` で他言語も）。

本ラッパーは Amphion の `models/tts/maskgct` / `models/codec` / `utils` のみ sparse-checkout し（フルリポは巨大）、上流 pin（`torch==2.0.1` / `transformers==4.41.2` / `numpy==1.26.0`）に合わせて **Python 3.10 venv** を強制します。`espeak-ng` システムパッケージが必要で、CosyVoice2 と同じ `setuptools<70` プリインストール対応（依存推移の `openai-whisper==20231117` の legacy setup.py が `pkg_resources` を要求）が必要です。

`voice` パラメータ:

| voice | 説明 |
|---|---|
| `default` | 上流同梱の `models/tts/maskgct/wav/prompt.wav`（英語女性）を参照音声として使用。 |
| `clone` | 音声クローン。`--maskgct-prompt-wav` と `--maskgct-prompt-text` の両方を指定したときのみ有効。 |

GPU 必須（VRAM ~10-12GB）。

**ライセンス警告:** コードは MIT ですが、重み（`amphion/MaskGCT`）は **CC BY-NC 4.0** で **商用利用は不可** です。

### GPT-SoVITS

[RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) の few-shot voice cloning TTS です。5秒の参照音声でゼロショット推論可能、1分でファインチューニングも可能。**中国語 / 英語 / 日本語 / 韓国語 / 広東語** に対応。複数のモデルバージョン（v1, v2, v2Pro, v2ProPlus, v3, v4）を `--gpt-sovits-version`（デフォルト `v2`）で切り替え可能。

GPT-SoVITS は本質的に few-shot cloning モデルで、内蔵の「default speaker」モードはありません。本ラッパーは起動時に `--gpt-sovits-prompt-wav` と `--gpt-sovits-prompt-text` を要求し、未指定の場合はリクエストごとに 400 を返します。

ラッパーは **Python 3.11 venv** を使用します（上流が Python 3.10 / 3.11 対応を明記）。初回起動時は `lj1995/GPT-SoVITS` から v2 重み（`gsv-v2final-pretrained/` ~1.2GB）と `chinese-hubert-base/`、`chinese-roberta-wwm-ext-large/` のみを selective に snapshot_download し、5.3GB 全体は取得しません。GPU 推奨（VRAM ~4-6GB）。

`voice` パラメータ:

| voice | 説明 |
|---|---|
| `default` / `clone` | どちらも設定済みの prompt 音声 + 書き起こしを使用（GPT-SoVITS には plain-TTS のフォールバックがありません）。 |

ライセンス: コードは MIT、重み（`lj1995/GPT-SoVITS`）も MIT で商用 OK。

### Higgs-Audio-v2

[boson-ai/higgs-audio](https://github.com/boson-ai/higgs-audio) の Boson AI による LLM ベース音声基盤モデルです。3B-base 生成モデルと別モジュールの audio tokenizer（`bosonai/higgs-audio-v2-tokenizer`）の組み合わせ。voice cloning は同梱プリセット（`belinda`、`broom_salesman` 等が `examples/voice_prompts/` 以下）または任意の音声パスで動作します。

**ハードウェア**: 3B モデルで VRAM ~24GB が必要なため、**A100 / L4（Colab Pro）必須** です。T4（無料枠）ではモデルのホストができません。

ラッパーは **Python 3.10 venv**（上流の NVIDIA コンテナ仕様に対応）を使用し、`pip install -e .` で `boson_multimodal` パッケージを公開します。デフォルト参照は `belinda`、`--higgs-default-ref-voice <name>` で `examples/voice_prompts/` 以下の任意プリセットに切り替え可能。

`voice` パラメータ:

| voice | 説明 |
|---|---|
| `default` | プリセット `--higgs-default-ref-voice`（デフォルト `belinda`）を使用。 |
| `clone` | 音声クローン。`--higgs-prompt-wav` と `--higgs-prompt-text` の両方を指定したときのみ有効。 |
| `<preset_name>` | `examples/voice_prompts/` 以下の任意プリセット名（例: `broom_salesman`）。 |

**ライセンス警告（重要）:** コードは Apache-2.0 ですが、重み（`bosonai/higgs-audio-v2-generation-3B-base`）は **Boson Higgs Audio 2 Community License**（Meta Llama 3 Community License の派生）です。制約:

- 商用利用は可能ですが、月間アクティブユーザーが 10 万人を超える場合は Boson AI から拡張ライセンスを取得する必要があります。
- 出力を他の大規模言語モデルの学習に使用することは禁止されています。
- 再配布には attribution が必要です。
- Meta の Acceptable Use Policy への準拠が必要です。

**ステータス（現時点でデフォルト動作不可）:** HF 上の checkpoint は `boson-ai/higgs-audio` の未リリースブランチと transformers 5.x を要求しますが、PyPI の `boson_multimodal` は transformers 4.46.x ベースです。エンジンの組み込み（インストール / venv / app / voice list / cloudflared）は正しく動作し、Colab L4 で `/`、`/v1/models`、`/v1/voices` はすべて 200 を返しますが、`/v1/audio/speech` は audio tokenizer のロード（`load_higgs_audio_tokenizer`）で 500 になります。具体的には HF の flat config キー（`acoustic_model_config`、`semantic_model_config`）を `HiggsAudioTokenizer.__init__` がそのまま受け付けないためです。前段の 2 つの不一致（`text_config` のデフォルトが `padding_idx=128001 / num_embeddings=32000` を引き起こす問題、および未リリース transformers 5.x にしか存在しない `tokenizer_class=TokenizersBackend` 参照）はラッパー側で workaround 済みですが、audio tokenizer の schema drift は `boson-ai/higgs-audio` 上流の修正が必要です。上流が公開済み config に合わせてコードを更新すれば、本ラッパーはそのまま動作するはずです。

### Higgs-Audio-v3

Boson AI による別系統の新しいモデルで、表現力豊かな会話音声向けの 4B chat-native TTS（Qwen3-4B backbone、`HiggsMultimodalQwen3ForConditionalGeneration`）です。100+ 言語に対応し、ゼロショット voice cloning が可能です。上記の v2 とは**無関係**で、`boson-ai/higgs-audio` の GitHub リポジトリは使いません（同リポは v2 専用で「Higgs Audio v3 is a standalone release」と明記）。v3 は **SGLang-Omni**（[sgl-project/sglang-omni](https://github.com/sgl-project/sglang-omni)）が配信し、OpenAI 互換の `/v1/audio/speech` をネイティブに公開します。本ラッパーはそのバックエンドを `--higgs-v3-backend-port`（既定 5002）で起動し、プロキシします。

**重みは gated ではありません**（`bosonai/higgs-audio-v3-tts-4b`、約 9.3GB）。`HF_TOKEN`・ログイン・ライセンス同意クリックのいずれもなしでダウンロードできます。

**ハードウェア**: **Colab L4（24GB）で動作確認済み**。ロード時に約 19.9GB を使用し L4 の上限に近いため、余裕を見て **A100 推奨**。**T4（無料枠）は非対応**です（`sgl-kernel` / flash-attn が compute capability sm_80+ を要求、T4 は sm_75）。初回起動は遅く（~10-12 分）、モデル DL・重みロード・torch.compile / CUDA グラフキャプチャに時間がかかります。

ラッパーは **Python 3.12 venv で sglang-omni をソースからビルド**します（コミット固定）。インストールには素の `pip` ではなく **`uv` が必須**です。`descript-audiotools` と `grpcio` の間の protobuf バージョン衝突は、sglang-omni の `pyproject.toml` にある `[tool.uv] override-dependencies` でのみ解決できます。隔離 venv で動かすことで、Colab プリインストールの TensorFlow（同梱 protobuf が descriptor を二重登録しバックエンドを起動時にクラッシュさせる）も回避します。

`voice` パラメータ:

| voice | 説明 |
|---|---|
| `default` | 参照音声なしの内蔵スピーカー。 |
| `clone` | ゼロショット voice cloning。`--higgs-v3-prompt-wav`（任意で `--higgs-v3-prompt-text`）を指定した場合のみ有効。未指定なら 400 を返します。 |

**ライセンス警告（重要）:** GitHub コード（SGLang-Omni）は Apache-2.0 ですが、**重みは Boson Higgs Audio v3 Research and Non-Commercial License** です（[LICENSE](https://huggingface.co/bosonai/higgs-audio-v3-tts-4b/blob/main/LICENSE)）。

- **許可**: 研究、個人 / 趣味利用、短期の評価・テスト。本エンジンを Colab で自分の検証のために動かすのはこの範囲に該当します。
- **別途商用ライセンスが必要（禁止）**: hosted use（API・SaaS・プラグイン・組織外のエンドユーザーに提供する用途）、production 運用、収益化。
- 同意のない voice cloning・なりすまし・違法利用は禁止。
- 再配布時はライセンスと帰属表示の同梱が必要。

本リポジトリは重みをダウンロードするだけ（ダウンロード時にユーザーが Boson のライセンスに同意）で、重みの再配布は行いません。

### dots.tts

rednote-hilab による 2B パラメータの完全連続・end-to-end 自己回帰 TTS です（[rednote-hilab/dots.tts](https://github.com/rednote-hilab/dots.tts)）。バックボーンは semantic encoder と **Qwen2.5-1.5B-Base** LLM（BPE テキストを音素化せず直接入力）、48 kHz AudioVAE 上で動く自己回帰 flow-matching（DiT）音響ヘッドの組み合わせで、パイプライン中に離散コーデックトークンが一切ありません。Seed-TTS-Eval でオープンソース SOTA、24 言語の MiniMax 多言語ベンチで平均話者類似度トップを報告しています。

ラッパーは upstream の GitHub リポジトリを clone し、**Python 3.12 venv** を作成して `uv pip install -e . -c constraints/recommended.txt`（`torch==2.8.0` を固定）を実行します。通常厄介な依存である `WeTextProcessing` → `pynini==2.1.6` は `cp312` の prebuilt manylinux wheel で入るため、OpenFst をソースビルドしません。モデルは**インプロセス**でロードされ（別バックエンド不要）、初回リクエスト時に `rednote-hilab/dots.tts-base` から約 9.5GB をダウンロードします（ungated、`HF_TOKEN` 不要）。

dots.tts は本質的に**ゼロショット voice cloning** モデルで、公開チェックポイントには組み込みのデフォルト話者がありません。`voice` パラメータは以下を公開します:

| voice | 説明 |
|---|---|
| `default` | 参照なし＝ランダム話者サンプリング。安定した単一話者は fine-tune 済みチェックポイントでのみ意味を持ち、base/SOAR/MF では声色が毎回ランダムになります。 |
| `clone` | `--dots-tts-prompt-wav` からゼロショット cloning。`--dots-tts-prompt-text` も指定すると **continuation cloning**（参照音声＋書き起こし、推奨）、未指定なら **x-vector のみの cloning**（話者埋め込みから音色を推定）。参照 wav 未設定なら 4xx を返します。 |

`--dots-tts-language` はモデル側の言語タグ（`none` / `auto_detect` / `EN`・`JA` 等のコード）を制御します。既定の `auto_detect` は入力テキストから推定し、日英混在でも良好に動作します。チューニング: `--dots-tts-num-steps`（flow-matching ステップ数、既定 10）、`--dots-tts-guidance-scale`（CFG、既定 1.2）、`--dots-tts-speaker-scale`（既定 1.5）。出力は 48 kHz。

`--dots-tts-hf-model` で 3 つのチェックポイントを切り替えられます（いずれも 2B / Apache-2.0）:

| repo | バリアント | 備考 |
|---|---|---|
| `rednote-hilab/dots.tts-base` | Pretrain | 既定 |
| `rednote-hilab/dots.tts-soar` | Self-Corrective Alignment | 話者類似度・安定性が高い |
| `rednote-hilab/dots.tts-mf` | MeanFlow 蒸留 | NFE=4 で最速（CFG が student に融合済み） |

**ライセンス**: コード・重みともに **Apache-2.0**（商用 OK）。LLM backbone は Qwen2.5-1.5B-Base 由来。上流のモデルカードは、高品質なゼロショット cloning をなりすまし・詐欺・偽情報に使わないこと、AI 生成音声であることを明示することを求めています。

### LFM2.5-Audio-JP

Liquid AI の [LFM2.5-Audio](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP) の日本語特化版です。専用 TTS ではなく **end-to-end のマルチモーダル音声・テキストモデル**で、LFM2.5-1.2B backbone + FastConformer audio encoder + RQ-transformer（離散音声トークン生成）+ 軽量な LFM2 ベース audio detokenizer（Mimi codec、8 codebooks、24 kHz）で構成されます。音声対話・ASR・TTS が可能で、本ラッパーは **TTS パス**のみを使います。

ラッパーは [`liquid-audio`](https://github.com/Liquid4All/liquid-audio) ライブラリを **Python 3.12 venv** に導入し（`pip install liquid-audio`、`torch>=2.8` を固定）、モデルを**インプロセス**でロードします（`LFM2AudioModel` / `LFM2AudioProcessor`、`device="cuda"`、bf16）。`flash-attn` は**任意**で、未導入時は torch SDPA に自動フォールバックするため導入しません。初回リクエスト時に `LiquidAI/LFM2.5-Audio-1.5B-JP` から重みをダウンロードします（ungated、`HF_TOKEN` 不要）。

TTS は **sequential generation** を使います。system prompt（`Perform TTS in japanese.`、`--lfm2-audio-jp-system-prompt` で変更可）がタスクを選択し、user ターンにテキストを渡し、assistant ターンの audio フレーム（`numel == 8`、Mimi codebook ごとに 1 要素）を集めて 24 kHz 波形に detokenize します。終端の end-of-audio フレーム（コード `== 2048`）は decode 前に除去します（detokenizer は `[0, 2047]` のコードのみ受け付けるため）。

`voice` パラメータは `default`（内蔵の日本語ボイス1種）のみです。**参照音声 / voice cloning は非対応**です（英語 base モデル `LiquidAI/LFM2.5-Audio-1.5B` は US/UK の named voice を4種持ちますが、本 JP モデルは日本語1ボイス）。チューニング: `--lfm2-audio-jp-max-new-tokens`（既定 1024。text+audio トークン合計をカウント、audio は ~12.5 frames/sec）、`--lfm2-audio-jp-audio-temperature`（0.8）、`--lfm2-audio-jp-audio-top-k`（64）。

**ライセンス**: コード・重みは **LFM Open License v1.0** です。年商 **USD 10M 未満**の組織は商用利用可、超過する場合は Liquid AI の別途商用ライセンスが必要です（適格な非営利団体は研究目的で免除）。同梱の **audio encoder は Apache-2.0**（NVIDIA NeMo 由来）、**audio codec（Mimi）は CC-BY-4.0**（Kyutai）です。ライセンスは規約違反時に終了し、特許訴訟による終了条項も含みます。

### Magpie-TTS

NVIDIA の [Magpie-TTS v2607](https://huggingface.co/nvidia/magpie_tts_multilingual_357m) は、5種類の話者で12言語を読み上げます。CUDA GPU 上で NeMo Speech の TTS 推論を実行し、[NanoCodec](https://huggingface.co/nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps) で 22.05 kHz のモノラル PCM WAV に変換します。

言語は `MAGPIE_TTS_LANGUAGE` または `--magpie-tts-language` で指定します。選べる値は `ar`、`de`、`en`、`es`、`fr`、`hi`、`it`、`ja`、`ko`、`pt`、`vi`、`zh` で、初期値は `ja` です。`ar` は現代標準アラビア語、`pt` はブラジルポルトガル語です。テキスト正規化を無効にする場合は `--no-magpie-tts-text-normalization` を指定します。

リクエストの `voice` には `aria`、`jason`、`john`、`leo`、`sofia` を指定できます。省略時または `default` の場合は、起動時に設定した話者（初期値は Sofia）を使います。5種類とも英語を母語とする話者のため、他の言語でも英語の発音の特徴が残る場合があります。公開モデルはゼロショット音声クローンに対応していません。`speed` は 1.0 を指定してください。

Colab L4 では NeMo と `pyopenjtalk` のインストールを含め、初回起動に約235秒かかりました。稼働中の VRAM 使用量は約 3.9 GB でした。公開 `trycloudflare` URL から、Sofia と Jason の日本語音声が 22.05 kHz WAV で返ることを確認しました。`clone` は HTTP 400 を返しました。日本語以外の言語と T4 での動作は未検証です。

NeMo Speech のコードは Apache 2.0 です。Magpie-TTS と NanoCodec の重みは、各ライセンスの条件に従って商用利用できます。重みを再配布する場合は、該当するライセンスと NVIDIA の帰属表示が必要です。 [Magpie-TTS のライセンス](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) [NanoCodec のライセンス](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf)

### Ming-3.0-TTS

[Ming-3.0-TTS](https://github.com/inclusionAI/Ming-3.0-tts/blob/c88c023ea6ccc08fd1e7a1d289cb6246c21deff1/README.md) は inclusionAI の [0.5B モデル](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B/blob/ffd36ab5764c39c7e5565dfed66a3aeeced58ab9/README.md)を使い、7言語の音声を 44.1 kHz のモノラル WAV（16 ビット PCM）で返します。BF16 に対応した CUDA GPU が必要です。`speed` は 1.0 固定です。

日本語の初期設定は `MING3_TTS_LANGUAGE_ID="ja"` です。リクエストごとに `language_id` で変更できます。日本語（`ja`）、韓国語（`ko`）、ドイツ語（`de`）、フランス語（`fr`）、スペイン語（`es`）には `MULTILINGUAL`、中国語（`zh`）と英語（`en`）には `TTS` を使います。`TEST_TEXT` も選んだ言語に合わせてください。

`voice="default"` は参照音声を使いません。`voice="clone"` を使うには、起動前に Colab 上の WAV のパスを `MING3_TTS_PROMPT_WAV` に、書き起こしを `MING3_TTS_PROMPT_TEXT` に指定します。両方とも未設定で `clone` をリクエストすると HTTP 400 を返します。`voice` を省略すると `MING3_TTS_DEFAULT_VOICE`（初期値は `default`）の設定を使います。

専用の Python 3.11 環境に PyTorch と torchaudio 2.6.0（CUDA 12.4）、Transformers 4.46.3 をインストールします。FlashAttention の追加パッケージは使わず、PyTorch の SDPA を使います。pynini によるテキスト正規化は無効です。数字や単位の読みを指定したい場合は、読み方を文字で入力してください。

Colab の L4 で、公開 `trycloudflare` URL 経由で確認しました。VRAM 使用量は約 3.2 GiB、起動は約80秒でした。日本語と英語は、`default` と `clone` のどちらでも 44.1 kHz WAV が返りました。生成には音声1秒あたり約3秒かかりました。短い文では、Whisper large-v3-turbo の書き起こしが同音異字を除いて入力文と一致しました。参照音声なしで文語調の長文を読ませると、数か所の読み間違いがありました。韓国語、ドイツ語、フランス語、スペイン語、中国語は未検証です。

### Ming-omni-TTS

inclusionAI の [Ming-omni-tts](https://github.com/inclusionAI/Ming-omni-tts) の **16.8B-A3B** チェックポイントです。Mixture-of-Experts の音声言語モデル（active ~3B パラメータ）で、独自の 12.5 Hz 連続トークナイザ + DiT（diffusion-transformer）音響ヘッド（44.1 kHz codec）で構成されます。zero-shot voice cloning、自然言語による voice design、感情・方言・話速の制御、さらに BGM 付き音声生成や TTA まで対応し、中国語（広東語含む）と英語に強みがあります。デフォルトモデル: `inclusionAI/Ming-omni-tts-16.8B-A3B`。

**ハードウェア**: 16.8B チェックポイントは bf16 で **~34GB** あるため、**Google Colab A100（40GB）必須**です。L4（24GB）には載りません。（上流には軽量な `inclusionAI/Ming-omni-tts-0.5B` もあり `--ming-omni-tts-hf-model` で選択できますが、本ラッパーは 16.8B-A3B をデフォルト・検証対象とします。）

ラッパーは上流の GitHub リポジトリを clone し、**Python 3.10 venv** を `torch==2.6.0`（上流 `requirements.txt` に準拠）で構築します。MoE backbone には **`grouped_gemm`** が必要で、これは導入時にその torch に対してソースからビルドされます。**FlashAttention** はソースビルドせず、`cu12torch2.6 cp310` のビルド済み wheel を導入します（上流はコメントアウトしています）。`campplus.onnx` の話者埋め込み抽出のため `onnxruntime` も追加します。モデルは**インプロセス**でロードし（別バックエンドなし）、MoE トークナイザ（`tokenization_bailing.py`）とモデリングコード（`modeling_bailingmm.py`）がリポジトリ直下にあるため、uvicorn の cwd をリポジトリルートに設定して起動します。初回リクエスト時に `inclusionAI/Ming-omni-tts-16.8B-A3B` から ~34GB をダウンロードします（ungated、`HF_TOKEN` 不要）。

`voice` パラメータ:

| voice | 挙動 |
| --- | --- |
| `default` | 内蔵ボイス（zero speaker-embedding、参照音声なし）。 |
| `clone` | `--ming-omni-tts-prompt-wav`（任意で `--ming-omni-tts-prompt-text` に参照音声の書き起こし）からの zero-shot cloning。prompt wav 未設定なら 4xx を返します。 |

チューニング: `--ming-omni-tts-max-decode-steps`（既定 200）、`--ming-omni-tts-cfg`（guidance scale、既定 2.0）、`--ming-omni-tts-sigma`（既定 0.25）、`--ming-omni-tts-temperature`（既定 0.0）。テキスト正規化はスキップします（上流は MoE チェックポイントでは非対応と明記）。出力は 44.1 kHz です。

**プロンプト駆動の制御。** Ming はマルチタスクモデルなので、ラッパーは prompt / instruction 制御も公開します（すべて任意。空のままなら従来の `default`/`clone` 挙動）:

| 制御 | フラグ | 効果 |
| --- | --- | --- |
| タスク | `--ming-omni-tts-task` | `speech`（既定）/ `music` / `tta`（効果音）。`music`/`tta` では `input` テキストは**説明文**になり、decode 値が上流推奨（cfg 4.5 / sigma 0.3 / temperature 2.5）に切り替わります。 |
| スタイル | `--ming-omni-tts-style` | 自然言語による声デザイン → instruction キー `风格`。例: `温柔自然的年轻女性声音`（優しい女性の声）。参照音声なしで男性/女性/ASMR 等を指定する手段。 |
| 感情 | `--ming-omni-tts-emotion` | instruction キー `情感`（例: `高兴`）。 |
| 方言 | `--ming-omni-tts-dialect` | instruction キー `方言`（例: 広東語 `广粤话`）。 |

instruction キーは中国語で、説明文も**中国語で書くのが最も安定**します。これらは `/v1/audio/speech` の body の `task` / `style` / `emotion` / `dialect` フィールドでリクエスト単位の上書きも可能（`null`/未指定なら起動時の既定値にフォールバック）なので、`input`/`voice` だけ送る標準的な OpenAI クライアントには影響しません。

**ライセンス**: コードは **MIT**（[GitHub リポジトリ](https://github.com/inclusionAI/Ming-omni-tts)）、重みは **Apache-2.0**（[HF モデルカード](https://huggingface.co/inclusionAI/Ming-omni-tts-16.8B-A3B)）。いずれも商用利用可です。高品質な zero-shot cloning が可能なモデルである以上、なりすまし・詐欺・偽情報への利用は上流の規約で禁止されています。

### DramaBox

[resemble-ai/DramaBox](https://github.com/resemble-ai/DramaBox) の Resemble AI による「ディレクション可能」な表現力豊か TTS です。Lightricks の LTX-2.3（音声専用 branch）を IC-LoRA で fine-tune し、テキストエンコーダに Gemma 3 12B を採用。英語プロンプトの中で感情・ペーシング・笑い声・ため息などのパラ言語的要素を直接ディレクション可能。ボイスクローンは 10 秒以上の参照音声で動作します。

**ハードウェア**: VRAM ~24GB ピークが必要なため、**Google Colab A100（40GB）必須** です。T4 / V100 ではモデルのホスト不可。

ラッパーは上流の GitHub repo を clone し、`requirements.txt`（`torch==2.8.0`、`pydantic==2.10.6`、`bitsandbytes`、`resemble-perth` など）をインストール、FastAPI app から `<repo>/src` と `<repo>/ltx2` を sys.path に挿入してモジュール解決します。初回起動時に `ResembleAI/Dramabox` から約 8.5GB、加えて `unsloth/gemma-3-12b-it-bnb-4bit` の snapshot をダウンロードします。

プロンプトはディレクター指示風の英語が推奨です。例:

```
A woman speaks warmly, "Hello, how are you today?" She laughs, "Hahaha, it is so good to see you!"
```

`voice` パラメータ:

| voice | 説明 |
|---|---|
| `default` | プリセット `--dramabox-default-ref-voice`（デフォルト `female_american`）を使用。 |
| `clone` | 音声クローン。`--dramabox-prompt-wav` を指定したときのみ有効（10秒以上推奨）。 |
| `<preset_name>` | `DramaBox/assets/voices/` 同梱プリセット: `female_american`、`female_shadowheart`、`male_arnie`、`male_conan`、`male_harvey_keitel`、`male_old_movie`、`male_petergriffin`、`male_samuel_j`。 |

**ウォーターマーク**: 生成された音声には常に Resemble の **Perth** 不可聴ウォーターマーカー（`perth.PerthImplicitWatermarker`）が埋め込まれます。これは上流の設計通り保持しています（除去禁止）。人間の聴覚では判別できませんが、Resemble のツールで AI 生成音声として検出できます。

**ライセンス警告（重要）:** コード・重みとも **LTX-2 Community License Agreement**（Lightricks）で配布されており、Apache 2.0 / MIT / Llama Community License よりも実質的に厳しいです:

- 非商用は自由、年商 1,000 万米ドル未満の組織も商用可ですが、それを超える組織は Lightricks から有償ライセンスの取得が必要。
- **非競合条項**: モデルや派生物を使って競合モデルを学習させたり、Lightricks の提供と直接競合する製品を構築することは禁止。
- 派生物を再配布する場合、同じライセンス（使用制限・acceptable use policy 含む）を継承する必要あり。
- Acceptable use 制限は広範: 同意のないディープフェイク・なりすまし禁止、AI 生成であることを開示しない使用禁止、誤情報禁止、医療助言禁止、自動法的判断禁止、軍事 / 武器 / マルウェア用途禁止 など。

本リポジトリは Colab での個人・研究用途の評価ラッパーです。LTX-2 Community License が自身の用途に適合するかは利用者の責任で確認してください。

### Scenema

Scenema AI による zero-shot な表現力豊か / 演技指向 TTS です（[ScenemaAI/scenema-audio](https://github.com/ScenemaAI/scenema-audio)）。音声 diffusion transformer は Lightricks の LTX-2（22B 音声 + 映像モデル）から抽出した派生で、テキスト条件付けに Gemma 3 12B IT、声色変換に SeedVC、クリーン化に MelBandRoFormer を組み合わせています。最大の特徴は「演技」で、英語の自由記述で声色を描写すると、意図・ペーシング・息遣い・感情アークまで含めて発話します（参照話者が録音した感情でなくても再現可能）。

**ステータス: Colab 未検証**。インストール / 配線 / API レイヤ（installer・app・voice プリセット・XML pass-through）は一通り実装済みですが、Scenema のテキストエンコーダは **HF gated な Gemma 3 12B IT** です。`HF_TOKEN` の設定と Google の Gemma Terms of Use 同意は本リポのデフォルト検証ワークフローの範囲外のため、Colab A100 での E2E 検証は保留しています。実際に Colab で動かしたい場合は、以下のセットアップを利用者側で行ってください。動作確認できた方からの trycloudflare ログ付き Issue / PR は歓迎です。

**起動前のセットアップ:**

1. Hugging Face にサインインし、[google/gemma-3-12b-it](https://huggingface.co/google/gemma-3-12b-it) モデルカードの「Acknowledge license」で Gemma Terms of Use に同意。
2. https://huggingface.co/settings/tokens で **Read** スコープのトークンを発行。
3. [Hugging Face のトークンが必要なエンジン](#hugging-face-のトークンが必要なエンジン)の手順で、2 のトークンを環境変数 `HF_TOKEN` に設定。

未設定で起動すると lifespan の `snapshot_download("google/gemma-3-12b-it")` が `401 Unauthorized` で失敗し、`AudioProcessor` が ready にならず `/v1/audio/speech` は 503 を返します。

**ハードウェア**: **Colab A100（40GB）必須**。本ラッパーは INT8 音声 transformer + NF4 Gemma プロファイル（常駐 VRAM ~13GB）を使用し、24GB GPU でも動作・40GB なら余裕。T4 / V100 ではモデルのホスト不可。初回起動時に合計約 38GB（audio transformer 約 5GB + pipeline 約 7GB + Gemma 3 12B 約 24GB + SeedVC 約 1.6GB + BigVGAN v2 + Whisper Small）をダウンロードします。

**OpenAI API へのマッピング**: 本リポジトリは Scenema を標準の `/v1/audio/speech` エンドポイントとして公開します。Scenema のネイティブ入力は `<action>` 演技指示を含む構造化 `<speak>` XML なので、入力方法は 2 通り対応します:

1. **プレーンテキスト**（デフォルト）: `input` は `<speak voice="<プリセット description>" gender="<gender>">…</speak>` で自動的にラップされます。`voice` パラメータはプリセット名から description を引き、プリセット名でなければ文字列をそのまま voice description として使用します。OpenAI SDK クライアントはこの形式で利用します。
2. **XML pass-through**（上級）: `input` が `<speak` で始まる場合、文字列はそのまま Scenema に渡されます。`<action>angry shout</action>` / `<sound>thunder</sound>` / 複数セグメントによる演技指示を活用できます。

`voice` パラメータ:

| voice | 説明 |
|---|---|
| `default` | 落ち着いた英国訛りの男性ナレーター（ベースライン中性ボイス）。 |
| `warm_male` | 温かみのある中年男性ナレーター。深いがやわらかいトーン。 |
| `smoky_female` | スモーキーで低音域の女性ボイス。親密で告白的なトーン。 |
| `child_girl` | 明るく息せき切った 6 歳の女の子。 |
| `elderly_male` | 渋い高齢男性の語り手。深いバリトン。 |
| `elderly_female` | 70 代女性の柔らかいアルト。 |
| `clone` | ゼロショット音声クローン。`--scenema-prompt-wav` 指定時のみ有効（10〜20 秒、感情変化のある参照音声推奨）。 |
| `<任意の文字列>` | そのまま Scenema の voice description として使用（例: `"Male, mid 60s. Deep baritone with gravel. Slight Southern American inflection."`）。 |

**ライセンス警告（重要）**: コードは MIT ですが、**音声 transformer の重みは LTX-2.3 派生のため LTX-2 Community License Agreement**（Lightricks）が継承されます — DramaBox と同じ制約の強いライセンスです。Gemma 3 12B IT は別途 Gemma Terms of Use（Google）の対象です。両方を自身の用途に対して遵守できるかは利用者の責任で確認してください。Acceptable use 制限は広範（なりすまし / ディープフェイク / 偽情報 / 軍事 / 医療助言など禁止）。

### MioTTS

[Aratako/MioTTS-Inference](https://github.com/Aratako/MioTTS-Inference) は LLM ベースの TTS です。汎用 LLM backbone（既定は [`Aratako/MioTTS-1.7B`](https://huggingface.co/Aratako/MioTTS-1.7B)、`Qwen/Qwen3-1.7B-Base` のファインチューン）が **MioCodec** トークンを 25 Hz で自己回帰生成し、codec が 44.1 kHz 音声へデコードします。フレームレートが低い（秒あたりのトークン数が少ない）ことが高速合成の理由です。

**本リポジトリでの構成（3 プロセス）**: MioTTS のクライアントは OpenAI 互換の `/v1/chat/completions` サーバへ問い合わせ、モデルに埋め込まれた chat template に依存します。upstream はその役割に `llama-server -hf …` または `vllm serve …` を案内していますが、**Linux 向けのプリビルド CUDA `llama-server` バイナリは配布されていない**ため、本リポジトリでは GGUF（`Aratako/MioTTS-GGUF`、既定 `MioTTS-1.7B-Q8_0.gguf`）を**プリビルドの [`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python) CUDA wheel**（`--miotts-llama-cuda`、既定 `cu124` — Colab の CUDA に合わせて `cu121`〜`cu125`）で host します。続いて `run_server.py`（MioCodec を読み込みトークンをデコードする合成バックエンド）を起動し、その `/v1/tts` を OpenAI 互換 `/v1/audio/speech` にプロキシします。プロキシは合成の `timings` と `token_count` を `x-miotts-timings` / `x-miotts-token-count` レスポンスヘッダーとして返し、速度を観測できるようにしています。

**音声**: `default` は `--miotts-default-preset`（既定 `jp_female`）で選んだ同梱プリセットを使用します。`voice` にプリセット名（`jp_female` / `jp_male` / `en_female` / `en_male`）を直接渡すこともできます。自分の話者を使う場合は `--miotts-prompt-wav` を設定し `voice="clone"` を指定してください（参照音声はその場でエンコードされます）。サンプリングは `--miotts-temperature` / `--miotts-top-p` / `--miotts-repetition-penalty` / `--miotts-max-tokens` で調整できます（既定値は upstream の `DefaultLLMParams` に一致）。

ライセンス: コードは **MIT**、既定の **MioTTS-1.7B** 重みは **Apache 2.0**（ベースモデル `Qwen3-1.7B-Base` も Apache 2.0）、**MioCodec** も **Apache 2.0** で、いずれも商用利用可能です。**ただし同梱のデフォルトプリセット（`jp_female` / `jp_male` / `en_female` / `en_male`）は T5Gemma-TTS および Google Gemini 2.5 Pro TTS 由来のため、これらで合成した音声は商用利用できません。** 商用利用する場合は `voice="clone"` で自分の音声をクローンしてください。なお GGUF/HF 重みのライセンスはモデルサイズで異なり（Apache 2.0 は 0.6B と 1.7B のみ — ライセンス表参照）、`--miotts-gguf-file` を別サイズに変更すると適用される重みライセンスも変わります。

### Vyvo-Multilingual

Vyvo の 0.9B の LLM ベース TTS です。`Qwen3-0.6B` backbone が **kyutai/mimi** の音声トークン（32 codebook）を自己回帰生成し、Mimi codec が 24 kHz 音声へデコードします。独立した上流パッケージは無く、推論はモデルカードの `transformers` スニペットそのものなので、本リポジトリでは in-process で実行します（Python 3.12 venv に `torch==2.9.1+cu128` / `transformers==5.0.0` を導入）。いずれの checkpoint も ungated で `HF_TOKEN` 不要です。

**checkpoint**（`--vyvo-hf-model` で選択）:

- [`Vyvo/Vyvo-Multilingual-v0.1`](https://huggingface.co/Vyvo/Vyvo-Multilingual-v0.1)（既定）— **英語 + 日本語**、重みは **Apache-2.0**。実際には日本語の品質は限定的です（ターゲット言語に合った日本語の参照音声を使ってください）。
- [`Vyvo/Vyvo-Multilingual-EN-FT-v0.1`](https://huggingface.co/Vyvo/Vyvo-Multilingual-EN-FT-v0.1) — base の **英語専用**ファインチューン（単一の表現力ある話者、英語の品質が高い）、重みは **MIT**。base の派生であり**新世代モデルではありません**。アーキテクチャ・トークンレイアウト・Mimi codec が完全に同一なので、同じラッパーがそのまま動作します。
- [`Vyvo/Vyvo-Multilingual-JA-FT-v0.1`](https://huggingface.co/Vyvo/Vyvo-Multilingual-JA-FT-v0.1) — base の **日本語専用**ファインチューン（単一話者）、重みは **MIT**。EN-FT と同様に base の派生であり**新世代モデルではなく**、アーキテクチャ・トークンレイアウト・Mimi codec は同一です。**注意: 当方の Colab 検証では、この checkpoint で正常な品質の日本語生成を確認できませんでした（下の検証メモ参照）。日本語には base checkpoint の利用を推奨します。**

**音声**: いずれの checkpoint も**内蔵スピーカーを持たない**ゼロショットクローンモデルで、各リクエストに参照音声 *と* その書き起こしの両方が必要です。`--vyvo-prompt-wav` と `--vyvo-prompt-text` の両方を設定し、`voice="clone"`（`voice="default"` も同じ経路）で呼び出してください。未設定の場合は GPT-SoVITS と同様に 4xx を返し、ランダム音声へ暗黙にフォールバックすることはありません。書き起こしは音声と一致している必要があります（上流いわく、書き起こし無しのクローンは短い無関係な断片に崩壊します）。サンプリングは `--vyvo-temperature` / `--vyvo-top-p` / `--vyvo-repetition-penalty` / `--vyvo-max-new-tokens` / `--vyvo-min-new-tokens` で調整できます（既定値はモデルカード準拠: 0.7 / 0.9 / 1.1 / 9600 / 960）。クローンに使う参照音声は、権利のあるもの（話者の同意）のみを使用してください。

Colab T4 で確認済み: エンジン・`/v1` エンドポイント・trycloudflare トンネルが起動し、合成は公開URL経由で end-to-end に有効な 24 kHz WAV を返します（base / EN-FT は英語、**base** は日本語）。base checkpoint はクロスリンガルクローン（日本語の参照声で英語を発話）にも対応します。

**当方の検証では、`Vyvo-Multilingual-JA-FT-v0.1` checkpoint から正常な品質の日本語出力を確認できませんでした。** 既定のサンプリング設定では、生成したゼロショットクローンが使える発話になりませんでした（出力が非常に短い・低有声率・非音声になりがちで、きれいに終了せずトークン上限まで生成し続けて非常に遅くなる）。英語の男性参照音声でも、クリーンな日本語の男性参照音声（FLEURS, CC-BY-4.0）でも同様で、`--vyvo-temperature` を 0.3 に下げても当方の環境では結果は変わりませんでした。原因は特定できておらず、これはモデル側の問題が確認されたというより、当方の検証上の限界です。現時点では、日本語には base checkpoint を推奨します。

なお T4 での自己回帰生成は遅く（1文あたり約100秒。JA-FT が崩壊する場合はさらに大幅に遅延）、対話的な用途には L4 / A100 を推奨します。

ライセンス: コードは **Apache-2.0**、重みは **Apache-2.0**（`Vyvo-Multilingual-v0.1`）または **MIT**（`Vyvo-Multilingual-EN-FT-v0.1`・`Vyvo-Multilingual-JA-FT-v0.1`）で、いずれも商用利用可です。ただし推論では常に **kyutai/mimi** コーデックを読み込みます。これは **CC-BY-4.0** で、商用利用は可能ですが **Kyutai への帰属表示が必要**です。下記のライセンス表も参照してください。

### speech.cpp

[nyosegawa/speech.cpp](https://github.com/nyosegawa/speech.cpp) は Qwen3-TTS と Irodori-TTS v4.1 を [ggml](https://github.com/ggml-org/ggml) 上の C++ に移植したもので、ビルド済みの実行ファイル `speech` 1つで動きます。`speech serve` 自体が OpenAI の `POST /v1/audio/speech` に応答します。このラッパーは、固定したリリース（`--speech-cpp-version`、既定 `0.8.6`）を上流の `install.sh` で入れ、選んだ GGUF を `speech pull` で取得し、`speech serve` を `127.0.0.1` で起動して、その前にいつものポートで薄い FastAPI のプロキシを置きます。プロキシはこのリポジトリの `default` / `clone` の voice を変換し、そのほかの speech.cpp のリクエストオプション（`seed`・`steps`・`language` など）はそのまま渡します。speech.cpp 側の Host チェックに `trycloudflare` からのリクエストが当たらないようにする役目もあります。

既存の `Qwen3-TTS` や `Irodori-TTS*` のエンジンは公式の Python / PyTorch ランタイムで動かしています。このエンジンは推論用の Python パッケージを入れず、ビルドもせず、量子化した GGUF を読むので、起動が速く、メモリも少なく済みます。そのかわり移植版です（上流は各段の出力を公式実装と照合しています）。

**GPU について。** Colab には NVIDIA のドライバはありますが、Vulkan の ICD が登録されていません。GPU ランタイムでは `libvulkan1` が入っていることを確かめ、NVIDIA の ICD が登録されていなければ、ドライバの `libEGL_nvidia.so.0` を指す `/etc/vulkan/icd.d/nvidia_icd.json` を書きます（ディスプレイの無い Colab では `libGLX_nvidia.so.0` だと Vulkan のインスタンスを作れません）。これでインストーラが Vulkan 版を選びます。どこかで失敗した場合は CPU で動きます（`--speech-cpp-no-vulkan` で CPU 版に固定できます）。リリース版は glibc 2.34 以上（検証に使った Colab の L4 ランタイムは 2.39）と、AVX2 / FMA / F16C のある CPU が必要です。

| `--speech-cpp-model` | サイズ（既定の型） | 言語 | voice |
|---|---|---|---|
| `qwen3-tts-0.6b`（既定） | 1.21 GB、Q8_0 | 日本語を含む10言語 | `default`（= `--speech-cpp-qwen3-speaker`、既定は `ono_anna`）、または `aiden`・`dylan`・`eric`・`ono_anna`・`ryan`・`serena`・`sohee`・`uncle_fu`・`vivian`。クローン不可。`speed` は 1.0 のみで、`instructions` は受け付けない |
| `qwen3-tts-1.7b` | 2.29 GB、Q8_0 | 同上 | 同上。`instructions`（話し方の指示）に従う |
| `irodori-tts-mf` | 1.92 GB、F16 | 日本語 | `default`: 声はモデルが選び、`instructions`（VoiceDesign のキャプション）で声を言葉で指定できる。`clone`: `--speech-cpp-prompt-wav` の参照 WAV（120 秒まで、書き起こし不要）。4 ステップ |
| `irodori-tts` | 1.91 GB、F16 | 日本語 | `irodori-tts-mf` と同じ。`--speech-cpp-steps` を指定しなければ 40 ステップ（上流のベンチマークは 16） |

`--speech-cpp-instructions` は、リクエストに `instructions` が無いときの既定のキャプションです（Irodori-TTS と `qwen3-tts-1.7b` のみ）。参照 WAV を設定せずに `voice="clone"` を指定した場合と、Qwen3-TTS で `clone` を指定した場合は HTTP 400 を返します。出力は 16bit モノラルの WAV（Qwen3-TTS は 24 kHz、Irodori-TTS は 48 kHz）で、`response_format="pcm"` にすると生成しながら PCM を流します。MP3 / Opus / AAC / FLAC には変換しません。

**透かしについて。** speech.cpp の Irodori-TTS は SilentCipher の透かしを付けません（上流のドキュメントに未対応と書かれています）。このリポジトリのほかの `Irodori-TTS*` エンジンと違い、**このエンジンの Irodori-TTS で作った音声には透かしが付きません。** Irodori-TTS v4.1 の重みは MIT で、モデルカードに透かしを必須とする記述はありませんが、倫理面の制限は残ります。本人の同意なく声を複製しないこと、ディープフェイクや人を欺く音声を作らないことを守ってください。Qwen3-TTS はどちらのランタイムでも透かしはありません。

**Colab での確認（L4、speech.cpp 0.8.6）。** NVIDIA の EGL を ICD にすると、サーバは `Vulkan0`（NVIDIA L4）で動きます。使える ICD が無い同じランタイムでは CPU で動きます。時間はサーバ自身のログで、6〜7 秒ほどの1文の値です。

| モデル | デバイス | 最初の音が出るまで | 生成時間 |
|---|---|---|---|
| `qwen3-tts-0.6b` | Vulkan（L4） | 0.06〜0.23 秒 | 5.8 秒の音声を約 1.2 秒 |
| `qwen3-tts-0.6b` | CPU | 0.29〜0.34 秒 | 7.1 秒の音声を約 11 秒 |
| `irodori-tts-mf` | Vulkan（L4） | 0.06〜0.35 秒 | 7〜13 秒の音声を 0.4〜0.8 秒 |
| `irodori-tts-mf` | CPU | 1.84 秒 | 7.1 秒の音声を 15.8 秒 |

公開した `trycloudflare` の URL 経由で、`/v1/audio/speech` は HTTP 200 で 24 kHz（Qwen3-TTS）と 48 kHz（Irodori-TTS）の WAV を返しました。`response_format="pcm"` は約 0.5 秒で最初のバイトが届き、参照 WAV なしの `clone` と Qwen3-TTS への `speed` は HTTP 400 を返しました。`seed` を固定したリクエストは、公開 URL 経由でもランタイム内でも同じバイト列の音声になりました。Irodori-TTS の VoiceDesign は、女の子の声を言葉で説明した5パターンの `instructions` で試し、`qwen3-asr-0.6b` で書き起こして確かめました。「ゆっくり」話すよう頼むキャプションでは、試したどの seed でも文のあとに余計な言葉が付きました。同じキャプションから「ゆっくり」を外すと、文どおりに読みました。キャプションには声の特徴を書き、遅い話し方は指定しないでください（`speed` パラメータは今回の確認に含めていません）。

ライセンス: speech.cpp のコードは MIT。Qwen3-TTS の重み（と `sakasegawa/*-GGUF` の変換版）は Apache-2.0。Irodori-TTS v4.1-Small / Small-MF の重みと、GGUF に含まれる Semantic-DACVAE-Japanese-32dim コーデックは MIT です（コーデックは Meta の Apache-2.0 の `facebook/dacvae-watermarked` から派生）。

### Drama-3-Japanese-v2

[Drama-3-Japanese-v2](https://huggingface.co/Aratako/Drama-3-Japanese-v2/blob/32612a380cceede02ef940b89c48e32336ac5d40/README.md) は Fish Audio Drama 3 を日本語向けに追加学習したモデルです。[GGUF 版](https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-v2-speech-cpp-gguf/blob/98e5763128de015487fe2fffe2df8c531bae6a31/README.md)を使い、初回に speech.cpp v0.20.2 と ggml v0.27.0 に配布元のパッチを当てて CUDA でビルドします。モデルとパッチは SHA256SUMS.txt で照合します。ビルド条件が同じなら次回も実行ファイルを使えます。

**Built with Fish Audio**。公開 URL は自分だけで使い、他人に共有しないでください。第三者が自分の文章や音声を送って合成できるサービスの提供には、有償・無償を問わず Fish Audio との別途書面契約が必要です。

`DRAMA3_V2_MODEL` の初期値は `PRQ2_G16`（14.31 GB）です。配布元の測定では VRAM 使用量は 16.05 GiB でした。`PRQ3_G16`（18.33 GB）は 20.40 GiB で、L4 では空きメモリに余裕がありません。

- `voice="default"` は参照音声を使いません。`voice_caption` で声質を、`style_caption` で話し方を指定します。たとえば `[voice: 低く柔らかい声][style: ゆっくり丁寧に]おはようございます。` のように本文の先頭にも書けます。キャプションの中に角括弧や改行は使えません。v1 の日本語タグは使えません。
- `voice="clone"` には、起動時に Colab 上の WAV のパスを `DRAMA3_V2_PROMPT_WAV` に、書き起こしを `DRAMA3_V2_PROMPT_TEXT` に指定します。話し方は指定できますが、声質のキャプションとは併用できません。リクエストに音声データやパスは指定できません。
- `voice` を省略すると `DRAMA3_V2_DEFAULT_VOICE`（初期値は `default`）を使います。キャプションの初期値は `DRAMA3_V2_VOICE_CAPTION` と `DRAMA3_V2_STYLE_CAPTION` です。リクエストで空文字を指定すると、その項目の初期値を解除できます。

出力は WAV のみで、`speed` は 1.0 固定です。初期設定は `temperature=0.7`、`top_p=0.7`、`top_k=30` です。生成が止まらない場合に備え、`DRAMA3_V2_MAX_SECONDS` でチャンクごとの上限を設定します（初期値 30 秒、1〜90 秒）。長文の音声全体はこの秒数を超えることがあります。入力はキャプション込みで 500 文字までです。超えると HTTP 400 を返すので、文を分けて送ってください。

[利用条件](https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-v2-speech-cpp-gguf/blob/98e5763128de015487fe2fffe2df8c531bae6a31/LICENSE)では、研究・非商用利用に加え、関連会社を含む年間総売上が 50 万米ドル未満の場合に条件付きで商用利用を認めています。本人の同意などの権限を得ずに声を模倣したり、人を欺くためになりすましたり、出力を他の音声生成モデルの学習に使ったりしないでください。

Colab の L4 と `PRQ2_G16` で、公開 `trycloudflare` URL 経由で確認しました。初回起動はダウンロードと CUDA ビルドを含めて約12分、VRAM 使用量は約 15.7 GiB でした。参照なし、声質と話し方のキャプション、`clone`、複数文の長文で 44.1 kHz WAV が返りました。生成には音声1秒あたり約1.5秒かかりました。Whisper large-v3-turbo の書き起こしは、同音異字を除いて入力文と一致しました。`clone` と声質キャプションの併用、リクエストでの参照音声の指定、500文字を超える入力は HTTP 400 を返しました。`PRQ3_G16` は未検証です。

### drama3-small

[pentacoxian-dev/drama3-small-GGUF](https://huggingface.co/pentacoxian-dev/drama3-small-GGUF) は、[Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) を小さくした派生モデルで、日本語と英語を話せます(英語の技術用語が混ざる日本語にも対応)。35B-A3B の MoE バックボーンは、大半の層で 256 個のエキスパートのうち 100 個だけを残し、エキスパートを IQ3_XXS に量子化しています。出力ヘッドも音声トークンだけに絞っていて、GGUF 1ファイルで約 10.5GB です。Fish Audio の公式リリースではなく、Fish Audio が支援・推奨しているものでもありません。Built with Fish Audio.

この GGUF を読み込めるのは、モデルリポジトリの `drama3-small-audiocpp.patch` を当てたコミット `9277495a` の [audio.cpp](https://github.com/JarodMica/audio.cpp) だけです。本家の audio.cpp や llama.cpp では読み込めません。このコミットは audio.cpp のどのブランチにも含まれていないため、インストーラーは SHA を指定して tarball で取得します。そこにパッチを当て、`fish_drama3` だけを実行中の GPU 向けに CUDA でビルドします(`--model-set custom --models fish_drama3`。`--model-set custom` を付けないと、ビルドスクリプトは全モデルをビルドします)。Colab L4 ではビルドに約10分かかります。コミットとモデルのリビジョンを記録したファイルを残すので、同じランタイムで2回目以降に起動するとビルドを再利用し、1分ほどで使えるようになります。重みはリビジョン `4a3078e8` に固定しています(`--drama3-hf-revision`)。起動後は `audiocpp_server` が `127.0.0.1` でモデルを返し、いつものポートで待ち受ける FastAPI のプロキシがその前に立ちます。

**`--drama3-model japanese`。** GGUF を [StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf](https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf) の `drama3-japanese-small-IQ3_XXS-audiocpp.gguf` に切り替えます(リビジョン `cca4c0d8` に固定、`--drama3-japanese-hf-revision`)。これは [Aratako/Drama-3-Japanese](https://huggingface.co/Aratako/Drama-3-Japanese)(Drama 3 を約7万時間の日本語音声で LoRA ファインチューニングしたモデル)を audio.cpp 用に IQ3_XXS で量子化したもので、約 10GB、日本語専用です。同じパッチ済み audio.cpp のビルドで動くため、同じランタイムでモデルを切り替えても、もう一方の GGUF をダウンロードするだけで済みます。モデルカードの推奨は `max_pause_frames` 18、temperature 0.8 / top-p 0.85 / top-k 30 です。このラッパーの既定値は変えていないので、カードの設定で動かしたいときは各フラグで指定してください。同じリポジトリの Q4_K / Q5_K の GGUF と speech.cpp 用ファイルは使いません(Q4_K は Vulkan で約 23GB の VRAM が必要で、L4 には収まりきりません)。ライセンスは同じ Fish Audio Community License v1.0 です。Built with Fish Audio.

| voice | 説明 |
|---|---|
| `default` | 参照音声なし。リクエストごとに話者がランダムに変わります。 |
| `clone` | `--drama3-prompt-wav`(10〜30秒を推奨)の声を複製します。audio.cpp は参照音声の書き起こしを必須にしているため、`--drama3-prompt-text` も指定してください。参照 WAV がないときに `voice="clone"` を指定すると HTTP 400 を返します。 |

話し方は本文で指定します。行頭の角括弧に英語で指示を書く方法(`[softly, whispering as if someone might overhear]`)、`[laughs]` や `[sighs]` などのタグ、`<whisper>...</whisper>` のような範囲指定が使えます。OpenAI の `instructions`(または `--drama3-instructions`)は、プロキシがこの角括弧の指示として行頭に付けます。リクエストに `"voice_ref": {"type": "base64", "data": "<WAV の base64>"}` と `"reference_text"` を入れると、そのリクエストだけ参照音声の声で生成できます(audio.cpp の上限は 5MiB)。公開 URL は知っている人なら誰でもアクセスできるので、プロキシが audio.cpp に渡すのはサンプリング設定(`seed`、`temperature`、`top_p`、`top_k`、`max_tokens`)と無音関連の設定だけです。サーバー上のパスを指す指定(文字列の `voice_ref`、`previous_takes_file`、複数参照のオプション)は拒否するか、渡さずに捨てます。出力は 44.1kHz モノラルの WAV です。`speed` に 1.0 以外を指定した場合と、`response_format` が `wav` 以外の場合は HTTP 400 を返します。

既定値はモデルカードに合わせています。temperature 0.7、top-p 0.7、top-k 30(`--drama3-temperature` / `--drama3-top-p` / `--drama3-top-k`)で、パッチの pause fix も `max_pause_frames` 10 とリポジトリの `silence_codes.json` で有効にしています(`--drama3-max-pause-frames 0` で無効)。`--drama3-max-tokens`(既定 1024、約47秒)は1回の生成の長さの上限です。モデルカードによると、オフライン生成の VRAM は出力が長いほど増え、30〜40秒の出力では 13〜15GB になります。

**Colab での検証(L4)**
- `bootstrap.py` での起動で、audio.cpp のビルド、モデルの読み込み(VRAM 常駐 約10GB)、公開 `trycloudflare` URL 経由の `/v1/audio/speech` を確認しました。
- 日本語7文(試聴ライブラリの5文に、`[laughs]` / `[sighs]` タグの文とささやき指示の文を加えたもの)を2通りで生成しました。13秒の参照音声を base64 でリクエストに入れてクローンした場合と、`default` の場合です。
  - 参照音声ありでは全文が返り、声の高さも参照音声と同じ範囲に収まりました(F0 の中央値 270〜384Hz、参照音声は 286〜414Hz)。どの文も無音は最長 1.1 秒でした。トンネル経由で参照音声の送信も含めると、1リクエストに音声の長さの 1.4〜1.7 倍の時間がかかりました。
  - `default` では文ごとに話者が変わり(F0 の中央値 185〜326Hz)、7文中2文の途中に 8.7 秒と 9.3 秒の無音が入りました。pause fix はクローン時の音声で調整されているため、この無音を止められませんでした。**短い1文より長いものは、`clone`(または base64 の参照音声)を使ってください。**
- `--drama3-prompt-wav` / `--drama3-prompt-text` を設定した `voice="clone"` も公開 URL 経由で動き、2回目の起動ではビルドを再利用しました。
- 次のリクエストは HTTP 400 になりました。参照 WAV なしの `clone`、未知の voice、パス形式の `voice_ref`、`reference_text` のない base64 の `voice_ref`、`speed`、`response_format="pcm"`。
- 今回の検証では、ASR での読み上げ内容の確認はしていません。

**`--drama3-model japanese` の Colab 検証(L4)。**
- `DRAMA3_MODEL = "japanese"` にした正規のセルで、audio.cpp のビルド、固定コミット + パッチでの Drama-3-Japanese GGUF の読み込み(VRAM 常駐 約10GB、生成中 約10.8GB)、スモークテストを確認し、公開 `trycloudflare` URL も立ち上がりました。
- 公開 URL 経由で、`default` で挨拶・ナレーション・`[囁き]` の3文を生成し、ナレーション音声を base64 の参照音声(`reference_text` 付き)にして別の文をクローン生成しました。4本とも 44.1kHz・約6秒で、無音は最長 1.1 秒、1リクエストは 9〜10 秒でした。faster-whisper(small)の書き起こしは4本とも入力文と一致しました。
- 参照 WAV なしの `clone`、未知の voice、`speed` 1.3、`reference_text` なしの base64 `voice_ref` は HTTP 400 を返しました。
- このモデルで未確認: `--drama3-prompt-wav`(既定モデルと同じコード経路)、長い出力、モデルカード推奨のサンプリング設定と `max_pause_frames` 18。

**ライセンス**: audio.cpp のコードは Apache-2.0 です。重みには **Fish Audio Community License v1.0** が適用されます。
- 研究目的と非商用(個人の趣味、評価やテスト)の利用は無料です。
- 商用利用が認められるのは、年間の売上が 50 万米ドル未満のあいだだけです。
- **第三者が自分で用意したテキストや音声サンプルから音声を作れるようにする Hosted Service は、目的や売上に関係なく Fish Audio との別の書面契約が必要です。** `trycloudflare` の URL は自分だけで使い、サービスとして公開しないでください。
- このモデルを使う製品やサービスには「Built with Fish Audio」の表示が必要です。
- ライセンスは、本人の同意なく特定の人の声をまねること、だます・詐欺・嫌がらせのためのなりすまし、モデルや出力を使って別の音声モデルを学習させることを禁じています。
- モデルカードは透かしや来歴情報を取り除かないことも求めています。このラッパーはどちらも追加・削除しません。

### MeloTTS (現在動作不可)

[myshell-ai/MeloTTS](https://github.com/myshell-ai/MeloTTS) を使う構成ですが、依存パッケージ `tokenizers` のビルドに Rust コンパイラが必要なため、現在の Colab 環境ではインストールに失敗します。

### Style-Bert-VITS2 (現在動作不可)

[litagin02/Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) を使う構成ですが、`setuptools` / `torch` / `scipy` の依存整合性が取れず、現在の Colab 環境では音声合成まで到達できません。

## ライセンス

各エンジンのライセンスは以下の通りです。利用時は各プロジェクトの最新のライセンス条件を必ず確認してください。

| エンジン | コード | モデル重み | 商用利用 | 備考 |
|---|---|---|---|---|
| ACE-Music-V1-Flash | Apache-2.0 | ACE Music v1 Flash Community License（`ACE-Music/ACE-Music-V1-Flash`。言語モデルは Apache-2.0 の `Qwen/Qwen3.5-2B-Base` の派生） | 条件付き | 音楽生成モデル。商用利用は年間売上50万ドルまで無料。**音楽生成を他者にサービスとして提供するには、売上に関係なく別契約が必要**。「[ACE Music](https://acemusic.ai)」の表示が必要。実在の歌手の無断模倣、モデルや出力を使った他の AI モデルの学習は禁止 |
| Audio8-TTS | Apache-2.0 | Apache-2.0 (`Audio8/Audio8-TTS-Preview-0.6b`) | OK | 0.6B多言語Preview、ゼロショットVoice cloning対応。上流NOTICEの帰属表示を維持し、音声クローンには本人の同意が必要 |
| Audio8-TTS | [Apache-2.0](https://github.com/Edge0-AI/Audio8_TTS/blob/master/LICENSE) | [Apache-2.0](https://huggingface.co/Edge0/Audio8-TTS-Realistic-Air/blob/main/LICENSE) (`Edge0/Audio8-TTS-Realistic-Air`) | OK | 追加で選べる 0.6B モデル。日本語を含む23言語に対応。上流の NOTICE にある帰属表示を維持します。 |
| Breeze-TTS-2 | Apache-2.0 | BreezeBlue Research and Non-Commercial License v1.1 | **不可** | 英語/中国語、Voice Design / Clone / Direction対応。公開重み・派生物・セルフホスト出力は非商用限定。有料ホスト出力は別のサービス規約に従う。クローン音声には本人同意が必要 |
| Kokoro | Apache 2.0 | Apache 2.0 | OK | |
| Kokoro-ONNX | Apache 2.0 | Apache 2.0 | OK | NVIDIA による hexgrad/Kokoro-82M の ONNX 再配布。コード・重みとも Apache 2.0 |
| Irodori-TTS | MIT | MIT (v1 / v2 / v3 / v4 / v4.1) | OK | なりすまし・ディープフェイク生成を禁止する倫理規定あり。V3/V4/V4.1 は SilentCipher ウォーターマーク同梱（除去禁止） |
| Irodori-TTS-Anime | MIT (Aratako/Irodori-TTS) | MIT (`phasefield-audio/Irodori-TTS-v4.1-Anime`) | OK | v4.1-Small の非公式な第三者ファインチューニング。元モデルの倫理制限とSilentCipherウォーターマーク処理を継承 |
| Irodori-TTS-Large | MIT (Aratako/Irodori-TTS) | Gemma Terms of Use（`Aratako/Irodori-TTS-v4-Large`および量子化版） | 条件付き | 商用利用は禁止されていない。再配布やHosted Serviceとしての提供ではGemma規約と禁止用途ポリシーへの対応が必要。本人の同意がない声の模倣や誤解を招く音声も禁止。SilentCipherウォーターマークを維持 |
| Irodori-TTS-Lite | MIT | MIT (`kizuna-intelligence/Irodori-TTS-Lite-int4`, `kizuna-intelligence/Irodori-TTS-500M-v3-int4`) | OK | Irodori-TTS 用の int4 量子化ランタイム。Triton カーネル使用のため Linux + CUDA 必須。`fused_int4_linear.py` は OneCompression（Fujitsu Ltd., MIT）からベンダリング |
| Irodori-TTS-MF | MIT (Aratako/Irodori-TTS) | MIT (`Aratako/Irodori-TTS-v4.1-Small-MF`) | OK | 公式の v4.1-Small 高速版。通常 4 回の処理で生成。倫理制限と SilentCipher ウォーターマークを維持 |
| Irodori-TTS-v5 | MIT (Aratako/Irodori-TTS) | MIT (`Aratako/Irodori-TTS-v5-Small`、`Aratako/Irodori-TTS-v5-Small-Quantized`。コーデック `Aratako/Semantic-DACVAE-Japanese-32dim` も MIT) | OK | モデルカードで同意のない声の模倣・ディープフェイク・誤情報を禁止。SilentCipher ウォーターマークを維持 |
| Irodori-TTS-v5-PDD | MIT (Aratako/Irodori-TTS) | MIT (`dena-ai/Irodori-TTS-v5-Small-PDD-4step`、`dena-ai/Irodori-TTS-v5-Small-PDD-2step`。蒸留 decoder `dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder` も MIT で、元になった `facebook/dacvae-watermarked` の Apache-2.0 全文を同梱。コーデック `Aratako/Semantic-DACVAE-Japanese-32dim` は MIT) | OK | DeNA が MIT の v5-Small から蒸留。モデルカードで同意のない声の模倣・ディープフェイク・誤情報を禁止。SilentCipher ウォーターマークを維持 |
| Piper | GPL-3.0 | MIT | 要注意 | デフォルト音声 `en_US-lessac-medium` の学習データ（Blizzard 2013）は研究目的限定・商用利用不可 |
| Piper-Plus | MIT | MIT | OK | |
| LongTail-TTS | [MIT](https://github.com/SakanaAI/longtail-tts/blob/e64d128e071ade6980b260755713e7fcbeebb3e9/LICENSE) (Sakana AI), [Apache 2.0](https://github.com/QwenLM/Qwen3-TTS/blob/022e286b98fbec7e1e916cb940cdf532cd9f488e/LICENSE) (qwen-tts) | [Sakana AI LongTail-TTS Non-Commercial License v1.0](https://huggingface.co/SakanaAI/longtail-tts/blob/3b3882787e4ca1bf8ee3d2768d42c7f34fcd37b2/LICENSE) | 不可 | 話者データ・派生モデル・出力も非商用限定。無料でも第三者への推論提供は禁止。公開 URL は共有しないでください。出力の共有時には LongTail-TTS by Sakana AI のクレジットと AI 合成音声の表示が必要です。 |
| Qwen3-TTS | Apache 2.0 | Apache 2.0 | OK | |
| VoXtream3 | MIT | CC-BY-NC-4.0 | 不可 | 日本語の参照音声は CC BY 4.0。eSpeak NG は GPL-3.0-or-later |
| VoxCPM2 | Apache 2.0 | Apache 2.0 | OK | |
| MOSS-TTS-Nano | Apache 2.0 | Apache 2.0 | OK | 100M パラメータ、CPU 動作可 |
| MOSS-TTS-v1.5 | Apache 2.0 | Apache 2.0 | OK | 8B パラメータ、**A100 必須**（ロード時 ~22GB + 音声トークナイザー。L4 22GB は不足）。31言語（日本語含む）。ゼロショット voice cloning |
| MOSS-TTS-Local-v1.5 | Apache 2.0 | Apache 2.0 | OK | ~4B MossTTSLocal パラメータ、L4 で動作確認（~12.4GB。8B 版は L4 で OOM）。48kHz ステレオ。31言語（日本語含む）。ゼロショット voice cloning |
| NeuTTS-Mini-1 | NeuTTS Open License 1.1 | NeuTTS Open License 1.1 | 条件付き | 年商100万米ドル以上は要確認。生成音声も対象。Perth 透かし付き |
| NeuTTS | Apache 2.0 | Apache 2.0 (Air) / NeuTTS Open License 1.0 (Nano) | OK (Air) / 規約要確認 (Nano) | ボイスクローン。英 / 西 / 独 / 仏 |
| TinyTTS | Apache 2.0 | Apache 2.0 | OK | |
| awa-tts | Apache-2.0 | Apache-2.0 | OK | 日本語専用。学習に使った音声は記載なし |
| chibi-tts | Apache 2.0 ([chibi-tts](https://github.com/simulacra-inc/chibi-tts/blob/3434ee5d6ce0ce844a524ae7e73387c321b34867/LICENSE), [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi/blob/14a55e047fb4457ca527c20e04637280786b8268/LICENSE)) | Apache 2.0 ([chibi-yomi](https://huggingface.co/simulacra-inc/chibi-yomi/blob/d76d99c3c193db5bdd3086cb1723e80fb70749fd/README.md), [chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts/blob/f1d97065f3bd87586e2af41aef24e9acc8569c95/README.md), [torano](https://huggingface.co/tlano/chibi-tts-torano/blob/1e79e7cfd78126bb22f2d6375e65f4ef5cbd86d0/README.md), [shitora](https://huggingface.co/pipolll/chibi-tts-shitora/blob/9a7f2e890ed236de2a832d7aa3c6ae389b14da1e/README.md), [ailog](https://huggingface.co/AILogDev/chibi-tts-ailog/blob/c40de7f23ed963e0195401d69d13c51a4cd90839/README.md)) | OK | 再配布時はライセンスを添付し、該当する NOTICE と帰属表示を残してください。 |
| tsubu-tts | Apache-2.0 | 単独の表記なし（`sasayaki.tsubu`） | 要確認 | 再配布時は NOTICE.txt を保持 |
| kome-tts | [Apache 2.0](https://github.com/satoru-net/kome-tts/blob/244108d8cb5993b39b908f722d8a200032b3c92a/LICENSE) | [Apache 2.0](https://github.com/satoru-net/kome-tts/blob/244108d8cb5993b39b908f722d8a200032b3c92a/NOTICE) | OK | 再配布時は [NOTICE](https://github.com/satoru-net/kome-tts/blob/244108d8cb5993b39b908f722d8a200032b3c92a/NOTICE) と mame-yomi の辞書に関する [IPADIC の表示](https://github.com/satoru-net/kome-tts/blob/244108d8cb5993b39b908f722d8a200032b3c92a/standalone/LICENSE-ipadic.txt) を残してください。 |
| mame-tts | [Apache 2.0](https://github.com/shunmoridev/mame-tts/blob/f44c29d238e4d8ee122990a276c34e3d9fbbbfb8/LICENSE) | [Apache 2.0](https://huggingface.co/shunmoridev/mame-tts/blob/76044685f94f81dc08041c047a6a36e8b289ae2c/README.md) | OK | 再配布時は [NOTICE](https://github.com/shunmoridev/mame-tts/blob/f44c29d238e4d8ee122990a276c34e3d9fbbbfb8/NOTICE) と [LICENSES](https://github.com/shunmoridev/mame-tts/tree/f44c29d238e4d8ee122990a276c34e3d9fbbbfb8/LICENSES) 内の chibi-tts、IPADIC、CMUdict の表示を残してください。 |
| tiny-voca | [Apache 2.0](https://github.com/n4ze3m/tiny-voca/blob/0eea2be213b53ec0b1949c169b80e611544718e1/LICENSE) | [Apache 2.0](https://huggingface.co/n4ze3m/tiny-voca/blob/1e73262226dbf4ef02e9df277e81aaa1db5ce16c/LICENSE) | OK | 音素化データを再配布する場合は、[CMUdict](https://huggingface.co/n4ze3m/tiny-voca/blob/1e73262226dbf4ef02e9df277e81aaa1db5ce16c/phonemizer/LICENSE.cmudict) と [homograph data](https://huggingface.co/n4ze3m/tiny-voca/blob/1e73262226dbf4ef02e9df277e81aaa1db5ce16c/phonemizer/LICENSE.homograph-data) のライセンス表記を保持。 |
| KittenTTS | Apache 2.0 | Apache 2.0 | OK | 英語専用の CPU ONNX TTS。内蔵 8 voice。Developer preview のため v0.8.1 に固定 |
| KittenTTS-2-Mini | Apache-2.0 | Apache-2.0 | OK | 内蔵話者・同梱 G2P も Apache-2.0。クローン非対応 |
| KittenTTS-2 | Apache 2.0（`kittenml`） | Stellon Labs Community License（`KittenML/kitten-tts-2`）。`speaker/` は MIT、s3gen デコーダは MIT（`ResembleAI/chatterbox-turbo`） | 条件付き | 研究・非商用は無料。商用は Stellon Labs への登録が必要で、年商または累計調達額が100万ドルを超えると失効。ライセンス本文と通知文を添え、「Powered by KittenML」を表示する。出力を他モデルの学習に使うのは禁止 |
| Sine-Wave-TTS | MIT | 対象外（モデル重みなし） | OK | 日本語の電子音声。言葉としては聞き取れない。CPUのみ。Kuromoji解析 |
| Serifu-TTS | CC BY-SA 4.0 | CC BY-SA 4.0 (`models/decoder.onnx` MIT) | 条件付き | 出典・変更点を明示。改変版の共有は同条件。生成音声への一律の適用は明記なし |
| Supertonic | MIT | OpenRAIL-M | OK | 31言語（日 / 韓 / 英含む）。CPU 動作（ONNX）。なりすまし・ディープフェイク等の use-based ethical restrictions あり |
| Voxtral-TTS | — | CC BY-NC 4.0 | 不可 | vLLM + vllm-omni 経由。音声データセットのライセンス制約により非商用 |
| Sarashina-TTS | — | Sarashina Model NonCommercial License | 不可 | 日本語 / 英語。ゼロショット音声クローン対応。出力には SilentCipher のウォーターマークが付与される（除去禁止） |
| F5-TTS | MIT | CC-BY-NC | 不可（モデル） | モデル重みは Emilia データセットの制約により非商用 |
| Chatterbox Multilingual V3 | MIT | MIT | OK | 0.5B、23言語（日本語含む）。ゼロショット voice cloning。Perth ウォーターマークを保持 |
| ZeroTTS | MIT | MIT (`zeroweight-ai/ZeroTTS`) | OK | ベトナム語CPU/ONNX TTS、preset voice latent対応。公開パッケージは新規voiceを作成不可。同梱MOSS codec decoderはApache-2.0 |
| Zonos | Apache 2.0 | Apache 2.0 | OK | 英 / 日 / 中 / 仏 / 独。ゼロショット voice cloning。`espeak-ng` 必須 |
| ZONOS2 | MIT | Apache 2.0 | OK | 41言語（tier-1 英/中/日）。ゼロショット voice cloning。Mini-SGLang バックエンド。GPU sm_80+（L4/A100） |
| ZONOS3-Mini | [MIT](https://github.com/Zyphra/ZONOS3-Mini/blob/main/LICENSE) | [Apache 2.0](https://huggingface.co/Zyphra/ZONOS3-Mini-hf#license) | OK | 公式 Transformers 版に ZAC-1 デコーダを同梱。第三者コードには MIT、Apache 2.0、BSD-2-Clause が適用されます。 |
| OuteTTS (0.6B) | Apache 2.0 | Apache 2.0 | OK | 日本語含む多言語、CPU 動作可、voice cloning |
| OuteTTS (1B)   | Apache 2.0 | CC-BY-NC-SA-4.0 + Llama 3.2 Community License | 不可 | Llama-3.2 ベース。重みは非商用 |
| Dia | Apache 2.0 | Apache 2.0 | OK | 英語のみ。`[S1]`/`[S2]` でマルチスピーカー対話 TTS |
| Kyutai-TTS | MIT (Python) / Apache 2.0 (Rust) | CC-BY-4.0 | OK（要 attribution） | 英語 / 仏。DSM ベースのストリーミング TTS。GPU 推奨 |
| Pokka | Apache-2.0 | Apache-2.0 | 条件付き | Kyutai Mimi は CC-BY-4.0。内蔵話者は個別の条件あり |
| Pocket-TTS (model) | MIT | CC-BY-4.0 | OK（要 attribution） | 100M パラメータ、CPU のみ。英 / 仏 / 独 / 伊 / 葡 / 西 |
| Pocket-TTS (voices) | — | voice ごとに異なる | 各 voice で要確認 | voice ライセンスは [kyutai/tts-voices](https://huggingface.co/kyutai/tts-voices) を参照。上流規約により非合意のなりすまし禁止 |
| Phonon | [MIT](https://github.com/gradium-ai/xn-ptts/blob/v0.7.1/LICENSE-MIT) OR [Apache 2.0](https://github.com/gradium-ai/xn-ptts/blob/v0.7.1/LICENSE-APACHE) | [Apache 2.0](https://huggingface.co/gradium/phonon-31m-en/blob/8f7a37c94a4c58b04c8287300c53f11d2e208eae/LICENSE) | OK | Gradium 31M 英語版の Q8 重み、トークナイザー、同梱話者。 |
| Orpheus-TTS | Apache 2.0 | Apache 2.0 + Llama 3.2 Community License | 要注意 | ベースが Llama-3.2-3B-Instruct のため Llama Community License も実質適用。英語のみ。**現在動作不可: 重みが HF gated で Llama 3.2 ライセンス同意 + `HF_TOKEN` が必須** |
| CosyVoice2 | Apache 2.0 | Apache 2.0 | OK | 多言語（日本語含む）。ゼロショット voice cloning。Python 3.10 venv 必須 |
| CosyVoice3 | Apache 2.0 | Apache 2.0 | OK | 0.5B、9言語（日本語含む）+ 中国方言。voice cloning・instruction制御。日本語はカタカナ入力必須 |
| Spark-TTS | Apache 2.0 | CC BY-NC-SA 4.0 | 不可 | 英 / 中のみ。重みは学習データ制約で Apache 2.0 から再ライセンス |
| OpenVoice-V2 | MIT | MIT | OK | 多言語（日本語含む）。voice cloning。現在動作不可: `faster-whisper==0.9.0` 経由の `av==10` が Python 3.13 でビルドできない |
| VibeVoice-Realtime | MIT | MIT | 要注意（研究/R&D用途のみ） | 0.5B単一話者ストリーミング。英語正式対応、日+8言語は実験的。voice cloning不可。可聴AIディスクレーマー+来歴ウォーターマーク |
| OmniVoice | Apache 2.0 | CC-BY-NC | **不可** | 0.6B・600言語以上、auto/design/clone。同梱Higgs Audio 2 tokenizerは別のBoson Community License（年間利用者10万人超は追加許諾、帰属・再配布制約） |
| FireRedTTS2 | Apache 2.0 | Apache 2.0 | 要注意 | 1.5B・日本語含む7言語、monologueまたは4話者dialogue。上流はzero-shot cloningを学術研究目的に限定 |
| IndexTTS2 | Bilibili Model Use License | Bilibili Model Use License + CC-BY-NC-4.0 MaskGCT codec | **不可** | 英語・中国語zero-shot cloning、感情を独立制御。月間1億ユーザー超または年間売上10億元超はBilibiliの別途許諾が必要。公開releaseでは精密な尺制御は未有効 |
| IndexTTS-2.5 | [bilibili Model Use License](https://github.com/index-tts/index-tts/blob/d9e41aac89fd00b3d71497fddb287b7f24613712/LICENSE) | [bilibili Model Use License](https://huggingface.co/IndexTeam/IndexTTS-2.5/blob/c39ce5ba981572cb187443877ff559dfb246ce63/LICENSE)（同梱コーデックを含む） | 条件付き | 月間アクティブユーザー1億人超、または年間売上10億元超は書面での別途許諾が必要。ライセンスと著作権表示を保持。 |
| Fish-Speech | Apache 2.0 | Apache 2.0 | OK | A100/L4 GPU 必須（VRAM 24GB+） |
| MeloTTS | MIT | MIT（言語ごとの重みリポジトリ） | OK | Colab では動作しない（`tokenizers` が Rust ツールチェーンを要求） |
| Style-Bert-VITS2 | AGPL-3.0 | CC-BY-SA-4.0（`litagin/style_bert_vits2_jvnv`、JVNV コーパス由来） | 要確認 | コピーレフト: AGPL §13 によりネットワーク利用者へのソース開示が必要、CC-BY-SA によりクレジット表示と継承が必要。Colab では動作しない |
| Bark | MIT | MIT | OK | 13言語（日本語含む）。生成的（笑い声 / SFX）。著者は重みを research-oriented と表記 |
| ChatTTS | AGPL-3.0+ | CC BY-NC 4.0 | **不可** | 英 / 中 の対話 TTS。重みには乱用防止用の高周波ノイズが意図的に入っている |
| CSM-1B | Apache 2.0 | Apache 2.0 | OK | 英のみ。対話型。Llama-3.2-1B も依存（Llama 3.2 Community License）。HF gated |
| MisoTTS | Modified MIT | Modified MIT | OK | 8B の Sesame-CSM フォーク、**A100 必須**（~32GB F32 ckpt → bf16 ~16GB）。英語中心。トークナイザは ungated な `unsloth/Llama-3.2-1B` ミラーから取得（Llama 3.2 Community License は適用。`HF_TOKEN` 不要）。ゼロショット音声クローン。SilentCipher ウォーターマーク。MAU 5,000万超 or 月商 $1,000万超は UI に "Miso Labs" 表示義務 |
| StyleTTS2 (code) | MIT | — | — | sidharthrajaram/StyleTTS2 を使用（MIT、gruut ベース — upstream の GPL phonemizer を回避） |
| StyleTTS2 (LibriTTS 重み) | — | Custom (yl4579/StyleTTS2-LibriTTS) | 要注意 | 合成であることの開示が必要。voice cloning には話者の明示的同意が必要 |
| MaskGCT | MIT | CC BY-NC 4.0 | **不可** | 英 / 中 ゼロショット音声クローン。重みは非商用 |
| GPT-SoVITS | MIT | MIT | OK | 中 / 英 / 日 / 韓 / 粤 few-shot voice cloning。参照音声 + 書き起こし必須 |
| Higgs-Audio-v2 (code) | Apache 2.0 | — | — | LLM ベース音声基盤モデル。英語中心 |
| Higgs-Audio-v2 (重み) | — | Boson Higgs Audio 2 Community License | 要注意 | Llama 派生 community license。MAU 10万超は追加ライセンス必須、出力で他 LLM 学習禁止 |
| Higgs-Audio-v3 (code) | Apache 2.0 | — | — | SGLang-Omni が配信。4B chat-native TTS、100+ 言語（日本語含む） |
| Higgs-Audio-v3 (重み) | — | Boson Higgs Audio v3 Research and Non-Commercial License | 要注意 | **非商用のみ。** 個人利用 / 短期評価は許可、hosted API / production / 収益化は別途商用ライセンス必須。ダウンロードは gated ではない（HF_TOKEN 不要） |
| dots.tts | Apache 2.0 | Apache 2.0 | OK | 2B 連続 AR TTS、24 言語（日本語含む）、ゼロショット cloning。コードと全チェックポイント（base / soar / mf）が Apache-2.0。backbone は Qwen2.5-1.5B-Base 由来。ダウンロードは gated ではない（HF_TOKEN 不要） |
| LFM2.5-Audio-JP | LFM Open License v1.0 | LFM Open License v1.0 | 要注意 | 日本語特化の音声・テキストモデル、TTS パス利用。**年商 $10M 未満は商用 OK**、超過は別途商用ライセンス必須。ungated（HF_TOKEN 不要） |
| LFM2.5-Audio-JP (audio encoder) | Apache 2.0 | — | OK | FastConformer encoder は NVIDIA NeMo 由来 |
| LFM2.5-Audio-JP (audio codec / Mimi) | — | CC-BY 4.0 | OK | Kyutai Mimi codec（24 kHz、8 codebooks）。帰属表示が必要 |
| Magpie-TTS | [Apache 2.0](https://github.com/NVIDIA-NeMo/Speech/blob/24c4f58a764350a62248094c70e487892e9d1a00/LICENSE)（NeMo Speech） | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)（v2607）、[NVIDIA Open Model License (June 2024)](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf)（NanoCodec） | ライセンス条件の範囲で可 | 商用利用可。重みの再配布時は該当ライセンスと NVIDIA の帰属表示が必要。 |
| Ming-3.0-TTS | [MIT](https://github.com/inclusionAI/Ming-3.0-tts/blob/c88c023ea6ccc08fd1e7a1d289cb6246c21deff1/LICENSE) | [MIT](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B/blob/ffd36ab5764c39c7e5565dfed66a3aeeced58ab9/LICENSE) | OK | 再配布時は著作権表示と MIT ライセンスの許諾文を残してください。 |
| Ming-omni-TTS | MIT | Apache 2.0 | OK | 16.8B-A3B MoE 音声 LM（active ~3B）。**A100 40GB 必須**（bf16 で ~34GB の重み）。中国語/英語が中心、方言制御あり。zero-shot cloning。コード MIT（GitHub）、重み Apache-2.0（HF カード）。ungated（HF_TOKEN 不要） |
| Drama-3-Japanese-v2 | MIT ([speech.cpp](https://github.com/nyosegawa/speech.cpp/blob/a32deb7a439d3329af5d1d302ef72884bf0999bf/LICENSE), [ggml](https://github.com/nyosegawa/ggml/blob/2e0321200c448d94b3528ff69e432125967a8430/LICENSE), [PRQ](https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-v2-speech-cpp-gguf/blob/98e5763128de015487fe2fffe2df8c531bae6a31/NOTICE)) | [Fish Audio Community License v1.0](https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-v2-speech-cpp-gguf/blob/98e5763128de015487fe2fffe2df8c531bae6a31/LICENSE) | 条件付き | Built with Fish Audio. 商用利用は原則として年間売上 50 万米ドル未満。第三者向け Hosted Service には収益を問わず別途書面契約が必要です。 |
| drama3-small | Apache-2.0（audio.cpp、`JarodMica/audio.cpp`） | Fish Audio Community License v1.0（`pentacoxian-dev/drama3-small-GGUF`、`fishaudio/drama-3` の派生モデル） | 条件付き | 研究・非商用は無料。商用は年商50万ドル未満のときだけ可。**第三者向けの Hosted Service は Fish Audio との別契約が必要**。「Built with Fish Audio」の表示が必要。同意のない声の模倣・なりすまし・出力を使った他の音声モデルの学習は禁止 |
| drama3-small（`--drama3-model japanese`） | Apache-2.0（audio.cpp、`JarodMica/audio.cpp`） | Fish Audio Community License v1.0（`StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf`、`fishaudio/drama-3` をファインチューニングした `Aratako/Drama-3-Japanese` の量子化版） | 条件付き | drama3-small と同じ条件。商用は年商50万ドル未満のときだけ可。**第三者向けの Hosted Service は不可**。「Built with Fish Audio」の表示が必要 |
| DramaBox | LTX-2 Community License (Lightricks) | LTX-2 Community License | **年商 $10M+ の組織は商用ライセンス必須** | 英語。非競合条項あり、再配布時は同ライセンス継承必須、Perth ウォーターマーク常時付与 |
| Scenema (code) | MIT | — | — | リポジトリ: `ScenemaAI/scenema-audio` |
| Scenema (音声重み) | — | LTX-2 Community License (Lightricks) | **年商 $10M+ の組織は商用ライセンス必須** | 音声 transformer は LTX-2.3 派生のため LTX-2 Community License が継承される。DramaBox と同じ注意点（非競合条項、acceptable use 制限、再配布時のライセンス継承） |
| Scenema (Gemma 3 12B IT) | — | Gemma Terms of Use (Google) | 要注意 | HF gated。モデルカードで同意のうえ `HF_TOKEN` を設定。商用利用は Gemma 規約の prohibited use policy 遵守が条件 |
| MioTTS (コード) | MIT | — | OK | リポジトリ: `Aratako/MioTTS-Inference`。LLM クライアント（`/v1/chat/completions`）+ MioCodec デコード。ungated（`HF_TOKEN` 不要） |
| MioTTS-1.7B (既定) / MioTTS-0.6B | — | Apache 2.0 | OK | `Qwen3-1.7B-Base` / `Qwen3-0.6B-Base`（いずれも Apache 2.0）のファインチューン。既定 GGUF は `MioTTS-1.7B-Q8_0.gguf` |
| MioTTS-0.4B / 1.2B / 2.6B | — | LFM Open License v1.0 | 売上上限内で OK | LFM backbone 系。年商 $10M 未満なら商用可（LFM2.5-Audio-JP と同系統） |
| MioTTS-0.1B | — | Falcon-LLM License | 要注意 | Falcon backbone 系。商用前に Falcon-LLM License を確認 |
| MioCodec | — | Apache 2.0 | OK | `Aratako/MioCodec-25Hz-44.1kHz-v2`、25 Hz → 44.1 kHz |
| MioTTS デフォルトプリセット | — | **商用不可** | **不可** | `jp_female` / `jp_male` / `en_female` / `en_male` は T5Gemma-TTS / Gemini 2.5 Pro TTS 由来 → これらで合成した音声は商用利用不可。商用時は自分の音声で `voice="clone"` |
| Vyvo-Multilingual (code) | Apache 2.0 | — | OK | 0.9B の Qwen3-0.6B backbone LLM-TTS。ゼロショットクローン専用（内蔵スピーカー無し、参照音声 + 書き起こしが必須）。transformers で in-process 実行。ungated（HF_TOKEN 不要） |
| Vyvo-Multilingual-v0.1（既定） | — | Apache 2.0 | OK | EN / JA の base checkpoint（日本語の品質は限定的） |
| Vyvo-Multilingual-EN-FT-v0.1 | — | MIT | OK | base の英語専用ファインチューン（単一の表現力ある話者）。新世代ではなく派生。アーキテクチャ / トークンレイアウト / Mimi codec は同一 |
| Vyvo-Multilingual-JA-FT-v0.1 | — | MIT | OK（ライセンス） | base の日本語専用ファインチューン（単一話者）。新世代ではなく派生。アーキテクチャ / トークンレイアウト / Mimi codec は同一。⚠️ 当方では正常な品質の生成を確認できず。日本語には base を推奨 |
| Vyvo-Multilingual (audio codec / Mimi) | — | CC-BY 4.0 | OK（帰属表示あり） | Kyutai `kyutai/mimi` codec（24 kHz、32 codebooks）。encode/decode で常に読み込むため Kyutai への帰属表示が必要 |
| speech.cpp（コード） | MIT | — | OK | 下のモデルを OpenAI の音声 API で返す C++/ggml の実行ファイル1つ |
| speech.cpp: Qwen3-TTS 0.6B / 1.7B CustomVoice GGUF（既定 `qwen3-tts-0.6b`） | — | Apache 2.0（`sakasegawa/Qwen3-TTS-12Hz-*-CustomVoice-GGUF`、元は `Qwen/Qwen3-TTS-12Hz-*-CustomVoice`） | OK | 名前つきの話者9人。クローン不可 |
| speech.cpp: Irodori-TTS v4.1-Small / Small-MF GGUF | — | MIT（`sakasegawa/Irodori-TTS-v4.1-Small{,-MF}-GGUF`、元は `Aratako/Irodori-TTS-v4.1-Small{,-MF}`） | OK | 倫理面の制限: 同意のない声の複製・ディープフェイク・誤情報の禁止。**この移植版では SilentCipher の透かしが付かない** |
| speech.cpp: Semantic-DACVAE-Japanese-32dim コーデック（Irodori の GGUF に同梱） | — | MIT（`Aratako/Semantic-DACVAE-Japanese-32dim`） | OK | Meta の `facebook/dacvae-watermarked`（Apache 2.0）から派生 |

**Piper について**: `piper-tts` パッケージは GPL-3.0 です。また、デフォルトの `en_US-lessac-medium` 音声は Lessac Technologies 提供の Blizzard 2013 データセットで学習されており、このデータセットのライセンスは商用利用を禁止しています。商用利用が必要な場合は、許容的なライセンスで学習された別の voice モデルを選択してください。

このリポジトリ自体は短時間の動作確認・技術検証を目的としています。

## 注意点

- Colab の管理ランタイムでは、外部公開やプロキシ利用は恒常運用向きではありません。このリポジトリは短時間の動作確認用です。
- エンジンごとに依存が重いため、別エンジンへの切り替えはランタイム再起動前提にしています。
- 各エンジン・音声モデルのライセンスは上記「ライセンス」セクションおよび各プロジェクトの公式情報を確認してください。

## 参考

- OpenAI Audio Speech API
  https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create
- ACE Music v1 Flash
  https://github.com/ACE-Music/ACE-Music-V1-Flash
- ACE Music v1 Flash の重み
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
- Breeze TTS 2 weights / license
  https://huggingface.co/BreezeBlue/Breeze-TTS-2
- Irodori-TTS
  https://github.com/Aratako/Irodori-TTS
- Irodori-TTS v4.1-Small weights（デフォルト）
  https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small
- Irodori-TTS v4-Small weights（従来版）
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
- OmniVoice モデル
  https://huggingface.co/k2-fsa/OmniVoice
- FireRedTTS2
  https://github.com/FireRedTeam/FireRedTTS2
- FireRedTTS2 モデル
  https://huggingface.co/FireRedTeam/FireRedTTS2
- IndexTTS2
  https://github.com/index-tts/index-tts
- IndexTTS2 モデル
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
- StyleTTS 2 (pip 化フォーク)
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
