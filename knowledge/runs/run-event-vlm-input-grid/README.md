# 指定4 VLMの入力仕様と学習メモリの試算

#2750 §6.1 の4リポジトリは、2026-12-02 JST に認証なしで取得できた。Hub API の
revision・配布ファイル一覧と固定版の公式資料を照合した。processor・tokenizer・設定・
テンプレートを使ってCPUで入力を構築した。学習時のVRAMは公表資料から試算した。

## 固定checkpoint

| ID・モデル | 検証revision | 公開版 | ライセンスと出典 |
| --- | --- | --- | --- |
| M1 LLaVA-OneVision-2.5-4B-Instruct | `7509daa471d116370e36fba9e0c210eee6979a28` | Instruct。公式組織の同シリーズ名で公開を確認できたのはこの版。言語部は4B級・全体は5.25B | Apache-2.0。[固定版モデルカード][m1]、[公開一覧][m1-variants] |
| M2 Qwen3.5-4B | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | 指定版はpost-trained。公式のmultimodal Baseも公開 | Apache-2.0。[固定版モデルカード][m2]、[LICENSE][m2-license]、[4B-Base][m2-base] |
| M3 LFM3-VL-2B | `23387beda43c60310348e83e25f78f33c3140d3a` | 指定版は視覚mid-training・SFT・RLを経た版。起点のLFM3-1.7B-Baseはテキストモデル。公式一覧の同名系列にVL Baseの公開は確認できなかった | LFM Open License v1.0（`lfm1.0`）。§5は商用利用を年間売上高1,000万米ドルの閾値で制限し、§4は再配布条件を定める。[固定版モデルカード][m3]、[LICENSE][m3-license]、[公開一覧][m3-variants]、[1.7B-Base][m3-base] |
| M4 Qwen3.8-27B | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | 指定版はpost-trained。公式一覧で同名系列のFP8版は確認できた。Baseは確認できなかった | Apache-2.0。[固定版モデルカード][m4]、[LICENSE][m4-license]、[公開一覧][m4-variants] |

## Processorの入力と制約

動画は同期したRGBフレームを順序付きで渡す。単一動画、2・4動画、4視点を1動画に
統合した2×2タイルを格子に含める。別のプローブで1メッセージに2画像を渡す。以下の
既定FPSとフレーム上限はファイルをサンプリングする場合の値。今回の格子は前処理で
選んだ時刻とフレームを保持する。

| ID | 動画・複数画像の入力形式 | 自動フレーム抽出とFPS | 解像度制約と出典 |
| --- | --- | --- | --- |
| M1 | processorの通常動画経路はファイルまたは動画ごとの `frames`・`timestamps`・`frame_indices`。動画フレームは時刻付き画像群として展開される。画像は `images` に列挙 | 配布動画設定は上限768、`target_fps=null`。公式 `AutoProcessor` の実効上限は384。既定のファイル抽出は10秒未満で8枚、30秒未満で16枚、以降は上限。カードの例は上限64枚で、`target_fps` の指定も可能 | 動画は実効200,704〜1,605,632画素/枚のresize設定、画像の `size` は3,136〜3,240,000画素。16 pixel patch・空間結合3・時間結合1。動画の既定値は公式コードが画像processorの属性から構築する。[モデルカード][m1]、[動画設定][m1-video]、[画像設定][m1-image]、[processor実装][m1-processor]、[動画実装][m1-video-code] |
| M2 | `Qwen3VLProcessor` の画像・動画の各配列。時刻付き入力は動画ごとの `video_metadata` | 既定2 FPS、4〜768枚。公式動画例は2 FPS | 動画設定の面積予算は `T×H×W` で4,096〜25,165,824、画像は65,536〜16,777,216画素。16 pixel patch・空間結合2・時間結合2。入力比が200を超えると動画resizeが拒否する。[モデルカード][m2]、[動画設定][m2-video]、[画像設定][m2-image]、[動画実装][qwen-video-code] |
| M3 | `Lfm3VlProcessor` の画像・動画の各配列。時刻付き入力は動画ごとの `video_metadata` | 既定2 FPS、4〜768枚。長尺の公式例は1 FPS・上限128枚 | 画像・動画の面積予算、patch・結合サイズはM2と同じ。配布設定の `cap_pixels_per_frame=false` なので `max_video_tokens=768` の画素換算上限は適用条件外。[モデルカード][m3]、[processor設定][m3-processor]、[動画実装][m3-video-code] |
| M4 | M2と同じ `Qwen3VLProcessor`。設定とテンプレートはM4 revisionを使用 | 既定2 FPS、4〜768枚。公式動画例の `fps` 指定例も2 | M2と同じ動画・画像の面積予算とpatch設定。[モデルカード][m4]、[動画設定][m4-video]、[画像設定][m4-image]、[動画実装][qwen-video-code] |

固定版のQwen3VLとLFM3のprocessorでは、動画 `H,W` は32の倍数へ丸められる。時間結合の
ため奇数枚では末尾を複製する。Qwen3VLの追加フレーム単位capは計測環境の既定で無効。
視覚token数は展開後の `input_ids` に現れる画像・動画token IDを数え、processorが返す
格子と照合した。プロンプトの総token数には時刻文字列と視覚境界も含む。
[Qwen3VL動画実装][qwen-video-code]、[LFM3-VL動画実装][m3-video-code]、[入力utility][utility]

## 実イベント窓の視覚token格子

固定した `meiji_4cam/multiview-v4` のtrainクリップ `video_000/clip_000`、イベント
`e001`（`serve_overhead`、frame 132、PTS 2.2022秒）を使用した。4視点の元映像は
1920×1080、60000/1001 FPS。4本のPTSを照合し、イベントの前後に対称な区間を置いて、
左端から各指定FPSの時刻に最も近い元フレームを選んだ。`1秒 × 15 FPS` の15枚は
グリッド上のイベント前後に分かれ、最近接フレームが33.37 ms離れた。他の11条件では
frame 132が入力に含まれた。

窓長1・2・4秒、2・4・8・15 FPS、既定・短辺448・短辺720、4視点構成の144条件を
各モデルで計測した。576件すべてに視覚token数を記録し、processor拒否と設定context長の
超過はともに0件。2画像を同一メッセージに入れたプローブも4件成功した。
[全格子JSON](measurements.json) · [実行ログ](execution.txt)

| 窓 | 短辺 | 視点構成 | M1 視覚token | M2・M3・M4 各視覚token |
| --- | ---: | --- | ---: | ---: |
| 1秒・2 FPS | 448 | cam0 | 306 | 350 |
| 2秒・4 FPS | 448 | cam0 | 1,224 | 1,400 |
| 2秒・4 FPS | 448 | cam0・cam1を個別入力 | 2,448 | 2,800 |
| 2秒・4 FPS | 448 | 4視点を個別入力 | 4,896 | 5,600 |
| 2秒・4 FPS | 448 | 4視点2×2タイル | 1,224 | 1,400 |
| 2秒・4 FPS | 720 | 4視点2×2タイル | 3,240 | 3,520 |
| 1秒・15 FPS | 既定 | 4視点を個別入力 | 39,900 | 50,880 |
| 4秒・15 FPS | 既定 | 4視点を個別入力 | 159,600 | 46,800 |

M2・M3・M4の視覚token数は144条件すべてで一致した。総token数は固有のテンプレートも
含む。M1の最大は4秒・15 FPS・既定・4動画の159,600視覚token／161,551総token。
M2・M3・M4の最大は1秒・15 FPS・既定・4動画の50,880視覚tokenで、総tokenは
51,168／51,167／51,168。3モデルのこの条件では時間結合で15枚から16枚に揃い、
出力は各動画 `16×960×1696` になった。設定context長はM1・M2・M4が262,144、M3が128,000。

短辺448の2×2タイルは各視点224画素で、2秒・4 FPSの4動画個別入力の4分の1の視覚tokenを
使った。短辺720のタイルでは各視点が360画素になり、同じ短辺720の単一視点入力と
同数のtokenで4視点を渡せた。この格子から比較できるのは入力サイズとtoken数。
ボールやラケットの視認性とイベント分類精度は後続の比較に残る。

JSONの各 `window_sha256` は共通時刻基準のFPS、選択元フレームの相対index、視点順、入力
shape、各RGB配列のSHA-256をまとめてhash化した値。元frame・PTS、各映像と注釈の
SHA-256、処理後の `T,H,W`、視覚・総token、実行ライブラリ版を同じJSONに保存した。

## ChatとCPTの境界

| ID | モデル固有のchat template | テキストのみ入力 | Chatの終了ID | CPT文書区切りID |
| --- | --- | --- | ---: | ---: |
| M1 | ChatML。通常動画経路が時刻と画像embeddingに展開。[テンプレート][m1-chat] | processor・raw tokenizerとも可 | 248046 | 248044 |
| M2 | ChatML、thinking制御。静的テンプレートに `{% generation %}` の指定なし。[テンプレート][m2-chat] | processor・raw tokenizerとも可 | 248046 | 248044 |
| M3 | ChatML。chat先頭にBOS 124894、generation指定あり。[テンプレート][m3-chat] | processor・raw tokenizerとも可 | 124900 | 124900 |
| M4 | ChatML、thinking制御・generation指定あり。[テンプレート][m4-chat] | processor・raw tokenizerとも可 | 248046 | 248044 |

結合テストでは設定済みの非thinking promptを公式templateで生成し、ネイティブprocessorに
実RGB窓を入力した。同じ語句を質問と正解JSONの両方に含め、assistant開始までの全tokenが
`-100`、教師対象をdecodeすると正解本文とchat EOSだけになることを4件で確認した。
テキストのみのCPTはraw tokenizerを `add_special_tokens=False` で呼び、`text_config.eos_token_id`
を文書末尾へ1個追加する。M1/M2/M4の文書区切りはpad IDと共通なので、packing後にEOSも
学習する場合は実際のpadding位置を使ってlossをマスクする。M3のchat BOSはCPT文書に付けない。
[結合テスト][test]、[M1設定][m1-config]、[M2設定][m2-config]、[M3設定][m3-config]、[M4設定][m4-config]

CPT文書とSFT回答は、宣言済みspecial、chatのターン境界、CPT EOS、視覚slotと、実行時の `added_tokens_decoder` 全件の和集合を拒否する。added tokenは役割・thinking・tool・FIM・メディア・予約枠などの専用IDで、M1は41件、M2は33件（うち7件は `tokenizer_config.json` の音声・TTS枠）、M3は138件、M4は33件。通常語彙として除外したadded tokenは0件。

## RTX 5060 Ti 16 GBでの学習メモリ試算

各固定revisionのHub API `safetensors.total` を総パラメータ数 `P` とした。ベース重みの
常駐量をBF16 LoRAで `2P` bytes、QLoRAの理想下限をNF4と二重量子化で
`(4 + 0.127)P/8` bytesと置いた。後者は全パラメータを量子化できると仮定している。
実装ではembedding・非線形層・量子化非対応層の常駐、adapter重み・勾配・optimizer、
画像処理とDecoderの活性、損失、CUDAワークスペースを足す。4-bit学習の適用候補は
凍結した重みにadapterを加える方式。モデルごとの量子化・adapter対応は学習smokeで確認する。
[LoRA論文][lora]、[QLoRA論文 §3・§4][qlora]、[bitsandbytes公式文書][bnb]、[NVIDIA製品仕様][nvidia]

| ID | 総パラメータ | BF16重み GiB | NF4理想下限 GiB | 16 GBでの見立て | パラメータ数の出典 |
| --- | ---: | ---: | ---: | --- | --- |
| M1 | 5,253,089,792 | 9.78 | 2.52 | 低token・microbatch 1・凍結visionでQLoRAは候補。BF16 LoRAは余裕が小さく、長い4動画設定の常用は見込めない | [M1 Hub API][m1-api] |
| M2 | 4,659,865,088 | 8.68 | 2.24 | 低tokenでは両方式が候補。長い動画の増分にはQLoRAの方が余裕を取りやすい | [M2 Hub API][m2-api] |
| M3 | 1,918,181,888 | 3.57 | 0.92 | 十分短い入力なら両方式が候補。Custom層の4-bit対応と視覚活性のピークは未計測 | [M3 Hub API][m3-api] |
| M4 | 27,781,427,952 | 51.75 | 13.35 | BF16 LoRAは単体では重みだけで超過。QLoRAは理想重みだけで残り2.65 GiB、通常の全GPU学習に必要な予算を見込めない | [M4 Hub API][m4-api] |

例としてmicrobatch 1・系列2,048の未融合BF16 logitsだけでM1/M2/M4は約0.95 GiB、
M3は約0.49 GiBを使う。FP32損失に変換する実装では追加メモリを要しうる。M4では
64層・hidden 5,120の層ごとにBF16入力を保持する勾配checkpointingなら、その入力だけで
さらに1.25 GiB。大きな視覚文脈やvisionを非凍結にする設定では更にメモリが増える。
27B級は短い入力のQLoRAを単体24 GiB級から検討できる。これは論文のテキスト33Bを
24 GBで動かした条件を参照した見積もりで、十分な動画予算が必要なら48 GiB級が候補。
BF16 LoRAは重みだけで51.75 GiBなので、80 GiB級または複数GPUでの分割を検討する。
[QLoRA論文 §4][qlora]、[TransformersのVRAM内訳][hf-memory]、[M4設定][m4-config]

## 再現

[overlay手順][utility]でprocessor環境と `TENNIS_VLM_HUB_CACHE` を準備し、リポジトリの
ルートから `bash knowledge/runs/run-event-vlm-input-grid/repro.sh` を実行する。
既定の生成先は `outputs/event_vlm/input_probe/measurements.json`。`--pilot` で最初の
窓長・FPSだけを計測できる。入力はmanifestと映像のSHA-256を検証してから読む。
1視点はcam0、2視点はcam0とcam1、4視点タイルはcam0・cam1が上段、cam2・cam3が下段。
指定短辺はprocessorに渡す個々の動画の短辺なので、448のタイルは各視点224画素。
既定解像度では元の画素数を保って公式processorのresizeに任せる。

[utility]: ../../../src/tasks/event_vlm/vlm_inputs/README.md
[test]: ../../../tests/integration/tasks/event_vlm/test_pinned_processors.py
[m1]: https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct/blob/7509daa471d116370e36fba9e0c210eee6979a28/README.md
[m1-api]: https://huggingface.co/api/models/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct/revision/7509daa471d116370e36fba9e0c210eee6979a28
[m1-variants]: https://huggingface.co/api/models?author=lmms-lab-encoder&search=LLaVA-OneVision-2.5
[m1-video]: https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct/blob/7509daa471d116370e36fba9e0c210eee6979a28/video_preprocessor_config.json
[m1-image]: https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct/blob/7509daa471d116370e36fba9e0c210eee6979a28/preprocessor_config.json
[m1-processor]: https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct/blob/7509daa471d116370e36fba9e0c210eee6979a28/processing_llava_onevision2_5.py
[m1-video-code]: https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct/blob/7509daa471d116370e36fba9e0c210eee6979a28/video_processing_llava_onevision2_5.py
[m1-chat]: https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct/blob/7509daa471d116370e36fba9e0c210eee6979a28/chat_template.jinja
[m1-config]: https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct/blob/7509daa471d116370e36fba9e0c210eee6979a28/config.json
[m2]: https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/README.md
[m2-api]: https://huggingface.co/api/models/Qwen/Qwen3.5-4B/revision/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
[m2-license]: https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/LICENSE
[m2-base]: https://huggingface.co/Qwen/Qwen3.5-4B-Base
[m2-video]: https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/video_preprocessor_config.json
[m2-image]: https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/preprocessor_config.json
[m2-chat]: https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/chat_template.jinja
[m2-config]: https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/config.json
[m3]: https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/23387beda43c60310348e83e25f78f33c3140d3a/README.md
[m3-api]: https://huggingface.co/api/models/LiquidAI/LFM3-VL-2B/revision/23387beda43c60310348e83e25f78f33c3140d3a
[m3-license]: https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/23387beda43c60310348e83e25f78f33c3140d3a/LICENSE
[m3-variants]: https://huggingface.co/api/models?author=LiquidAI&search=LFM3-VL-2B
[m3-base]: https://huggingface.co/LiquidAI/LFM3-1.7B-Base
[m3-processor]: https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/23387beda43c60310348e83e25f78f33c3140d3a/processor_config.json
[m3-video-code]: https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/23387beda43c60310348e83e25f78f33c3140d3a/video_processing_lfm3_vl.py
[m3-chat]: https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/23387beda43c60310348e83e25f78f33c3140d3a/chat_template.jinja
[m3-config]: https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/23387beda43c60310348e83e25f78f33c3140d3a/config.json
[m4]: https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/README.md
[m4-api]: https://huggingface.co/api/models/Qwen/Qwen3.8-27B/revision/37561816e66b5b9153b1b64c10968c18c1e6f4a0
[m4-license]: https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/LICENSE
[m4-variants]: https://huggingface.co/api/models?author=Qwen&search=Qwen3.8-27B
[m4-video]: https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/video_preprocessor_config.json
[m4-image]: https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/preprocessor_config.json
[m4-chat]: https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/chat_template.jinja
[m4-config]: https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json
[qwen-video-code]: https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py
[lora]: https://arxiv.org/abs/2106.09685
[qlora]: https://arxiv.org/html/2305.14314v1
[bnb]: https://huggingface.co/docs/transformers/quantization/bitsandbytes
[nvidia]: https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/
[hf-memory]: https://huggingface.co/docs/transformers/model_memory_anatomy
