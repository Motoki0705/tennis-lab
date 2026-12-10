# 詳細イベント分類のSFTデータセット

`data/event_vlm/event-vlm-sft-v1` は、明治V4短窓、Web注釈の停止時点の部分版、明治V4の採用教師pilotを組み合わせた固定版です。入力manifestのSHA-256は [固定値](__init__.py) にあります。V4の47/11/11クリップとWebの元動画単位のsplitを保持します。

| 保存物 | 内容 |
| --- | --- |
| `manifest.json` | 入力版のhash、splitの用途、元収録の来歴、partitionと集計のhash |
| `{train,val,test}/examples.jsonl` | 候補、窓、競技、分類ラベルと由来。trainの採用22候補には推論教師も含む |
| `{train,val,test}/web/media/` | 720p JPEGから保存PTSに沿って切り出した、前2秒・後3秒の短窓 |
| `DATA_CARD.md`、`statistics.json` | 分布、除外、費用、出典、競技、少数クラスの支持数と不足 |
| `split-isolation.json`、`SHA256SUMS` | 隔離検査と版内のファイルhash |

明治の窓は別の固定版 `meiji-v4-short-windows-v2` を参照します。各参照のSHA-256も行に残し、`verify` で映像の実バイトと照合します。Webの撮影元、媒体とJPEG群の記録はローカルの版から参照できます。Web由来の生成物はプロジェクト内利用に限定します。

## A1・A2と評価入力

A1は全train候補から `status`、`kind`、`subtype` のJSONを作ります。上流の誤分類には照合されたGTを使います。判定不能、時刻ずれ、注釈の除外接触、未確認のFPは `unresolved`、独立監査で確認済みの非接触は `no_event` です。明治V4のラベル疑義は元ラベルと `label_disputed` を併記します。

A2は採用22件の観測、時間順、根拠ID、説明、ラベルをJSONとして使います。教師の入力hashが前後1秒、8 fps、cam0/cam3、640×360の共有入力と一致することを要求します。比較用に同じ候補のA1も作れます。A1と評価入力では、保存された最大窓の範囲で `InputSettings` を指定できます。既定値はV4で同じ共有設定、Webで同じ秒数・fps・画素サイズのcam0です。

`prepare_chat` は、入力計画、先頭表示フレームからの対象秒数を含む質問、学習時のassistant回答を返します。`show_upstream_kind=True` は実際に上流候補がある場合にkindを質問に加えます。val/testは `for_training=False` で質問と映像参照を作り、評価の参照ラベルは行から取得します。Webでは保存した表示順PTSをprocessorの時刻換算へ渡します。

~~~python
from pathlib import Path

from src.tasks.event_vlm.sft.adapters import ModelAdapter
from src.tasks.event_vlm.sft.chat import prepare_chat
from src.tasks.event_vlm.sft.release import Release

release = Release.load(dataset_root, inputs_root, manifest_sha256)
row = release.training("a2")[0]
chat = prepare_chat(row, "a2", for_training=True)
adapter = ModelAdapter.load("M2", Path(processor_cache))
encoded = adapter.encode(
    chat, release.media_root(row, for_training=True), max_length=8192
)
~~~

M1〜M4は [固定revisionのprocessorとtokenizer](../vlm_inputs/README.md) を使います。単一入力のbatchには視覚テンソル、`input_ids`、`attention_mask`、学習時の `labels` があります。最終assistant本文とターン終端を監督し、その他の位置のラベルは `-100` です。出力token数にはターン終端1個を含み、テキストtoken数にはプロンプトと監督対象外の制御tokenを含みます。上限超過は例外として返します。

ツール呼び出しで学習する A1 では、`prepare_chat(row, "a1", for_training=True)` の戻り値を `ModelAdapter.encode(chat, media_root, contact_tool=True)` に渡します。評価と共通の [`render_contact_chat`](../contact_tool.py) が `submit_contact` と正解のターンを描画します。loss の対象は XML 呼び出しとターン終端です。M4 の非思考では空の思考ブロックまでをプロンプトに含めます。M4 で思考の教師を渡す場合は `enable_thinking=True` と `reasoning=...` を指定し、思考本文からターン終端まで監督します。M1 では `ModelAdapter.load(..., contact_tool=True)` で固定 Qwen3.5 の `chat_template.jinja` も読み込みます。

合成動画と固定 tokenizer で、学習用のプロンプト token と評価用の token、教師の nullable 引数、ターン終端を照合できます。vLLM と Outlines がある環境では名前指定の制約も検証します。重みは使いません。

~~~bash
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -n 0 --no-cov \
  -m local_data tests/integration/tasks/event_vlm/test_pinned_contact_tool.py
~~~

`pack_chats` は同じrevisionの学習例を順番に区切り、連結されたtokenとloss label、境界、対応する視覚batchを保持します。`causal_mask()` は同じ例の現在以前の位置だけを許可します。各モデルの位置IDと視覚入力を学習側へ接続する際は、この例ごとの境界を使います。

M4 の A1 学習と再開手順は [学習モジュールの README](training/README.md) を参照してください。

## 再生成と照合

リポジトリルートから実行します。`EVENT_VLM_WEB_CAMPAIGN` はWeb部分版の固定inventoryと各クリップの結果を保存したキャンペーン出力です。`EVENT_VLM_WEB_PREPARED` は準備台帳のある `outputs/chat_annotation`、`EVENT_VLM_WEB_EVIDENCE` は注釈時の720p JPEGと照合receiptを置いた `web-events-v1-evidence` のルートです。新しい出力先を与え、長時間処理は親ローカルjobで実行します。

~~~bash
event_vlm_sft_work=outputs/event_vlm/sft-v1
event_vlm_sft_data=data/event_vlm/event-vlm-sft-v1

.venv/bin/python -m src.tasks.event_vlm.sft web-windows \
  --dataset data/event_vlm/web-events-v1 \
  --campaign "$EVENT_VLM_WEB_CAMPAIGN" \
  --prepared "$EVENT_VLM_WEB_PREPARED" \
  --evidence-cache "$EVENT_VLM_WEB_EVIDENCE" \
  --output "$event_vlm_sft_work/web-windows"

read -r event_vlm_web_sha _ < <(sha256sum "$event_vlm_sft_work/web-windows/manifest.json")
.venv/bin/python -m src.tasks.event_vlm.sft assemble \
  --campaign "$EVENT_VLM_WEB_CAMPAIGN" \
  --web-windows "$event_vlm_sft_work/web-windows" \
  --web-windows-sha256 "$event_vlm_web_sha" \
  --match data/tennis_multiview/matches/match_001 \
  --output "$event_vlm_sft_data"

read -r event_vlm_sft_sha _ < <(sha256sum "$event_vlm_sft_data/manifest.json")
.venv/bin/python -m src.tasks.event_vlm.sft verify \
  --campaign "$EVENT_VLM_WEB_CAMPAIGN" \
  --dataset "$event_vlm_sft_data" --sha256 "$event_vlm_sft_sha"
~~~

`assemble` は `match.json` の登録IDを確認し、試合ディレクトリの `raw/` にあるカメラ動画のSHA-256を固定SFTの元録画と照合します。`verify` は元の候補・ラベル、Webの録画IDと既存split、V4の物理フレーム範囲、両ソースの元録画・クリップ・窓のhash、trainの採用教師との一致を検査します。同一映像の判定は保存来歴とSHA-256に基づきます。映像を加工した転載の検出には別の照合が必要です。

## 混合 SFT

展開済み A1 train 専用リリースと、そのマニフェスト SHA-256 を用意する。DB QA は均衡サンプル JSONL と、同じレコードで作った train バンドルを用意する。 [A1 の展開手順](training/README.md#train-inputs) [DB QA のパック手順](../db_qa/README.md#混合-sft-と-vllm-評価の映像バンドル)

```bash
.venv/bin/python -m src.tasks.event_vlm.sft prepare-mixed-train \
  --model M2 --inputs "$train_inputs" --manifest-sha256 "$a1_train_manifest_sha256" \
  --db-qa-jsonl "$qa_train_balanced" --db-qa-bundle "$qa_train_bundle" \
  --db-qa-bundle-sha256 "$qa_train_bundle_manifest_sha256" --cache "$hf_cache" --output "$mixed"

.venv/bin/python -m src.tasks.event_vlm.sft train --mixed \
  --inputs "$train_inputs" --manifest-sha256 "$a1_train_manifest_sha256" \
  --prepared-inputs "$mixed" --prepared-sha256 "$mixed_manifest_sha256" \
  --cache "$hf_cache" --config "$training_config" --commit "$training_commit" --output "$training_output"
```

`mixed_manifest_sha256` は `prepare-mixed-train` が返す `tool_call/manifest.json` の SHA-256。学習には同じ A1 リリース、モデル、最大長を指定する。Web A1 を再利用する場合は `prepare-mixed-train` に `--prepared-inputs` と既存 A1 キャッシュの `tool_call/manifest.json` の `--prepared-sha256` を併せて渡す。再利用するキャッシュは A1 リリース、固定モデル・revision、processor 版、非思考のツール呼び出し形式、最大長が一致するものを使う。

## 実token計測

[入力utilityの依存環境](../vlm_inputs/README.md#environment)を用意し、固定モデル資産のキャッシュを指す `TENNIS_VLM_HUB_CACHE` を設定します。Webの可変PTSの例、明治の上流kindあり・なしのA1、採用教師22件のA2を同じ短窓条件で計測します。2,048、4,096、8,192 tokenの上限超過と、代表例のpacking境界も記録します。

~~~bash
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python -m src.tasks.event_vlm.sft measure \
  --dataset "$event_vlm_sft_data" --sha256 "$event_vlm_sft_sha" \
  --cache "$TENNIS_VLM_HUB_CACHE" --output "$event_vlm_sft_work/token-counts.json"

.venv/bin/python -m pytest -n 0 --no-cov \
  tests/unit/tasks/event_vlm/sft tests/integration/tasks/event_vlm/test_media_inputs.py
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -n 0 --no-cov \
  tests/integration/tasks/event_vlm/test_pinned_processors.py
~~~
