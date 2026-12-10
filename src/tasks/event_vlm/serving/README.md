# Event VLM のローカル配信

## 登録簿の API

`src.tasks.event_vlm.serving.registry.Registry` は `schema_version: 1` の JSON を
`load(path)` と `save(path)` で読み書きする。
`resolve_model(model_id)` と `resolve_dataset(dataset_id)` が登録内容を返す。

`verify_weights(model_id, checkpoint_root=..., format=...)` はファイル本体を
照合し、`model_path`、`adapter_path`、照合済みの `sha256` とファイル別 SHA-256 を返す。
登録簿の重みパスは、呼び出し側が指定する単一の `checkpoint_root` からの相対パス。
`bf16` は統合重み、`lora` は未学習のベースと配信用 adapter、
`lora-training-base` は学習時のベースと元の adapter を使用する。

`list_samples(dataset_id, split, data_root=...)` は固定順の `Sample` を返す。
`resolve_sample(dataset_id, split, sample_id, data_root=...)` で1件を取得できる。
`Sample.kind` は `a1` または `db_qa`。それぞれ既存の SFT `Example` または
DB QA `QaRecord` を `Sample.record` に保持する。
A1 の ID は `candidate_id`、DB QA の ID は `variant_id`。DB QA の train は
`train_balanced.jsonl` の順序を保ち、繰り返しを `/repeat-N` で区別する。
利用できる split は `train` と `val`。

## MVP の登録

[mvp.json](registry/mvp.json) が配信するファイルと入力版を固定する。

| model_id | 学習時のベース | 使用する checkpoint |
| --- | --- | --- |
| `m2-base` | 固定 Hub revision | 未学習 BF16 |
| `m2-a1-e03` | `m2-base` | A1 SFT epoch-03 |
| `m2-mixed-e01` | `m2-base` | 混合 SFT epoch-01 |
| `m2-grpo-runA-e01` | `m2-mixed-e01` | GRPO Run A epoch-01 |

BF16 の照合値は [既存評価の重み識別子](../evaluation/model_files.py) と同じ。
未学習版は Hub ファイル集合、統合版は Hub と統合済みの両ファイル集合を使う。
各ディレクトリ内の隠しファイル・隠しディレクトリを除いた全ファイルの相対パスと、
実バイトから計算した SHA-256 を照合に使う。配信用 adapter は
`adapter_config.json` と `adapter_model.safetensors` の SHA-256 マップを
キー順で JSON にした値を SHA-256 にする。
A1 epoch-03 は当時の BF16 ファイル集合を再現するため
`include_merge_metadata: false` を登録する。meiji-ia の保管原本と同じ9ファイルで
照合する。今回のローカル再現で追加された `merged_checkpoint.json` は
BF16 ディレクトリ外に保管した。学習元は版ディレクトリ直下の `checkpoint.json` で照合する。
現行形式の統合重みでは BF16 ディレクトリの `merged_checkpoint.json` も照合対象に含める。
Run A の学習時ベースは混合 SFT の統合重み。Run A の
`identity.base_checkpoint_sha256` は、その統合前の混合 SFT
`checkpoint.json` を識別する。準備時はその SHA-256 と統合重みの識別子を照合する。
未学習ベースで配信する Run A では、混合 SFT と Run A の LoRA を連結した
rank 32 の PEFT adapter を使う。

`serving.provenance.model_provenance(registry, model_id, knowledge_root=...,
checkpoint_root=...)` が来歴カードを返す。`description` はモデル一覧用。
カードの `training` と `validation` は knowledge のノード ID、`/?node=<id>`、
設定、指標、成果物の SHA-256 を保持する。学習 manifest の SHA-256 は knowledge と
照合済みの `checkpoint.json` の両方で確認する。混合 SFT と Run A は照合済みの
`checkpoint.json` を読み、`knowledge未記録` を表示する。

## E: の正本を配信元に指定する

配信には E: の storage tier ミラーの `ckpt/` を使う。エンジンと gateway の設定では
同じ絶対パスを `checkpoint_root` に指定する。照合 CLI でも同じ値を明示する。
指定先に登録ファイルが揃わない場合や、重み配下のリンク先が指定先の外にある場合はエラーになる。

```bash
W=(.venv/bin/python -m src.tasks.event_vlm.serving)
E_CHECKPOINT_ROOT="$(
  set -o pipefail
  tl storage-tier scan | jq -er '.mirror | strings | select(startswith("/")) | . + "/ckpt"'
)" || exit 1
"${W[@]}" verify --model-id m2-base --checkpoint-root "$E_CHECKPOINT_ROOT" --format bf16
```

## 重みを準備する

リポジトリのルートで前節の `W` を使う。`WEIGHT_STAGE` は E: の作業領域に用意した
準備専用の checkpoint root。`HUB_SNAPSHOT` には固定 revision の取得済み
snapshot を指定する。Hub の収集には `huggingface_hub.snapshot_download` に
登録済みの `source.repo_id`、`source.revision`、`allow_patterns=source.files` を渡す。
統合には [merge-adapter の環境](../sft/training/README.md#evaluate-epoch-checkpoints)
を使う。下記の統合コマンドは CPU で実行する。

```bash
"${W[@]}" prepare --model-id m2-base --checkpoint-root "$WEIGHT_STAGE" \
  --hub-snapshot "$HUB_SNAPSHOT"

# MODEL_ID と RAW_CHECKPOINT は checkpoint ごとに指定する。Run A は混合 SFT の後。
"${W[@]}" fetch-adapter --model-id "$MODEL_ID" --output "$RAW_CHECKPOINT" \
  --rclone-config "$RCLONE_CONFIG"
CUDA_VISIBLE_DEVICES='' "${W[@]}" prepare --model-id "$MODEL_ID" \
  --checkpoint-root "$WEIGHT_STAGE" --checkpoint "$RAW_CHECKPOINT"
"${W[@]}" verify --model-id "$MODEL_ID" --checkpoint-root "$WEIGHT_STAGE" --format bf16
"${W[@]}" verify --model-id "$MODEL_ID" --checkpoint-root "$WEIGHT_STAGE" --format lora
```

`fetch-adapter` は Drive のディレクトリ ID を確認し、`checkpoint.json` と
adapter を `download --verify` で取得する。学習再開用の `state.pt` は不要。
検証済みのローカル取得物を使うときは、同じディレクトリを `--checkpoint` に指定できる。
作業先に完成版がある場合は `verify` で再照合できる。

既知の統合 SHA-256 と一致しない場合は、meiji-ia から保存済みの統合重みを
回収して `prepare --merged-source <取得先>` で照合する。混合 SFT の保存先は
`$TENNIS_MEIJI_IA_ROOT/preparation/mixed-3696/merged/epoch-01`。
meiji-ia へ接続できなければ、そのモデルの配置を止めて親 Issue の担当へ連絡する。

照合済みの版ディレクトリを E: の対応する `ckpt/<version>` に配置し、
[storage tier の手順](../../../../.agents/ops/storage_tier/README.md#cli) に沿って
`tl storage-tier index ckpt/<version>` で登録する。`index` は tree SHA-256 を返し、
監査ログに E: の照合を `verified`（`both_sides: false`）として記録する。
再照合する場合は `tl storage-tier index --dry-run ckpt/<version>`
の tree SHA-256 を登録時と比較する。最後に `verify` の `--checkpoint-root` へ
`$E_CHECKPOINT_ROOT` を渡し、配信する形式ごとにファイルとモデルの SHA-256 を確認する。

## モデル・checkpoint・データセット版を追加する

1. 新しいモデル ID と未使用の `ckpt/<version>` を決める。Hub モデルには
   リポジトリ、commit revision、使用するファイル集合を登録する。
   確定した学習 checkpoint には Drive のパスと ID、学習時ベースの
   `base_model_id` を指定する。Drive CLI の `download --verify` で取得後、
   `"${W[@]}" fingerprint-adapter <取得先>` で `checkpoint.sha256` と
   `adapter.sha256` を得る。
2. 既知の統合 SHA-256 があればその値で `prepare` を実行する。新規統合では
   作業用の登録簿に `merged.sha256: null` を設定し、
   `prepare --candidate --registry <作業用登録簿>` で候補を計算する。
   出力の SHA-256 を登録して `verify` で照合し、E: の正本へ配置・index した後、
   `$E_CHECKPOINT_ROOT` から再照合する。
   学習時ベースにも adapter がある場合は、元の Hub を共通ベースにする
   連結 adapter とその `joined_adapter` の SHA-256 も登録する。
3. 対応する knowledge ノードがあれば ID を指定し、来歴カードで同じ重みを参照することを確認する。
   GRPO Run B は完成した世代を選び、`base_model_id: m2-base` を指定する。
   `WEIGHT_STAGE` に照合済みの `event-vlm-m2-base-v1` を用意し、手順1・2で新しい版を登録する。
   MVP 固定プロファイルに含まれないモデルを配信する場合は、そのモデルの登録に
   `serving_profile` を追加する。たとえば非思考の greedy 条件で配信する場合は
   `{"a1_condition":"run-b-greedy","formats":["bf16","lora"]}` を指定する。
   思考やサンプリングを使う版は `enable_thinking`・`temperature`・`top_p`・`top_k`・
   `max_new_tokens` に実際の既定値を設定する。gateway はプロファイル付きのモデルを
   一覧に出す。起動プランの `models` に ID を加えると、そのエンジンで選べる。
4. データセットには版付き ID、`kind`、`version`、`data/` からの
   manifest パスと SHA-256、提供する split を追加する。
   A1 は SFT release の partition を、DB QA は v2/v3 manifest の
   `train_balanced.jsonl`・`val.jsonl` を読む。新しいデータ版でも同じ kind の読取処理を使う。
   `list_samples` で train・val の件数と代表 ID を確認する。

## エンジンと gateway を使う

[ローカル配信と忠実度照合](engine/README.md) に、vLLM の別環境、共有 queue での起動、
gateway の設定、保存済み評価のリプレイ、配信形式の比較手順を記載している。

[Open WebUI の導入と比較](ui_plugins/README.md)では A1 の同じサンプルで M2 の4モデルと
M4・M5 のリプレイを横並びに表示し、入力映像・条件・来歴を確認できる。
