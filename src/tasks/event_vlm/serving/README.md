# Event VLM のローカル配信

## 登録簿の API

`src.tasks.event_vlm.serving.registry.Registry` は `schema_version: 1` の JSON を
`load(path)` と `save(path)` で読み書きする。
`resolve_model(model_id)` と `resolve_dataset(dataset_id)` が登録内容を返す。

`verify_weights(model_id, checkpoint_root=..., format=...)` はファイル本体を
照合し、`model_path`、`adapter_path`、照合済みの `sha256` とファイル別 SHA-256 を返す。
`bf16` は統合重み、`lora` は未学習のベースと配信用 adapter、
`lora-training-base` は学習時のベースと元の adapter を使用する。

`list_samples(dataset_id, split, data_root=...)` は固定順の `Sample` を返す。
`resolve_sample(dataset_id, split, sample_id, data_root=...)` で1件を取得できる。
`Sample.kind` は `a1` または `db_qa`。それぞれ既存の SFT `Example` または
DB QA `QaRecord` を `Sample.record` に保持する。
A1 の ID は `candidate_id`、DB QA の ID は `variant_id`。DB QA の train は
`train_balanced.jsonl` の順序を保ち、繰り返しを `/repeat-N` で区別する。
利用できる split は `train` と `val`。
