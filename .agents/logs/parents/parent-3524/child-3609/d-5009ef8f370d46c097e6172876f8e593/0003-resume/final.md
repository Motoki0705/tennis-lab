[PR #3620](https://github.com/Motoki0705/tennis-lab/pull/3620) のレビュー指摘2件を修正し、`codex/parent-3524-issue-3609-primary` にコミットしました。HEAD は `3fe3fefe101efbfb39c05b1ebe26e0874d9f05a1` です。

- 球 v4・選別 v2 は、入力固定と保存済みビルドの再利用で拒否されます。同じ判定を digest で開く `action=load` は成功しました。
- GVHMR の README に `additive-finite` の要件と、新しいエンジンの export・build 手順を記載しました。
- 関連テスト33件と pre-commit が通過しました。固定 V6 の `clip_000` では、356フレームの保存観測と公開 SceneResult v5 の10配列が一致しました。

analytics と prepush を実行中です。両方の成功を確認してから同じ PR に push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T131351Z_30c6baa28c01_issue-3609-major-analytics","20261205T131351Z_2b5c39b3b687_issue-3609-major-prepush"]}}