レビュー指摘2件を修正し、同じブランチ `codex/parent-3524-issue-3609-primary` に push しました。PR 本文に検証結果を追記しました。 [PR #3620](https://github.com/Motoki0705/tennis-lab/pull/3620)

HEAD は `3fe3fefe101efbfb39c05b1ebe26e0874d9f05a1` です。

- 球 v4・選別 v2 を入力固定と保存済みビルドの再利用で拒否し、同じ判定を digest で開く `action=load` は成功することを確認しました。
- GVHMR の README に `additive-finite` の要件と、`export gvhmr` からの再ビルド手順を記載しました。
- 関連回帰33件、PostgreSQL 17 を含む analytics 727件、prepush 440件、pre-commit が通過しました。固定 V6 の `clip_000` は356フレームを読み込め、保存観測と公開 SceneResult v5 の10配列が一致しました。

TensorRT の実GPU検証は未実施です。新しい HEAD の CI は実行中です。 [CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/47524480607)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}