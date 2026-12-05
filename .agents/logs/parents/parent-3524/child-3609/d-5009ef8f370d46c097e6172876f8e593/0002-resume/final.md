#3609 の後方互換4項目を削除し、`Closes #3609` を含む ready PR を作成しました。 [PR #3620](https://github.com/Motoki0705/tennis-lab/pull/3620)

ブランチは `codex/parent-3524-issue-3609-primary`、HEAD は `b77a88eb70101768025d01a8f79de7aba9c2468c` です。

- 関連回帰227件、PostgreSQL 17 を含む analytics 727件、prepush 440件、pre-commit の Ruff・mypy が成功しました。注釈CLIの1件は `os.pidfd_open` が使える Python 3.11.17 の一時環境で再実行し、通過しました。
- 固定 V6 の `clip_000` は356フレームを読み込め、保存観測と公開 SceneResult v5 の10配列が一致しました。
- gallery の球 v4 表示は合意記録4の保持対象で、選別 v2 の表示は #3579 の担当です。 [合意記録4](https://github.com/Motoki0705/tennis-lab/issues/3524#issuecomment-7434361523) · [#3579](https://github.com/Motoki0705/tennis-lab/issues/3579)

TensorRT は CPU 上で宣言とエンジンプロファイルを検証しました。実GPU推論は未実施です。PR CI は実行中で、親の進行CLIが結果を照合します。 [CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/47521730003)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}