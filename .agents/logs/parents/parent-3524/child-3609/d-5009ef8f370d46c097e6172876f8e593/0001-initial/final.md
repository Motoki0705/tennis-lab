#3609 の後方互換4項目を削除し、`codex/parent-3524-issue-3609-primary` にコミットしました。HEAD は `b77a88eb70101768025d01a8f79de7aba9c2468c` です。

- 関連 pytest 227件と pre-commit の Ruff・mypy が通過しました。注釈CLIの1件は共有 Python に `os.pidfd_open` がなく、Python 3.11.17 の一時環境で再実行して通過しました。
- 固定 V6 の `clip_000` は356フレームを読み込め、観測と公開 SceneResult v5 の10配列が一致しました。C23 用の4カメラの球観測も読み込めました。
- gallery の球 v4 表示は合意記録4の保持対象で、選別 v2 の表示は #3579 の担当です。 [合意記録4](https://github.com/Motoki0705/tennis-lab/issues/3524#issuecomment-7434361523) · [#3579](https://github.com/Motoki0705/tennis-lab/issues/3579)

PostgreSQL 17 を含む analytics と prepush を独立ジョブで実行中です。両方の成功確認後に push し、`Closes #3609` を含む ready PR を作成します。 [検証ログとPR本文案]([local path])

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T124246Z_c0dfc6fd7f10_issue-3609-analytics","20261205T124247Z_84e29c55ad89_issue-3609-prepush"]}}