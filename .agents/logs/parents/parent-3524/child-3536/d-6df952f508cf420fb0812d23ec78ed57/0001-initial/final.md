#3536 の旧OpenCV版Clip Studio、専用3部品、専用テスト20件を削除し、READMEを更新しました。

- ブランチ `codex/parent-3524-issue-3536-primary`
- HEAD `9e54c26256b56c326bc9b3b67281351fd51b2bbb`
- 指定のpytestは186件成功（16.31秒）。Ruff、mypy、`git diff --check` も通過しました。
- `prepush` は同じHEADで実行中です。pushとready PRの作成は保留中です。 [検証記録](https://github.com/Motoki0705/tennis-lab/issues/3536#issuecomment-7433205246)

指定の `rg` に一致する14行はすべて保存済みのpytestログにあり、その1ファイルを除くと0件です。過去の実行証拠を保存し、このファイルを受入検索から除外してよいか、親の判断をお願いします。 [該当ログ](https://github.com/Motoki0705/tennis-lab/blob/b282ea47694c39fcb48cc12bcb474990171b46a7/knowledge/runs/run-i935-context-budget-r28-20261001/restack-tests.log#L887)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T061346Z_5e114dde8816_i3536-prepush"]}}