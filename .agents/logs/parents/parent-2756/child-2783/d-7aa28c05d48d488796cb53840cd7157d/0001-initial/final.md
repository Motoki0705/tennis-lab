#2783 のcourt・ball移設とボール三角測量の分離を `codex/parent-2756-issue-2783-primary` に実装しました。有効な旧パス参照は0件です。Ruff・mypyと重点テスト34件が通過し、保存済み成果物13件を新しい型で読み込んで、移設前と同じ内容に再エンコードできることを確認しました。

`source_digests` は旧12パスの除去、新規15パスの追加、既存38パスの更新でした。互換manifest 12件と厳格照合の実装は基準コミットとバイト一致しています。

指定の回帰スイートを検証ツリー `be7d9749a2c20ece08e416643a6e08dd9e65037f` で起動しました。結果を受領後、先行PR #2791 の状態を再確認し、検証通過後にコミットとready PRの作成へ進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T020203Z_7bd8345c90d3_issue-2783-scene-regression"]}}