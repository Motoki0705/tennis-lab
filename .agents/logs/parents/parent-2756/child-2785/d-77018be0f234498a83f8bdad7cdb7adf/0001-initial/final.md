#2785 の12モジュールを `body/`・`events/`・`scene/` に移し、利用側の参照を更新しました。`components/` 直下は `__init__.py` のみです。`rg` で有効な旧パス参照が0件であることと、境界テストがフラット配置の再導入を検出することを確認しました。

Ruff・mypy・`git check-ignore`・重点テスト10件が通過しました。標準経路のCPU fixtureでは、移行前後で39ノードの接続とIO契約、7成果物のペイロードと配列が一致し、旧成果物も新しい型で読み込めました。mypy の部分検査に合わせ、イベント再生の検証件数に `int` の型注釈を付けました。

`source_digests` は12パス削除、15パス追加、20パス更新でした。全 `src` を使う標準系と `multiview_scene` は次回実行時に新しいキャッシュキーを使います。`multiview_pose` と `multiview_tracking` のダイジェストは一致しました。

PostgreSQL を含む全指定回帰を、共有 `.venv` とは別の一時環境で起動しました。ブランチ `codex/parent-2756-issue-2785-v2` の検証対象ツリーは `6a59e95f5c1d3f2b1cf9bc38bf75a65026885e88` です。回帰結果を受けてコミットし、先行PRの状態を再確認して ready PR を作成します。 [先行PR #2803](https://github.com/Motoki0705/tennis-lab/pull/2803)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T031646Z_896bcd05f732_issue-2785-regression"]}}