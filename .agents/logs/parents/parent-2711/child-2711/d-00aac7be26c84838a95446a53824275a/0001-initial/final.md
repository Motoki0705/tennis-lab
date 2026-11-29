#2711 の実装をコミットしました。bootstrap、`spin setup`、clean-install が同じセットアップ処理を使います。`doctor` は用途別に診断し、導入ガイド3言語のサンプル成功判定を schema v3 に揃えました。

- ブランチ `codex/parent-2711-issue-2711-primary`
- HEAD `5b3a408f3be288428f51be4e1ab3164633b30538`
- 関連テスト230件、Ruff、mypy、pre-commitが通過しました。実worktreeでは共有 `.venv`・`ckpt`・`data` の実体を表示して終了コード1で停止しました。

独立cloneでのCPU・GPU開発環境とscene準備の検証を起動済みです。scene検証はpreflightまでで、GPU推論は未実施です。結果を確認してからpushし、受入条件ごとの証拠を記載したready PRを作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T035340Z_5b219a3565d4_spin2711-dev","20261129T035341Z_dedda89d9bce_spin2711-scene"]}}