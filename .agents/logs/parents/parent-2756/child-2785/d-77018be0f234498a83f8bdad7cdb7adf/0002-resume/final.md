#2785 の12モジュールを `body/`・`events/`・`scene/` に移し、先行PR #2803 をベースに ready PR を作成しました。 [PR #2816](https://github.com/Motoki0705/tennis-lab/pull/2816)

- ブランチ `codex/parent-2756-issue-2785-v2`、HEAD `4c1601a5a44217453d9bf8f96b3d48323a81a83a`
- `components/` 直下は `__init__.py` のみで、有効な旧パス参照は0件です。回帰テスト1,939件（PostgreSQL結合20件を含む）、Ruff、mypy が通過しました。
- 標準経路の39ノードで接続とIO契約が一致し、移行前に保存した7成果物を新しい型で読み込めました。キャッシュの再計算範囲はPR本文に記載しました。
- 実動画でのGPU推論と運用キャッシュの再計算は未実施です。PR CIは起動済みで、結果確認は親のレビュー進行に引き継ぎます。 [CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/46220573978)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}