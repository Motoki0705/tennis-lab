# #3279 実装指示（C15: 共同最適化の第1段。詳細イベント注釈を入力にしたベースラインと評価基盤）

子 Issue #3279 の本文（`gh issue view 3279`）の目的・範囲・受入条件を満たしてください。

## 背景
- multiview-v6 は #2882 で公開・検証済みです（`data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6`、公開 commit は main の `455ef5c08`）。イベント注釈は V5 とバイト一致です。
- 試合設定と競技規則の契約は、C12（#3103、PR #3123）で main に入りました。`ScoringRules`・`MatchSetup`・`initial_states`・`MatchState`・`point_context`・`ServiceState` を使ってください。明治 4cam はソフトテニスの9ゲーム・ダブルスです。
- 現行の C3（`src/tennis_scene/analytics/point_outcome/`）は、rule stream を根拠にしています。Hybrid モードで `point_rule` を選ぶと入力方針のエラーになります（analytics の README）。詳細注釈を根拠にする条件は、新しい明示的な条件として作ってください。
- 同じ親の下で、C16（選手の観測候補）を並行して進めます。C16 の出力をこのタスクの必須の入力にしないでください。C14（#3276、V6 での統計の再抽出）も並行しています。

## 進め方
1. まず、評価用の正解の出典・範囲・欠けを監査し、どの情報を入力に使い、どれを評価専用にするかの一覧を作ります。
2. 詳細注釈を状態機械の根拠へ渡すアダプターと、方式を差し替えられる評価基盤を作り、ベースラインを評価します。
3. 失敗の分類では、後続の観測（チェンジサイド、サーブ順、ゲーム成立）があれば先行するポイントを絞り込めた箇所を、特に件数で示してください。次の段の方式の設計に使います。

## 共通の約束
- 共有の `.venv` で `uv sync` を実行しない（GPU のパッケージが消える）。analytics の PostgreSQL のテストでは、`uv.lock` で固定した版の `sqlalchemy`・`psycopg`・`alembic` を展開済みの `.claude/worktrees/parent-2748-issue-2914-primary/outputs/analytics-test-deps` を `PYTHONPATH` で渡す。
- 静かなフォールバックを作らない。互換のための shim や別名を残さない。`*_cache_compatibility.json` は変えない。
- 対象データは meiji_4cam だけ。V6 の公開物（`data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6` と `multiview-v6-identity`）と、V4・V5 の公開物は変えない。
- PR の本文と Issue のコメントは日本語で書く。ローカルの絶対パス、セッション ID、メールアドレスを公開の文章に書かない。
- 長い実行（push 前の規約テストを含む）は、ローカルジョブとして起動し、job ID を `kind: "local"` で宣言してターンを終える。
- 判断が必要なこと、受入条件を変える必要があることは、実装せずに `needs_parent` で返す。
- 報告には、受入条件ごとの結果と証拠、完全な HEAD、PR の URL を書く。PR の CI の完了は待たずに `state: "done"` を返す。
