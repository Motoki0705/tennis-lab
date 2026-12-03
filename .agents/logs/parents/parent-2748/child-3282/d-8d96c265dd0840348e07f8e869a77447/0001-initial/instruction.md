# #3282 実装指示（C16: V6 の選手3D・ID から、サーブ・チェンジサイドの観測候補を作る）

子 Issue #3282 の本文（`gh issue view 3282`）の目的・範囲・受入条件を満たしてください。

## 背景
- multiview-v6 は #2882 で公開・検証済みです（公開 commit は main の `455ef5c08`）。V5 からの主な改善は、人物の追跡・身体配置・ID 連結です。
- 選手 ID の出典は2つあります。両者を混ぜないでください。
  - 公開物の中の標準の GT リンク: `videos/video_000/player_identity_links.json` と `identity_registry.json`。状態は accepted 271・mixed_track 2・unresolved 3 です。
  - 別置きの自動連結: `benchmarks/multiview-v6-identity/<manifest の SHA-256>[local path]`
- 身体が配置されているのに GT の ID が付かない行が1,970あります（clip_013 で466、clip_054 で751、clip_056 で751、clip_062 で2）。
- 試合設定と競技規則の契約は、C12（#3103、PR #3123）で main に入りました。`MatchState`・`point_context` が、サーバー・エンド・サービスコートの期待値を返します。明治 4cam はソフトテニスの9ゲーム・ダブルスで、通常のゲームではサーブ側のチームが2ポイントずつ交互にサーブします。
- 既存の部品も確かめてください: `src/tennis_scene/analytics/identity/`（S3 のペア幾何・A/B アンカー・サーブ試行）、C3 の `identity/serves.py`。
- 同じ親の下で、C15（#3279、ベースラインと評価基盤）を並行して進めます。出力の契約は、C15 の評価基盤から読める形にしてください。ただし、C15 の完成を待たないでください。

## 共通の約束
- 共有の `.venv` で `uv sync` を実行しない（GPU のパッケージが消える）。analytics の PostgreSQL のテストでは、`uv.lock` で固定した版の `sqlalchemy`・`psycopg`・`alembic` を展開済みの `.claude/worktrees/parent-2748-issue-2914-primary/outputs/analytics-test-deps` を `PYTHONPATH` で渡す。
- 静かなフォールバックを作らない。互換のための shim や別名を残さない。`*_cache_compatibility.json` は変えない。
- 対象データは meiji_4cam だけ。V6 の公開物（`data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6` と `multiview-v6-identity`）と、V4・V5 の公開物は変えない。
- PR の本文と Issue のコメントは日本語で書く。ローカルの絶対パス、セッション ID、メールアドレスを公開の文章に書かない。
- 長い実行（push 前の規約テストを含む）は、ローカルジョブとして起動し、job ID を `kind: "local"` で宣言してターンを終える。
- 判断が必要なこと、受入条件を変える必要があることは、実装せずに `needs_parent` で返す。
- 報告には、受入条件ごとの結果と証拠、完全な HEAD、PR の URL を書く。PR の CI の完了は待たずに `state: "done"` を返す。
