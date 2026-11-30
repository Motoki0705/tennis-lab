# #2914 実装指示（#2748 Phase 2 / S5・S6: 手動結果の結合と基本スタッツ・条件別得点／ミス集計・根拠照会・69 clip 監査）

## 目的
確認済みの手動結果を point・shot に結合し、指標辞書の基本スタッツと打点高・コース・深さ別の得点率・ミス率を、分母・重複・欠測の規則どおりに PostgreSQL から再生成できるようにする。集計値から point・shot・元映像フレーム・3D・手動ラベルへ遡れるようにする。子 Issue #2914 の「具体的な変更内容・対象範囲」と Acceptance checklist をすべて満たす。

## 実装の要点（詳細は子 Issue）
1. S5 手動結果結合: S1 ingest の `points`（confirmed の勝者・server・score before/after、終了原因と出典、手動補足）を最終打球・サーブ試行へ対応付ける。DF・ネットの二重計数、let の誤集計、先行 shot への誤帰属を防ぐ。S4 の幾何上の in/out 候補との矛盾は診断にし、手動値を変更しない。confirmed 以外を勝者確定に使わない。
2. S6 集計: `analytics/metrics.py` の全 metric を team・pair・player の対象ごとに `MetricRecord` として生成し、`db/snapshots.py` の `insert_metric_snapshot()` で `metric_snapshots` に保存する。`MatchPointId` の重複除去、分母0の unavailable、unknown の partial、source_ids の規則を守る。S4 の `s4_bins.v2`（打点高・左右レーン・深さ）で条件別 point 得点率と打球ミス率（`filters.shot_role` 付き）を出す。
3. 個人・ペア・サーブ試行が必要な指標は、#2913（S3）が保存する `player_identity_maps`・`team_pair_assignments`・`serve_attempts` を読む。S3 がマージされるまでは、これらのテーブルへ直接行を入れた fixture で実装・検証する。S3 の打球帰属の読み出し API が main に入ったら取り込んで使い、同じ帰属を独自に再実装しない。S3 の成果を必要としない指標（手動スコアによる team の point 指標など）は先に実データで検証してよい。
4. 根拠照会: 集計セルの分子・分母に使った shot／point の一覧、元動画フレーム、V4 シーンのパス、注釈・推定の出典を返す CLI と export。
5. 親 Issue #2748 の評価計画の境界 fixture をすべてテストにする。
6. multiview-v5 全 69 clip の PostgreSQL 監査: 列ごとの抽出可能率、計数、同一入力の2回の再生成で計数・対象 ID・除外理由が一致すること、集計から元フレームへの遡及。結果を `knowledge/runs/` に記録する。S3 依存の指標の実データ監査は S3 のマージ後に main を取り込んで行う。S3 が未マージのうちに他の作業が終わったら、その時点の結果で PR を作って `state: "done"` を返し、未実施の監査を本文に明記する（親が S3 のマージ後に続きを指示する）。

## 共通の前提・制約
- 作業は親が `run-worker --from origin/main` で用意した専用 worktree で行う。PR 作成直前に `git fetch origin` し、`origin/main` を取り込んでから `--base main` の ready PR を作る。本文は日本語で `Closes #<この子Issue>` を書く。
- 仕様の正本は子 Issue 本文と親 Issue #2748 本文（指標辞書・出力契約・評価計画・境界 fixture の表）。`src/tennis_scene/analytics/README.md` と `analytics/metrics.py`・`db/models.py` の既存契約に従い、同じ事柄を2か所に書かない。静かなフォールバックを作らない（欠測・未確定は理由付きで明示する）。
- 入力データ: `data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5`（v4 の配列・イベントを共有し、SceneResult v5 で独立4視点 GT の選手同一性を持つ。69 clip、47/11/11 split、ダブルス 4 人[local path]）、`multiview-v4`、`data/tennis_multiview/processed/meiji_4cam/projects.json`。最終の確定集計は #2882 の `multiview-v6`（`auto_link` の同一性）で後日行うため、manifest SHA-256 を明示指定して同じ経路で差し替えられる設計にする。
- 人間の判断（2026-11-29）: クリップ間 Re-ID は #2775 の出力（SceneResult v5 の global ID と `player_identity_links` サイドカー）を使い、#2748 では Re-ID（E7_swap_margin 等）を再実装しない。
- 並行作業: #2753 の PR #2827（open）が `analytics/README.md`・`db/models.py`・`export.py`・`geometry.py`・`ingest/v4_reader.py`・`point_outcome/`・`clip_studio/score_chain.py` を変更し、Alembic revision `0003_point_predictions` を追加している。これらのファイルの変更は必要最小限にし、`git fetch origin pull/2827/head` との仮マージで競合と Alembic の head を確認して PR 本文に書く。新しい Alembic revision が必要なら main の head に続け、#2827 が先にマージされたら取り込んで head を1本に保つ。#2827 の自動推定（point_outcome）を手動確認済みの値として使わない。
- 兄弟 Issue: #2913（S3: 選手 ID・ペア・A/B・サーブ試行）と #2914（S5/S6: 手動結果結合・集計・根拠照会・69 clip 監査）を並行で実装する。境界は `db/models.py` に定義済みの `player_identity_maps`・`team_pair_assignments`・`serve_attempts`（S3 が書く）と `metric_snapshots`（S5/S6 が書く）。相手の担当範囲のファイルを先回りして実装しない。
- 共有 `.venv` で `uv sync` を絶対に実行しない（GPU パッケージが消える）。PostgreSQL テストは `uv.lock` 固定版の `sqlalchemy`・`psycopg`・`alembic` を worktree 内の Git 管理外ディレクトリ（例 `outputs/analytics-test-deps/`、`git check-ignore` で確認）へ展開して `PYTHONPATH` で渡し、PostgreSQL 17 を独立ポートで起動して検証後に片付ける。1分以上かかる pytest や監査は `parent.local_jobs` で起動して待つ。
- テストは設計してから書く（`tests/README.md`）。単体テストと PostgreSQL 結合テスト、`db check`、変更した Python の pre-commit（Ruff・mypy）を通す。
- `src` の Python を変えると全 src の source identity が変わる。互換 manifest（`pipeline/provenance/*_cache_compatibility.json`）は変更せず、PR 本文に「analytics のみの変更で、全 src identity を使う経路が次回再計算される」旨と互換 manifest 適用後 digest の変化有無を書く。
- 実データの監査結果・閾値決定の記録は `knowledge/runs/` に残す（knowledge-control skill）。test split で閾値を調整しない。

## 完了時の報告
ready PR の番号・完全な HEAD・base、受入条件ごとの対処、検証結果（件数・所要時間）、69 clip 監査の主要な数値、#2827 との仮マージ結果、未確認事項を PR 本文と報告に書き、PR CI の完了前に `state: "done"` を返す。
