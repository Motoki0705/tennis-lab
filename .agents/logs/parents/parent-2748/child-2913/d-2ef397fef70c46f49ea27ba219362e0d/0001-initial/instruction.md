# #2913 実装指示（#2748 Phase 2 / S3: クリップ間選手 ID の取込み・ダブルスのペア幾何・A/B アンカー・サーブ試行）

## 目的
#2775 の選手 ID 連結の出力を入力として、打球・ポイントを試合内の個人・ペア・得点チーム A/B へ帰属できるようにし、確認済みのポイント文脈からサーブ試行を構成する。子 Issue #2913 の「具体的な変更内容・対象範囲」と Acceptance checklist をすべて満たす。

## 実装の要点（詳細は子 Issue）
1. 選手 ID の取込み: `src/tennis_scene/player_identity/sidecars.py` の `load_player_identity_sidecars` と SceneResult v5 の同一性配列・`metadata.player_identities` を使い、`player_identity_maps` へ保存する。`local_player_id` は `player_track_id`（S2 の `shot_hitter_estimates.local_player_id` と同じ値）。`mixed_track` は `frame_intervals` ごとの行、未確定は `global_player_id=NULL`、出典（`annotation`[local path]`auto_link`）・method・margin_kind・links の SHA-256 を根拠に保持する。サイドカーの `base_manifest_sha256` で既存の V4 ingest run（S1）と照合し、不一致は拒否する。`auto_link` 由来の fixture で v6 相当の入力も検証する。
2. ペア幾何: ダブルスは安定在場区間の root Y 側で同じ側の 2 人の global ID 集合をペアにし、`pair_key` は global ID 集合から決める（コートチェンジで不変）。`court_side`・区間・根拠を `team_pair_assignments` に保存する。シングルスは個人をそのまま得点単位にする経路も fixture で検証する。人数不足・矛盾・ID 未確定は unresolved。
3. A/B アンカー: `projects.json` の match（sides・first_server）、確認済み clip score の server、V4 サーブイベントの side と S2 のサーブ打者などの確認済み根拠でペアと A/B を対応付ける。位置だけで A/B を決めない。矛盾は unresolved として診断に出す。
4. サーブ試行: README の手動補足の規則（let は同じ番号で replay_index を進める、DF の条件など）と整合させて、確認済み文脈・V4 の serve／service_let／fault 系イベント・手動補足から `serve_attempts` を構成する。明示されない初期状態・結果は unknown。最初の shot を 1st と決め打ちしない。勝者・終了原因を推定しない。
5. 打球の帰属: S2 打者の local index と元フレームで `player_frame_global_id_index[p,t]` を引き、個人・ペア・A/B へ辿れる帰属を根拠付きで提供する（新しい保存先が必要なら最小のスキーマ追加と Alembic revision、不要なら DB の結合で再生成できる読み出し API）。`-1` は保留。S5/S6（#2914）がこの帰属を読むので、読み出しの契約を README に書く。
6. CLI（既存 `python -m src.tennis_scene.analytics` のサブコマンド）・JSON／CSV・scoped export への接続、README 更新。
7. multiview-v5 全 69 clip の監査: ペア対応の精度（v5 の GT 同一性と projects.json を基準）・保留数、A/B アンカーとコートチェンジの検証、サーブ試行数と unknown の内訳。閾値は train/val で決める。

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
