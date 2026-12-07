# Analytics-DB 由来 動画 QA 自動生成パイプライン

分析 DB（`src/tennis_scene/analytics/db/`）の固定スナップショットから、全 12 種類の動画 QA 教師データを決定論的に生成・均衡サンプリング・型付き採点するためのモジュールです。

## 設計方針と provenance 契約

1. **読み取り専用・決定論的生成**: 固定 DB スナップショット JSON（SHA-256 固定）から同一入力で同一の `question_id`・`variant_id`・`manifest.json` を再現します。
2. **test 分割の厳格除外と split リーク防止**: `test` クリップはメタデータ（`match_point_key` の split 跨ぎ検査・クリップ時間重複検査・隣接クリップ境界ガード）のみに使用し、QA 生成からは機械的に除外します。
3. **未確定事実の除外と出典 3 段階（`provenance_tier`）**:
   - `tier1_direct`: 採用済み `certain` 接触注釈・人手確認済み `high` GT に直接基づく QA
   - `tier2_derived`: 解決済み打者・選手対応・選手位置・観測着弾幾何・主ネット通過・サーブ結果導出を含む QA
   - `tier3_uncertain`: `probable` / `uncertain` 接触や `ai_draft` / `low` 確度 GT に由来する QA（保存版に残しつつ、学習混合率・評価内訳を独立制御可能）
   - `adopted_in_v4=false`、`in_point=false`、`landing_source_kind!="observed"`、`landing_result="uncertain"`、`serve.result="unknown"`、`terminal_cause in ("unknown", "other")`、固定窓境界近傍（`±0.125s`）は肯定教師から除外します。

## マルチカメラ入力レイアウト（2〜4 カメラ・ランダムサンプリング）

明治 4 カメラ（`cam0`〜`cam3`）からサンプルごとに決定論的シードで **2〜4 カメラ** をサンプリングし、カメラ数に応じてレイアウトを切り替えます（[camera_layout.py](../camera_layout.py)）：

| カメラ数 | レイアウト (`VideoLayout`) | VLM への動画アイテム数 | プロンプト記述 |
| ---: | --- | ---: | --- |
| 1〜2 | `separate`（従来通り） | 1〜2 本 | `The views are presented in this order (...)` |
| 3 | `horizontal_3`（1×3 横連結） | 1 本 | `The 3 views are tiled horizontally from left to right (...)` |
| 4 | `grid_2x2`（2×2 グリッド連結） | 1 本 | `The 4 views are tiled in a 2x2 grid (...)` |

## 全 12 種 QA の個別動画入力設計

全 12 種について、必要な視覚的根拠・時間窓・サンプリング方式（一様／重要区間高密度の非一様）・解像度を個別に定義しています（正本: [video_design.py](video_design.py)）。M2（Qwen3.5-4B、空間 32×32 px/token・時間 2 frames/step）で全件 `max_length = 8,192` 内に収まるよう設計しています。

| # | `question_type` | 回答に必要な視覚的根拠 | 動画の開始・終了条件 | サンプリング / 最大フレーム | セル解像度 (2cam / 3cam / 4cam) |
| ---: | --- | --- | --- | --- | --- |
| 1 | `contact_classification` | 打球準備・接触瞬間・直後軌道 | `[target - 1.0s, target + 1.0s]` | 一様 8 fps / 17f | 640×360 / 480×288 / 480×288 |
| 2 | `same_player_pair_comparison` | 連続2打球の打者外観・移動連続性 | `[shot1 - 0.5s, shot2 + 0.5s]` | 非一様 (打球±0.5s 4 fps, 中間 1 fps) / 24f | 480×288 / 416×256 / 416×256 |
| 3 | `net_zone_player_count` | 打球瞬間の4選手とライン配置 | `[shot - 0.5s, shot + 0.5s]` | 一様 4 fps / 5f | 640×360 / 480×288 / 480×288 |
| 4 | `shot_course` | 打球〜着弾の横方向コース | `[shot - 0.3s, bounce + 0.3s]` | 一様 6 fps / 16f | 512×288 / 448×256 / 448×256 |
| 5 | `landing_line_call` | バウンド位置とライン境界 | `[shot - 0.2s, bounce + 0.5s]` | 非一様 (バウンド±0.35s 8 fps, 他 4 fps) / 18f | 640×360 / 480×288 / 480×288 |
| 6 | `shot_to_bounce_duration` | 打球〜着弾の経過時間 (±0.125s) | `[shot - 0.3s, bounce + 0.3s]` | 一様 8 fps / 20f | 480×288 / 416×256 / 416×256 |
| 7 | `net_split_time_comparison` | 打球→ネット vs ネット→着弾時間比 | `[shot - 0.2s, bounce + 0.3s]` | 一様 8 fps / 20f | 480×288 / 416×256 / 416×256 |
| 8 | `bounce_within_fixed_window` | 固定窓内に最初のバウンドが入るか | `[shot - 0.25s, shot + 0.75s]` 固定窓 | 一様 8 fps / 9f | 640×360 / 480×288 / 480×288 |
| 9 | `interval_shot_count` | ラリー区間内の総打球数 | `[first_shot - 0.5s, last_shot + 0.5s]` | 一様 2 fps / 32f | 384×224 / 384×224 / 384×224 |
| 10 | `serve_result` | サーブ打球・ネット・着弾・返球 | `[serve - 0.5s, evidence_end + 1.0s]` | 非一様 (根拠区間 6 fps, 後続 2 fps) / 24f | 480×288 / 416×256 / 416×256 |
| 11 | `point_terminal_cause` | 決着打球・終端瞬間・直後の様子 | `[deciding - 1.5s, terminal + 2.5s]`（次クリップ -2.0s ガード付き） | 非一様 (決着区間 6 fps, 後続 2 fps) / 24f | 480×288 / 416×256 / 416×256 |
| 12 | `point_winner_side` | サーブ側特定・決着・**ポイント終了後の選手リアクション** | `[point_start, terminal + 4.0s]`（次クリップ -2.0s ガード付き） | 非一様 (冒頭・決着 4 fps, リアクション 2 fps, 中盤 1 fps) / 32f | 384×224 / 384×224 / 384×224 |

> **ポイント終了後リアクション窓の重複防止**: `point_terminal_cause` と `point_winner_side` は元録画からクリップ末尾を超えて延長できますが、全 split（`test` 含む）の隣接クリップ開始時刻に対して必ず `next_clip_start - 2.0s` を上限ガードとして適用し、別 split とのフレーム重複ゼロを機械的に保証します。リアクションは補助的な視覚根拠とし、正解ラベルは DB の確定情報のみを使用します。

## CLI 実行例（スナップショット取得から初期版生成まで）

標準の `analytics export --ingest-run` は `player_position_samples` を除外するため、本パイプラインの `snapshot` サブコマンドで全必須テーブルを単一の読み取り専用トランザクションから取得します。

```bash
# 1. 固定 ingest から全必須テーブル（player_position_samples 含む）を決定論的スナップショット出力
.venv/bin/python -m src.tasks.event_vlm.db_qa snapshot \
  --ingest-run-id 1 --docker-container tennis-web-production-db \
  --output outputs/event_vlm/db_qa/snapshot_meiji_v6.json

# 2. スナップショットと元録画から全 12 種 QA・均衡 1 巡・manifest（SHA-256 固定）を生成
.venv/bin/python -m src.tasks.event_vlm.db_qa generate \
  --snapshot outputs/event_vlm/db_qa/snapshot_meiji_v6.json \
  --raw-video-dir data/tennis_multiview/raw/meiji_4cam/video_000 \
  --gt-release-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654 \
  --output outputs/event_vlm/db_qa/meiji-v6-db-qa-v2 \
  --camera-seed 3668 --min-cameras 2 --max-cameras 4 \
  --sample-seed 3668 --sample-rounds 1 --max-per-bucket 20 --max-per-question-type 80
```
