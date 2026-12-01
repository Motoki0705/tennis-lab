PR #2786 の正式レビュー（round 1）で以下 3 件の major 指摘を受領しました。すべて妥当であり、全 3 件を採用して修正・テスト追加・`multiview-v5` 再生成・再検証・commit/push まで実施してください（PR CI 完了前に `state: "done"` で終了してください）。

## 対応する major 指摘（全 3 件採用）

### 1. 同じローカルトラック ID に別々の確定 ID を割り当てられる
- 根拠: `src/tennis_scene/player_identity_schema.py:79` と `src/tennis_scene/analytics/hitter.py:62`
- 修正:
  - `validate_scene_player_identities`（v5）で、`player_track_ids`（および `per_player[*]["player_track_id"]`）が同一クリップ内の全行 `0..P-1` で重複しないこと（一意性）を必ず検証し、重複がある場合は明示例外で拒否すること（異なるグローバル ID を持つ 2 行が同じ `player_track_id` を持つケースを含む）。
  - 回帰テストを `tests/unit/tennis_scene/test_scene_result_v5.py` に追加すること（`player_track_ids` と対応メタデータの 2 行がともに `3` で別々の確定 ID を持つケースが `validate_scene_result_arrays` で拒否されること）。

### 2. 旧版の読込が v5 の同一性メタデータを検証せずに返す
- 根拠: `src/tennis_scene/player_identity_schema.py:72`
- 修正:
  - `version < 5` の早期検証で、5 つの v5 配列だけでなく予約キー `"player_identities" in result.metadata` の混入も必ず拒否すること（保存境界 `save_scene_result`・読込境界 `load_scene_result` の両方で拒否されること）。
  - v4 の NPZ に対して `scene.json` 側へ `metadata.player_identities` だけを混入させたケースが `save_scene_result` および `load_scene_result` で拒否される回帰テストを追加すること。

### 3. 既存のリンク契約と非互換な動画サイドカーが同じ版を名乗る
- 根拠: `src/tennis_scene/player_identity/meiji_benchmark.py:128`、`knowledge/runs/run-i2746-cross-clip-player-id-ablation/contract.py:140`、`src/tennis_scene/analytics/hitter.py`
- 修正:
  - 動画サイドカー `identity_registry.json` と `player_identity_links.json` のスキーマ契約を明示的に整合・区別すること：
    - 両ファイルに明示的なスキーマ識別子（例: `"schema": "tennis_scene.identity_registry.v1"` / `"schema": "tennis_scene.player_identity_links.v1"`）と型/検証関数（`src/tennis_scene/player_identity_schema.py` または `src/tennis_scene/player_identity/` の公開読込・検証関数）を設けること。
    - さらに `#2746` の `contract.py` との契約整合（`identity_registry.json` に `identities` マップ・`registry_version`・`identity_scope`・`history` を含め、`player_identity_links.json` に `source_manifest_hashes`・`upstream_digests`・`encoder_identity`・`preprocessing_identity`・`method`・`config`・`links` を含める等、既存の `IdentityRegistry.from_dict` / `PlayerIdentityLinksDocument` と完全に矛盾しない構造にするか、あるいは別スキーマ名＋版で明示分離し読込契約と `README.md` に仕様を明記すること。可能なら **明示 `"schema"` 名を付けつつ `#2746` 契約フィールドも満たす上位互換形式** が最も安全です）。
    - **重要（#2748 向け契約明確化）**: サイドカーおよび `metadata["player_identities"]["per_player"]` において、**`local_player_index`（`SceneResult` の `P` 軸行番号 `0..P-1`）** と **`player_track_id`（`SceneResult.player_track_ids[p]` ＝ `#2748` の `HitterScene` / `ShotHitterEstimate` が `local_player_id` として記録するトラック ID）** の対応を明確に区別・保持し、曖昧な `local_player_id` の取り違えを防ぐこと。
  - `#2748` の `HitterScene`（`src/tennis_scene/analytics/hitter.py`）と `SceneResult v5`・`player_identity_links.json`・`identity_registry.json` の対応（P 軸行番号 `local_player_index` とトラック ID `player_track_id` / `HitterScene` 側の `local_player_id`）を検証する結合テストを追加すること。
  - `src/tennis_scene/README.md` にもサイドカーのスキーマ名・フィールド契約および `local_player_index` vs `player_track_id`（#2748 の `local_player_id`）の対応を明記すること。

## 実データ `multiview-v5` の再生成と再検証（必須）
- サイドカー形式と `links_manifest_sha256`・クリップ `scene.json` が更新されるため、既存の `data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5` を新しい出力でクリーンに置き換えて再生成すること（`multiview-v4` は一切変更しないこと）。
- 再生成後に 2 回目のビルダー実行で `status="verified"`、全 `SHA256SUMS` 不一致 0、全 69 クリップ v4 NPY 配列 byte-for-byte 一致、全 69 クリップ `load_scene_result` / `MeijiBenchmark.load` / `Annotations.from_scene`、および新しいサイドカー検証を通すこと（長時間ジョブは `parent.local_jobs` を使って構いません）。

## 引き渡し条件
- 対象 pytest・新規回帰/結合テスト・`ruff`・`mypy`・`pre-commit` をすべて通して commit・push（同一ブランチ `codex/parent-2774-issue-2774-primary`）すること。
- PR #2786 本文のハッシュ・検証結果も新 HEAD・新 `multiview-v5` ハッシュへ更新し、新 HEAD SHA・更新後の `manifest.json` / `SHA256SUMS` SHA-256・テスト結果を報告して PR CI 完了前に `state: "done"` を返すこと。
