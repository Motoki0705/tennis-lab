あなたは Issue #2774（`[機能] SceneResult v5（クリップ間プレイヤーIDスキーマ）拡張と multiview-v5 ベンチマーク構築`）の実装・テスト・実データ生成・ready PR 作成を担当する primary ワーカーです。
本 Issue の成果物（`SceneResult v5` および `data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5`）は、Issue #2748（基本スタッツ・個人/ダブルスペア集計 S3）の直接前提となります。

## 厳守事項
- 作業は必ずこの割り当てられた専用 worktree 内で行い、メイン checkout のファイルは変更しないこと。
- Python / pytest / ruff / mypy は `.venv/bin/python` を使うこと。
- 静かなフォールバック禁止（入力ハッシュ不一致・非有限値・status/index 矛盾・重複 accepted ID・欠損フィールドはすべて明示例外で拒否すること）。
- `#2748` の DB/集計コード（`src/tennis_scene/analytics/`）は本 Issue のスコープ外のため変更しないこと（既存テストとの互換だけ維持すること）。

## 実装要件（Issue #2774 Acceptance Checklist 全 4 項目）

### 1. `SceneResult v5` スキーマ・I/O・厳格バリデータ（v1〜v5 全版互換）
まず現行実装（`src/tennis_scene/schema.py`, `archive.py`, `ball_event_schema.py`, `pipeline/storage/scene_export.py`, `ball_events/meiji_benchmark.py`, `scripts/build_meiji_event_benchmark.py`, `src/tasks/ball_refiner_3d/post_training/`）と #2746 成果物（`knowledge/runs/run-i2746-cross-clip-player-id-ablation/gt_cross_clip.json`, `contract.py`）を確認すること。

1. `src/tennis_scene/player_identity_schema.py` を新設（`ball_event_schema.py` と対称な構造）:
   - `PLAYER_IDENTITY_SOURCES = ("annotation", "auto_link")`
   - `PLAYER_IDENTITY_STATUSES = ("accepted", "unresolved", "new_identity", "mixed_track")`
   - `PLAYER_IDENTITY_MARGIN_KINDS = ("none", "swap_margin", "row_margin")`
   - `PLAYER_IDENTITY_FIELDS = ("player_global_id_index", "player_identity_status", "player_identity_score", "player_identity_margin", "player_frame_global_id_index")`
   - `validate_scene_player_identities(result: SceneResult, *, version: int) -> None`:
     - `version < 5`: 5 配列がいずれも `None` であることを強制（v1〜v4 の契約を完全に維持）。
     - `version == 5`:
       - 既存 `P` 軸順序・`player_track_ids`・全 v4 非 identity 配列の契約をそのまま継承。
       - 5 配列すべて必須・型/形状/有限性を厳格検証（`P = player_position.shape[0]`, `T = num_frames`）:
         - `player_global_id_index`: `(P,)` `int32`
         - `player_identity_status`: `(P,)` `uint8`（`0..3`）
         - `player_identity_score`: `(P,)` `float32`（全要素有限）
         - `player_identity_margin`: `(P,)` `float32`（全要素有限）
         - `player_frame_global_id_index`: `(P, T)` `int32`（値は `[-1, len(registry_ids)-1]`）
       - `metadata["player_identities"]` を必須検証:
         - `version == 1`, `identity_scope`（非空 str）, `source ∈ PLAYER_IDENTITY_SOURCES`, `registry_version`（正の int）, `registry_ids`（非空・重複なしの非空 str 列）, `statuses == list(PLAYER_IDENTITY_STATUSES)`, `method`（非空 str）, `margin_kind ∈ PLAYER_IDENTITY_MARGIN_KINDS`, `per_player`（長さ `P` で各要素 `local_player_index == p`, `player_track_id` が `player_track_ids[p]` と一致, `status`・`global_player_id`・`purity` (`"pure"|"mixed"|"unknown"`)・`frame_intervals`・`reason` を整合検証）。
       - status ごとの不変条件:
         - `accepted (0)`: `player_global_id_index[p] >= 0`、`player_frame_global_id_index[p, :]` 全要素が `player_global_id_index[p]` と一致。同一クリップ内の `accepted` トラック同士で `player_global_id_index` が重複しないこと（同時出現重複禁止）。
         - `unresolved (1)` / `new_identity (2)`: `player_global_id_index[p] == -1`、`player_frame_global_id_index[p, :]` 全要素が `-1`、`margin == 0.0`（`unresolved` かつ `source == "annotation"` は `score == 0.0`）。
         - `mixed_track (3)`: `player_global_id_index[p] == -1`、`margin == 0.0`、`per_player[p]["frame_intervals"]` は `[0, T]` 内の互いに非重複な半開区間 `[start_frame, end_frame)` で 2 つ以上の異なる有効 `registry_ids` を含み、`player_frame_global_id_index[p]` がその区間と完全一致（区間外は `-1`）すること。なお `clip_062 / p0`（`player_04 [0,271) -> player_02 [271,430)`）のように `mixed_track` の混入区間が同クリップ内の他プレイヤー（`p1=player_02`）と重なるケースは真の上流混入の表現そのものなので、`mixed_track` のフレーム配列と他トラックの重複は禁止しないこと。
         - `margin_kind == "none"` のとき `player_identity_margin` 全要素が `0.0`。
2. `src/tennis_scene/schema.py`, `archive.py`, `ball_event_schema.py`, `pipeline/storage/scene_export.py` 等を更新し、`scene_schema_version = 5` の保存・読込・検証（v4 ボールイベント配列規則を v5 でも維持、かつ将来の v3 互換も整理）と v1〜v5 全版後方互換を実装すること。
3. `src/tasks/ball_refiner_3d/post_training/` 等の既存ローダ（`MeijiBenchmark.load`, `Annotations.from_scene` 等）が `SceneResult v5`（`multiview-v5`）を支障なく読み込めることも確認・必要最小限で対応すること。

### 2. `multiview-v5` CPU ビルダー・検証器と実データ生成
1. `build_meiji_v5_benchmark`（例: `src/tennis_scene/player_identity/meiji_v5_benchmark.py` または `meiji_benchmark.py` のモジュラー拡張）と CLI（`src/tennis_scene/scripts/build_meiji_event_benchmark.py --version v5`）を実装すること。
2. 入力を厳格ピン留めすること:
   - `multiview-v4`: `manifest.json` SHA-256 `8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c`、`SHA256SUMS` SHA-256 `06a1ba201881cfe8cf873e721adc07d5367c0ae9e3893aaaf0570d098648eaae`
   - 独立 4 視点 GT: `knowledge/runs/run-i2746-cross-clip-player-id-ablation/gt_cross_clip.json`（正確な SHA-256 をピン留めし、全 69 クリップ × 4 選手 = 276 ノードを検証）
3. 既存の `build_meiji_v4_benchmark` と同じく一時ディレクトリへ `multiview-v4` の不変ファイルをハードリンク共有し（`multiview-v4` は一切変更しない）、可変の `scene/scene.json` のみコピーして各クリップへ新規リビジョンとして `SceneResult v5`（`source="annotation"`, `method="independent_4view_visual_gt"`, `margin_kind="none"`）を保存すること。
4. 動画スコープのサイドカー `videos/video_000/identity_registry.json` と `videos/video_000/player_identity_links.json` を出力し、各クリップの `metadata["player_identities"]["links_manifest_sha256"]` に `player_identity_links.json` の SHA-256 を紐づけること。
5. `README.md`, `manifest.json`（既存 47/11/11 train/val/test split を完全維持＋`scene_schema_version: 5`＋`player_identities` サマリ・サイドカーパス/ハッシュ・`provenance`・`verification`）, `SHA256SUMS` を生成し、既存出力に対する再実行で `status="verified"` となる冪等検証にも対応すること。
6. 実際に CPU でビルダーを実行し **`data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5`** を生成すること。さらに全 69 クリップについて以下をすべて実データ確認すること:
   - `SHA256SUMS` 全エントリで重複 0・欠損 0・不一致 0
   - 全 69 クリップの非 identity 配列（3D 幾何・SMPL・mask・`player_track_ids`・13 クラスイベント全配列）が `multiview-v4` と byte-for-byte 完全一致
   - 全 69 クリップの `load_scene_result` 読戻し（275 `accepted` + 1 `mixed_track` `clip_062/p0` の `[0,271) -> player_04`, `[271,430) -> player_02` 一致）
   - `MeijiBenchmark.load` による全 69 クリップ読戻し通過
   - ビルダー 2 回目実行で `status == "verified"`

### 3. テスト・ドキュメント・PR 引き渡し
1. 単体・契約テスト（`tests/unit/tennis_scene/test_scene_result_v5.py`, `tests/unit/tennis_scene/test_meiji_v5_benchmark.py` 等）を設計・実装すること。
2. `src/tennis_scene/README.md` に `## SceneResult v5` 節と `multiview-v5` 生成手順を追記すること。
3. 必要なローカル検証（対象 pytest・既存回帰 pytest・`ruff`・`mypy`・pre-commit）をすべて通して commit・push し、`Closes #2774` を含む日本語本文の ready PR を作成すること。
4. PR CI 完了前に `state: "done"` で終了し、最終報告に以下を明記すること:
   - PR 番号・URL・完全な HEAD SHA
   - `multiview-v5` の `manifest.json` SHA-256、`SHA256SUMS` SHA-256、ファイル総数（ハードリンク共有数 / 新規生成数）、byte-for-byte 一致確認数（69/69）、同一性件数（275 accepted + 1 mixed_track）、`MeijiBenchmark.load` 結果
   - 実行した `pytest` / `ruff` / `mypy` のコマンドと結果。
