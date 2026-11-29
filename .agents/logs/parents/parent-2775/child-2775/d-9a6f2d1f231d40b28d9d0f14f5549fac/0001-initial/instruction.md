# Issue #2775 実装指示（親: #2775 自身、統合担当 primary）

Issue #2775 本文・#2746 の知見（`knowledge/nodes/tennis_scene/000109-run-i2746-cross-clip-player-id-ablation.md` と `knowledge/runs/run-i2746-cross-clip-player-id-ablation/`）・#2774 で入った SceneResult v5（`src/tennis_scene/README.md` の「SceneResult v5」節、`src/tennis_scene/player_identity/`、`player_identity_schema.py`）を読んでから着手する。成果は `Closes #2775` の1つの実装PR（日本語本文）にまとめる。

## 人間と合意した決定（変更しない）

1. **既定エンコーダ `clip_reid_cached` の特徴の出所**: clip store に保存済みの `person_appearance_features`（検出行ごとの CLIP-ReID 1280次元、`src/tennis_scene/pipeline/components/person_features.py`）を再利用する。追加GPU推論はしない。各 P 行×カメラについて、`multiview_scene_inputs` の行対応（`source_rows` 等）で実観測フレームの検出行を引き、等間隔に4フレームを選んで集約する。品質重みは box 高さ・画面端（truncation）・同フレーム他検出との重なり IoU・キーポイント可視率/信頼度から作る。デコードが要るぼけ量（#2746 の blur_var）は使わない。#2746 のキーポイント由来 crop とは特徴が異なることを README に明記する。行対応（検出行・box・特徴の identity）が取れない場合は理由付きで拒否し、別の特徴へ黙って切り替えない。
2. **`kpr_2d_prompted` は GPU 段として本実装する**: KPR を選んだときだけ計画に入る新しいパイプライン component を作り、デコードした実フレームから #2746 と同じ手順の crop（キーポイント由来の枠）と COCO17 正プロンプト＋同フレーム他者の負プロンプトを作って、ノード単位の KPR 特徴を clip store へ保存する。既存の `src/tasks/player_association/appearance/kpr.py`（`KprEncoder`）と `ckpt/player_association/kpr/` を使い、checkpoint 欠落は definition 構築時に停止する。#2746 の `extract_kpr_cache.py` の crop・prompt 生成を本番コードへ移植する（一度限りの実験コードを src から import しない）。
3. **GPU は一切使わない**: 実動画の GPU 再構成・training queue への GPU job 投入はしない。meiji_4cam/video_000 の検証は次の2つで行う。
   - **固定キャッシュでの CPU 回帰（全69クリップ）**: `outputs/i2746_cross_clip_player_id/cache/clip_reid_cache.npz`・`kpr_cache.npz`（メインcheckoutの絶対パス `[local path]`。worktreeへコピーせず参照する）を入力アダプタ経由で本番の連結コアに通し、3プリセットで #2746 の指標と整合することを示す: `match_default`（= E7_swap_margin）test Pair F1 1.000・FMR 0・ギャラリー更新の誤更新0、`open_set_safe`（厳格ゲート `min_score=0.84, min_margin=0.02` + fixed_anchor）の leave-one-out 未登録誤受入 dev 0/136・test 0/135、`match_high_occlusion`（= P_prompted_swap）test Pair F1 0.9697・FMR 0。dev/test 分割・warmup `clip_002`・GT（`gt_cross_clip.json`、または multiview-v5 の注釈）は #2746 と同じにする。GPU 再推論なしの実行時間（CPU ms）と出力検証ログも残す。一致しない場合は、原因（移植差・閾値差など）を特定して親へ返す。
   - **合成 store での E2E**: 小さな合成 clip store（複数クリップ・エンド交代相当の local ID 入れ替わりを含む）を作り、`run_video_batch` の後段として連結を実行し、各クリップの SceneResult v5（`metadata.player_identities.source="auto_link"`）と動画スコープの `player_identity_links.json` / `identity_registry.json` が出力され、`validate_scene_result_arrays`・v5 厳格バリデータ・`load_player_identity_sidecars` を通ることを pytest で示す。

## 期待する設計（親の方針。より良い案があれば理由を PR に書く）

- **層を分ける**: (a) 特徴の出所に依存しない連結コア（ノード記述子 → カメラ別プロトタイプ・品質重み付き集約 → Hungarian 1対1（dummy 付き）→ swap/row margin → 因果的高確信ギャラリー更新・open-set ゲート・window clustering → links/registry）、(b) 特徴アダプタ（store の `person_appearance_features`、KPR component の出力、回帰用の #2746 キャッシュ）、(c) `run_video_batch` 接続と v5 export・サイドカー出力。コアは CPU のみで決定的に動く。
- **置き場所**: 既存の `src/tennis_scene/player_identity/`（`sidecars.py` が `tennis_scene.player_identity_links.v1` / `identity_registry.v1` を所有）を拡張する形を基本にし、サイドカーの書式・検証は既存 API を再利用して二重管理しない。汎用部品（Hungarian + swap margin など）で `src/utils` に既存の実装があれば使う。
- **設定**: Hydra 設定に Issue 本文の全軸（`appearance.encoder`, `matching.regime`, `matching.margin_mode`, `gallery.update_mode`, `gallery.init_mode`, `solver.scope_mode`。本文は「5軸」と書くが列挙は6つなので全部実装する）と3プリセットを置く。未設定・未知の値・非対応の組合せ（例: KPR 特徴が計画にないのに `kpr_2d_prompted`、`window_clustering_greedy` のノード上限 32 超過、`external_registry` の入力欠落）は開始前または理由付きで拒否する。閾値は #2746 のコードで実際に使った値に合わせ、Issue 本文の数値と食い違う場合は PR に明記する。
- **`run_video_batch` での有効化**: 連結は明示設定で有効にする（既定は無効）。有効にした場合に必要な上流（`person_appearance_features` など）が無ければ開始前に拒否する。全クリップの必要 node が完成してから動画スコープで1回実行し、結果と各クリップの状態を `progress.json` に記録する。失敗クリップがある場合の扱い（連結対象から外すか全体を止めるか）は明示的に決め、黙って部分結果を正規出力にしない。
- **`gallery.init_mode=external_registry`**: レジストリ ID だけでは照合できないため、カメラ別プロトタイプを保持するギャラリー成果物の書式を定め、保存・読込・検証を実装する。書式は README に書く。
- **混合トラック**: 上流トラック内の ID 混入の自動分割は対象外。auto_link の status は `accepted` / `unresolved` / `new_identity` に限り、`mixed_track` を出さない。
- **SceneResult**: P 軸・`player_track_ids`・幾何・mask・イベント配列は byte 単位で変えず、v5 の identity 配列と `metadata.player_identities` を加えた新しい scene export を各クリップへ採用する。

## テスト（tests/README.md のテスト作成方針に従って設計する）

- 3プリセットと各軸の組合せの設定検証、異常入力の拒否。
- コアの契約: 同一クリップ内の同時出現に同じ ID を `accepted` で付けない、swap margin と row margin の違いが出る入力、因果更新の上限（カメラ当たり最大8）と時系列順、open-set ゲートで `unresolved` になる、window clustering のノード上限ガード、local ID 入れ替わり・エンド交代への独立性。
- アダプタ: store の検出行・box・特徴 identity の照合と不一致の拒否、品質重みの計算。KPR component は小さな偽エンコーダで CPU 上の crop/prompt 生成と保存・読込を検証する。
- 合成 store E2E（上記）。
- #2746 キャッシュによる全69クリップ回帰は、キャッシュが無い環境で黙って skip させない。CI では動かない明示的な実行入口（script または明示指定が必要な pytest）にし、実行コマンド・結果・CPU 時間を記録する。小さく決定的な回帰 fixture を同梱できるなら CI 回帰も加える。

## 記録

- 固定キャッシュでの CPU 回帰の結果は knowledge-control skill に従って knowledge の run ノードへ記録し、実装PRを参照する記録専用PR（`Refs #2775, #<実装PR>`）にする。再現 script はその run に置く。
- `src/tennis_scene/README.md` に本番連結の使い方（meiji の例は `player_association.players_per_side=2` と同じ overrides に連結設定を足す形）、各軸・プリセット・出力を書き、モジュール側 README と重複させない。

## 進め方・引き渡し

- 長い pytest・mypy・CPU 回帰は `parent.local_jobs start` で起動し `waiting: local` で宣言する。
- ruff・mypy・pre-commit・関連 pytest を通して commit・push し、ready PR を作る。PR 番号・完全な HEAD・受入条件ごとの証拠（回帰指標・CPU 時間・E2E テスト結果）を報告して、PR CI 完了前に `state: "done"` を返す。
- 合意の決定と実データ・既存コードが矛盾する場合（例: 保存済み特徴と scene の行対応が取れない、#2746 の数値が再現しない）は、影響と選択肢を書いて `needs_parent` で返す。
