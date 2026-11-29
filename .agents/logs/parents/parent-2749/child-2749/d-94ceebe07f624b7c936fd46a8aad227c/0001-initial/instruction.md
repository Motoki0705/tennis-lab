# Issue #2749 実装・調査・アブレーション・本番統合 指示書

あなたは Issue #2749（`[調査] multiview_trackingのID分断・重複を減らす：外観Re-ID・観測再割当・選手選別のアブレーション`）の担当ワーカーです。
Issue #2749 の本文（`gh issue view 2749` で全文を必ず確認すること）と、以下の人間との要件合意（A1–A4）に従い、調査・独立GT作成・アブレーション・代表改善クリップでの現行 GVHMR 下流確認・採用決定方式の `src/tennis_scene/multiview_tracking` 本番実装および既定切替・テスト・knowledge記録・PR作成まで一貫して完了させてください。

---

## 0. 人間との確定合意（厳守事項）

- **A1（固定入力と下流 GVHMR / #2742 扱い）**:
  - 固定入力は `data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5`（`manifest.json` SHA-256: `50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7`, `SHA256SUMS` SHA-256: `d9a1d0ce37955b811ee4550d9f4839bd0007ae891faba60a6653df98a8fa6e0b`）。
  - tracking 単体アブレーションに加えて、代表改善クリップでの現行 GVHMR 下流影響確認まで完結する（`#2742` との 2×2 組合せは `#2742` 確定後に分離）。
- **A2（独立4視点候補GT作成）**:
  - 同期4視点映像・2D射影・3D骨格を目視・検証して独立候補GTを作成し、人間の途中確認を待たずにそのまま実験・評価へ進む（`#2746` と同方針）。
- **A3（本番実装・既定切替まで一括実施）**:
  - 調査・アブレーションで採用決定した方式を **`src/tennis_scene/multiview_tracking` の本番実装および既定経路へ統合・切替**するところまで #2749 内で一括完了する。
- **A4（自律完走）**:
  - GT作成〜T0–T3〜追加軸選定（最大2系統）〜test 1回評価〜leave-one-out〜代表改善クリップ GVHMR 下流確認〜本番実装・既定切替〜テスト・lint/typecheck〜knowledge記録〜PR作成（`Closes #2749`）まで自律完走する。

---

## 1. 事前確認と環境・GPU規約

1. まず `gh issue view 2749`、`src/tennis_scene/multiview_tracking/README.md`、関連コード一式（`src/tennis_scene/multiview_tracking/*.py`、`src/tennis_scene/README.md`、`knowledge/runs/run-i2445-player-slot-integration/README.md`、`knowledge/nodes/tennis_scene/000109-run-i2746-cross-clip-player-id-ablation.md`）を読むこと。
2. Python 実行は必ず `.venv/bin/python` を使う。
3. **GPU を使う処理（CLIP-ReID / KPR 抽出、代表クリップの GVHMR 再計算など）は必ず共有 `training-queue` 経由で投入すること**。
   - `TRAINING_QUEUE_DIR=[local path]` を明示して `bash .agents/skills/training-queue/scripts/training_queue.sh add ...` を使う。
   - 親が既に共有 queue worker（`serve`）を起動済みのため、ワーカー自身が `training_queue.sh start` / `serve` を起動してはならない。
   - GPU プロセスを直接実行せず、必ず queue 経由で実行し完了を待つこと（親の自動再開宣言を使う場合は `.agents/skills/parent-session/references/workers.md` の形式に従う）。
4. 既存の `multiview-v5` 実データは読み取り専用で扱い、**絶対に書き換えないこと**。作業出力はすべて worktree 配下の `outputs/i2749_multiview_tracking/` 等に書くこと。
5. **静かなフォールバック禁止**：未対応条件・欠損特徴・時間切れ・型不一致などを黙って丸め込まず、明示的な状態・診断ログ・エラー契約を保つこと。

---

## 2. 実験・検証の必須工程（Issue #2749 の全要件を漏れなく実施）

### Step 1: 欠測原因の独立4視点分類（AC-1）
- `multiview-v5` の全 69 クリップ（`meiji_4cam/video_000`）で現行ベースライン `multiview_tracking` の結果を再現し、既報の 4人未達フレーム（約 2,502 時刻、入力版 `multiview-v5` での正確な分母・件数・再現スクリプトを明記）を以下 5 原因に独立分類する（4視点映像・2D射影・`frame_pose_candidates` を照合）：
  1. `no_valid_candidate`（対象選手の有効な実測3D候補が入力にない）
  2. `duplicate_skeleton`（同一人物の重複3D骨格が2スロット以上を占める／重複観測が原因）
  3. `temporal_disconnect`（有効な3D候補は存在するが、別IDへ分断され既定選手スロットに届いていない）
  4. `intra_track_id_mix`（同一トラック内での別人物混入）
  5. `selection_excluded`（有効トラックが存在するのに選手選別条件で落ちている）
- 各分類の定義、分母、件数、クリップ別内訳、および入力版・集計再現方法を記録する。

### Step 2: 独立4視点候補GTと時間ブロック dev/test 分割（AC-1, AC-4）
- 代表クリップ約 8 件（分断・重複・交差・側面近接・欠測を含む多様ケース）＋ **`clip_014`（診断・回帰用、unseen test には絶対に入れない）** を選定。
- 動画全体の時間ブロック／ラリー区切りで **dev / test に時間分離**（元動画のソースフレーム重なり 0 を明示検証）。
- 同期4視点映像と2D射影を目視・プログラム照合し、各フレーム・各 `frame_pose_candidates` 候補について：
  - 4選手のどれか（または背景・非選手・**複数人物混入3D候補**）かを独立注釈。
  - **各カメラの `source_rows` まで検証**し、異人物が混ざった3D候補を正解として数えないこと。
  - 評価時はクリップ単位の単一ラベル置換（1対1最適対応）のみを用い、**ウィンドウ毎やフレーム毎の再対応付けを禁止**する。
- GT JSON と検証・評価スクリプト（ID指標アダプタ：TrackEval / motmetrics 相当の HOTA, AssA, DetA, IDF1, IDSW, Frag, 4-player correct coverage, wrong-player rate, abstain rate, duplicate-person-in-2-slots rate）を再現可能な形で整備する。

### Step 3: 固定ベースラインと 2×2 主アブレーション `T0–T3`（AC-2, AC-3, AC-4）
以下を全条件で厳密固定する：
- 2D検出、2D pose、校正、三角測量済み `frame_pose_candidates`、FPS/PTS、選別領域（`|x| <= 5.485, |y| <= 16.885`）、`players_per_side = 2`、25% 滞在閾値。
- **Stage-1（幾何のみ短窓追跡）および core 候補集合**を固定する。

**比較する 2 軸（2×2 = T0, T1, T2, T3）**：
- **T0 (`A=off, O=off`)**: 現行ベースライン再現（ただし slot MILP に明示的な時間上限とタイムアウト挙動を整備し、比較可能にする）。
- **軸 A（外観コスト: `A=on`）**:
  - 凍結 CLIP-ReID（`clipreid_vitb16_market1501`, 1280-d）のカメラ別・品質重み付き外観距離を **Stage-2 の断片／部分断片コストにのみ** 追加する。
  - `person_appearance_features` v4 が `multiview-v5` に無ければ、凍結 CLIP-ReID で `frame_pose_candidates` の support observations に対する特徴を `training-queue` 経由で 1 回だけ抽出し、元の **`(clip, camera, frame, source_row)` + artifact identity** で厳密結合する（振り直し後の track ID での結合は禁止）。
  - **同カメラ対と異カメラ対で外観類似度を dev 上で別々に較正**（LLR 等の確率的較正）し、異カメラ差を潰さない。
  - 外観特徴欠測時は暗黙フォールバックせず、明示的な幾何のみ挙動＋有効特徴率・欠測理由をログ[local path] に記録する。
- **軸 O（重複時間帯観測再割当: `O=on`）**:
  - ベースライン core の全実測候補は各自のスロットに固定する。
  - 非 core 断片は **重複境界で分割**し（例：`clip_014` f254 のように ID 0 と ID 30 が同時刻に出現する場合、ID 0@f254 を維持・ID 30@f254 を除外・ID 30@f255+ を slot 0 に接続できるようにする）、部分断片として割当対象にする。
  - **重複人物仮説（duplicate-person hypothesis）** を 3D位置＋共通関節＋2D再投影＋support observations＋軌跡整合から構築する（単純な近接距離のみは禁止）。
  - 制約：
    1. 同一 `(slot, frame)` に最大 1 候補
    2. 同一 `source_row` の二重使用禁止
    3. 確信ある重複人物グループに対し、**同一フレームで全スロット合計最大 1 候補**（同一人物の重複骨格を2スロットへ同時採用しない）
    4. core 矛盾は暗黙に core を解放せず **`anchor_conflict`** として明示記録する
  - 目的関数：断片利得を実測フレーム数に比例配分し、**同一観測集合に対する分割前後の目的関数値が一致する不変性診断**を検証・テストする。
  - **重要（厳密分離）**: `O` の分割境界・重複人物仮説・候補エッジ集合は **`A=off`（T2）と `A=on`（T3）で完全に同一**にすること。
- **slot MILP 時間上限**：
  - 現行 slot MILP には時間上限が無い。明示的な時間上限・ソルバ終了ステータス（`optimal` / `time_limit_feasible` / `infeasible` 等）と margin 計算コストを含めた処理時間計測を実装し、**未証明解を最適解と呼ばないこと**。

### Step 4: 条件付き追加軸（最大 2 系統）とテスト 1 回評価・Leave-One-Out（AC-5）
- `T0–T3` の **dev 失敗分析のみ** から、残存する支配的誤差に対応する条件付き追加軸を **最大 2 系統** 選定する（根拠と未実施軸の見送り理由、原論文との差を明記）：
  - **S**: 混入トラックレット分割（GTA 型の ID 非一貫性分割、core は固定維持）
  - **C**: core 拘束の緩和（`anchor_conflict` や誤 core 固定が残る場合、同一排他・滞在条件の下で core を再選定）
  - **P**: KPR 2D keypoint promptable Re-ID（同一 KPR 重み・クロップで prompt off vs on を保存済み ViTPose で比較、GT 補正なし；CLIP-1280 v4 クラスへ押し込めず別エンコーダアダプタ／スキーマ版として分離）
- すべてのハイパーパラメータ・閾値・較正値は **dev のみで凍結**し、**凍結 test を 1 回だけ評価**する（test へのチューニング厳禁）。
- 最終採用構成について **leave-one-out 統合検証**（採用要素を 1 つずつ外した差分）を実施する。
- 全条件について、4人正解充足率（correct 4-player coverage）、IDF1 / HOTA / AssA / DetA / IDSW / Frag、誤人物率、重複人物の2スロット同時採用率、保留率、precision–coverage、クリップ別差分、処理時間（特徴抽出＋追跡＋MILP）を同一表にまとめる。

### Step 5: 保存契約検証（AC-3）と代表改善クリップの現行 GVHMR 下流影響確認（AC-6, A1）
- **保存契約検証（`PoseTracks` v1 + 明示版来歴）**:
  - 入力の全候補を 1 度ずつ保持する（非採用候補や重複候補を削除しない、単純な ID 30 → ID 0 書き換えをしない）。
  - `measured_joints` と `predicted_joints` を明確に分離し、補間で `player_observed` を水増ししない。
  - 外観特徴・エンコーダ・前処理・プーリング・較正条件の digest を tracking cache identity に含める。
  - 以下の 4 境界ケースと artifact 読戻し往復検証を自動テスト＋実データ検証で確認する：
    1. 重複 1 人（duplicate-person cross-slot exclusion が効くこと）
    2. 近接する別 2 人（誤統合・誤除外しないこと）
    3. core 矛盾（`anchor_conflict` が明示記録され core を黙って解放しないこと）
    4. 特徴欠測（暗黙フォールバックせず明示診断付きで動作すること）
- **代表改善クリップの現行 GVHMR 下流影響確認（A1, AC-6）**:
  - 改善が顕著な代表クリップ（**`clip_014` の ID 0 / ID 30 を必ず含む** 2〜3 クリップ）について、**古い ID 付きの GVHMR キャッシュを絶対に無条件流用せず**、ID 割当が変わった追跡結果から body / GVHMR / body_placement / scene_assembly を `training-queue` 経由で再計算する。
  - Before（ベースライン T0）と After（採用構成）で、4人 mesh 有効率、リジェクト内訳、3D 位置連続性を比較する。
  - 4視点映像＋3D骨格／メッシュの同期比較可視化を生成し、`knowledge/runs/run-i2749-multiview-tracking-ablation/` に軽量 PNG 図（1枚 512 KiB 以下）および比較動画メタデータ／再現手順を収録する（大きな mp4 自体は git にコミットせず `outputs/` に残し、digest と生成コマンドを記録すること）。

### Step 6: 本番実装・既定切替・テスト・ドキュメント（A3）
- 採用決定した方式を `src/tennis_scene/multiview_tracking/` にクリーンに本番実装し、既定経路として有効化する。
  - モジュール責務を綺麗に保つ（重複人物仮説・部分断片分割・外観較正／距離・MILP 時間上限・来歴 digest・診断統計など）。
  - 既存 CLI / API / `PoseTracks` v1 契約との互換性を維持しつつ、新デフォルトが全パイプライン（`multiview_tracking` 単体・`scene` 再構成下流・テスト）で整合することを確認する。
  - `src/tennis_scene/multiview_tracking/README.md` を更新し、新既定の仕組み・保存契約・外観キャッシュ結合規則・下流再計算要件・`#2742`[local path]`#2746` との局所ID/global ID 受け渡し仕様（AC-6）を明記する（二重管理しない）。
- 意味のあるユニットテスト・契約テスト・回帰テストを `tests/` に設計・実装する：
  - 分割前後の目的関数値不変性テスト
  - 重複1人 / 近接別2人 / core矛盾 (`anchor_conflict`) / 外観特徴欠測 / MILP タイムアウト (`optimal` と呼ばない) の契約テスト
  - `PoseTracks` v1 読戻し・全候補保持・`measured_joints` vs `predicted_joints` 分離・cache digest 変化テスト
  - `A=off` と `A=on` で `O` の分割境界・重複仮説・候補エッジ集合が完全一致する回帰テスト
  - 全関連テスト一式（`pytest`）および `ruff` / `mypy` / `pre-commit` を通過させること。

### Step 7: Knowledge 記録・再現スクリプト・PR 作成（AC-6）
- 以下のナレッジ記録を同一 PR（本番実装と一体の採用根拠として通常 PR の正式レビュー対象）に含める：
  1. `knowledge/runs/run-i2749-multiview-tracking-ablation/`（`README.md`, `repro.sh`, 集計 CSV/JSON, 独立GTサマリ, 図 PNG 等）
     - **サイズ上限厳守**：通常ファイル ≤ 256 KiB、PNG ≤ 512 KiB、run ディレクトリ合計 ≤ 2 MiB。
     - **`repro.sh` 規約厳守**：`scripts/kg_repro_paths.py` が検査するため、git 追跡済みパスはシェル変数展開ではなくリテラルパスで記述すること。
  2. `knowledge/nodes/tennis_scene/000111-run-i2749-multiview-tracking-ablation.md`（既存の連番を確認し重複しない最新番号を使用）。
     - 欠測分類表、T0–T3 2×2 結果表、条件付き追加軸の採否・未実施理由・原論文差、test 1回評価・leave-one-out、代表クリップ GVHMR 下流比較、入出力 digest、必要な下流再計算範囲、`#2742`（GVHMR 改善）および `#2746` / `multiview-v5`（局所 player track ID と global player ID の対応仕様・再連結要件）への受け渡し仕様を明記すること。
  3. `knowledge/summary.md` を更新する。
     - **文字数上限注意**：現在 `knowledge/summary.md` は **19,979 文字 / 上限 20,000 文字** と非常に逼迫している。新規エントリ追記時に古い詳細を適切に圧縮し、必ず `.venv/bin/python scripts/kg_validate.py --check-summary` と `.venv/bin/python scripts/kg_repro_paths.py` が終了コード 0 で通ることを確認すること！
- **PR 作成**:
  - 日本語の PR 本文で作成し、`Closes #2749` を記載する。
  - PR 本文には、実装概要・既定切替内容・欠測分類と T0–T3 / 追加軸 / test 1回評価 / leave-one-out / GVHMR 下流確認の数値要約・テスト結果（pytest / ruff / mypy / kg_validate / kg_repro_paths）を明記する。
  - PR 作成後、push して **CI の完了を待たずに** 親へ引き渡して終了してよい（CI・正式レビュー・マージは親が管理する）。ただしローカルでの全検証（pytest, ruff, mypy, kg_validate, kg_repro_paths）は必ず完了してから PR を作成・push すること。

---

## 3. 最終報告に含めるべき情報（親への引き渡しチェックリスト）

完了報告には必ず以下を具体的な数値・パス・SHA 付きで記載すること：
1. 作成 PR 番号・URL・ブランチ名・PR HEAD 完全 SHA
2. 欠測分類（2,502 フレーム相当、入力版 `multiview-v5` での正確な件数・5分類内訳）
3. 独立4視点候補GT のクリップ一覧・dev/test 分割（フレーム重なり 0 検証結果）
4. T0–T3 2×2 主比較＋選定した追加軸（最大 2 系統）＋凍結 test 1回評価＋leave-one-out の主要指標表
5. 採用決定した方式と `src/tennis_scene/multiview_tracking` の変更ファイル・既定切替内容・保存契約テスト結果
6. 代表改善クリップ（`clip_014` 含む）での現行 GVHMR 再計算（キャッシュ非流用）の Before/After 比較結果
7. ローカル実行した全コマンド（`pytest`, `ruff`, `mypy`, `kg_validate.py --check-summary`, `kg_repro_paths.py`）の終了コードと件数
8. `knowledge/runs/...` と `knowledge/nodes/tennis_scene/...` のパスおよび比較動画・成果物の `outputs/` パスと SHA-256 digest
