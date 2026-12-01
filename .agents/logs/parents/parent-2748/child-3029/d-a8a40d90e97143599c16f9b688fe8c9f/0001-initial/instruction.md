# #3029 実装指示（C10: 2D受理の切り分けと、視点間の整合による候補の選択）

子 Issue #3029 の本文（`gh issue view 3029`）の目的・範囲・受入条件を満たします。

## 背景
- **C7 #2992**: 検出器だけのボール3Dは、v5 の train 47本・val 11本で再現率41.0%でした。事前登録の10候補（閾値、軌道ゲート、三角測量の条件、補完、Refiner）は、どれも Auto の終了原因・得点チームの判定を0件から増やせませんでした。閾値を0.20に下げると再現率は61.7%に上がりましたが、新たに有効になったフレームの位置誤差は p90 15.65 m でした。
- **C9 #3021**: 判定に効く区間の比較6,361フレームで、欠落を段階に分けました。
  - 参照から FHD 相当20 px未満の候補が2視点以上にあったのは92.5%です。現行の受理を通って近傍に残ったのが2視点以上なのは57.5%でした。
  - 実観測3Dの欠落2,815フレームの内訳は、2D受理1,992（70.8%）・2D候補429・3D復元394です。
- **#2741**: 単一視点での候補の再選択（`wasb`・`tracklet_dp`）は比較済みで、現行を支持しました。この Issue では再比較しません。

## 起点
- C9 の記録 `knowledge/runs/run-i3021-ball3d-stage-diagnosis/`（ノード161）: 事前登録、`diagnose.py`、集計 JSON、再現手順。
- C9 の評価の部品 `src/tennis_scene/evaluation/ball3d/stages.py` と `coverage.py` の `match_donor_frames`（PR #3030）。
- C7 の記録 `knowledge/runs/run-i2992-auto-ball-coverage/`（ノード160）: `evaluate.py`・`replay_inputs.py`・`candidate_tracks.py`・`sweep.py`、`analytics.point_rule.v3` での採点、採用の規則。
- 全長のチャンクボール（閾値前の最大8候補とヒートマップ）、固定カメラ校正、C7 の現行軌道の置き場所は、C7・C9 の記録の再現の節で確かめます。ハッシュを照合してから使います。
- C9 のフレーム別の証拠は、C9 の再現手順で再生成できます。
- 2D の点の選択: `src/tennis_scene/pipeline/components/ball/ball_points.py` と `selection/`。consensus と LOESS: `src/utils/geometry/temporal_smoothing.py`。三角測量: `ball/triangulation.py`・`ball_reconstruction.py`。

## やること
1. **事前登録**
   - 記録の branch `codex/parent-2748-issue-3029-record` に、測る前に次を登録して commit・push します。
     - 2D受理の欠落を処理（最高スコアの点の選択・score の閾値・線形ゲート・consensus・LOESS）に割り当てる規則。実装の順に、最初に落ちた処理へ1回だけ割り当てます。
     - 視点間の整合で候補を選ぶ規則の候補。少数（目安は6以下）にし、パラメータの範囲を固定します。
     - 比べる指標、採用の規則（C7 と同じ）、test・C6 の再評価に進む条件。
   - knowledge の番号は、記録を作る時点の `origin/main` の `knowledge/nodes/tennis_scene/.sequence` より大きくします。
2. **2D受理の切り分け（CPU）**: C9 で2D受理に帰属したフレームと視点で、処理別の欠落を split 別と合算で表にします。
3. **候補の選択の規則の比較（CPU）**
   - 推論時に使う入力は、閾値前の候補・スコア・固定校正・時刻だけにします。注釈は採点にだけ使います。
   - C7 の評価で比べます: 3Dの被覆、位置誤差（新たに有効になったフレームの中央値・p90 を含む）、C9 の段階別の欠落、Auto の終了原因・得点チームの判定・正解・誤確定。
   - C7 の現行・C7 の score-020・注釈ボールの行と並べます。
4. **判定が回復した場合**
   - 選んだ規則で test を1回だけ報告します。
   - C6 の試験区間の既存の9窓で、ボール3Dだけを替えて Auto を再評価し、C6 段階 A・C7 の表と並べます。
   - 全長の工程別の見積もりを更新します。全長は実行しません。
   - 規則を本番の経路に入れる場合は、設定として明示し、既定値は変えません。
5. **回復しない場合**: 結果と、必要な次の手（たとえば検出器の学習。その場合に担当すべき Issue）を記録して止めます。
6. コードを変える場合は、テストを設計してから書きます（`tests/README.md`）。
   - 再利用できる幾何は `src/utils` に、ボールに閉じた選択は `src/tennis_scene/pipeline/components/ball/selection/` に置きます。
   - commit・push までにして、PR はまだ作りません。

## 規則
- 検出器と Refiner の学習はしません。重みは固定します。イベントの規則と状態機械も変えません。
- 注釈は参照と評価にだけ使います。Auto の本番経路に入れません。
- test では調整しません。
- GPU は使わない見込みです。C6 の再評価などで GPU が必要になった場合は、training queue の half で、合計4時間までにします。投入したら、parent-session の待機の手順に従います（`PARENT_RESULT` を `waiting`、`job_ids` を付ける）。
- 静かなフォールバックは禁止です。入力のハッシュが合わない場合は止めます。
- 共有 `.venv` で `uv sync` を実行しません。PostgreSQL のテストには、repo の `.claude/worktrees/parent-2748-issue-2914-primary/outputs/analytics-test-deps` を `PYTHONPATH` で渡します。
- 互換 manifest（`pipeline/provenance/*_cache_compatibility.json`）は変えません。
- 公開する文書（knowledge・PR・コミット）に、ローカルの絶対パス・セッション ID・メールアドレスを書きません。

## 最終報告
- 受入条件ごとの状態
- 2D受理の処理別の欠落の表（split 別・合算）
- 候補の規則の比較表（C7 の現行・score-020・注釈ボールと並べる）と、採否
- 判定が回復した場合: 採用した規則、test の値、試験区間の再評価、全長の見積もり
- 使った GPU の時間
- 実装と記録の HEAD
