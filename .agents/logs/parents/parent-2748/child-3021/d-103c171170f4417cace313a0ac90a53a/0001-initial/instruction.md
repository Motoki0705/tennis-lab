# #3021 実装指示（C9: ボール3Dが欠ける段階の切り分けと、既存の検出器プロファイルの比較）

子 Issue #3021 の本文（`gh issue view 3021`）の目的・範囲・受入条件を満たします。

## 背景（C7 #2992 の結論）
- 検出器だけのボール3Dは、v5 の train 47本・val 11本で再現率41.0%、サーブから着地まで全フレームを観測できた区間は0/70でした。
- 事前登録した10候補（閾値、軌道ゲート、三角測量の採用条件、短い補完、Refiner の座標）は、どれも終了原因・得点チームの判定を0件から増やせませんでした。
- 閾値0.20では再現率が61.7%に上がる一方で、新たに有効になったフレームの位置誤差は p90 15.65 m でした。

## 起点
- C7 の記録 `knowledge/runs/run-i2992-auto-ball-coverage/`（ノード160、main にマージ済み）
  - `evaluation-plan.md`・`candidate-evidence.md`・`sweep-protocol.md`・`full-chunk-evidence.json`・`evaluate.py`・`replay_inputs.py`・`candidate_tracks.py`・`sweep.py`
- C7 の評価の実装 `src/tennis_scene/evaluation/ball3d/coverage.py`（main にマージ済み。PR #3023 と、時刻の対応を直した PR #3025）。
  - 参照の時刻は `float64` だけを受け付けます。donor の区間は、順序どおりで交わらない必要があります（README を参照）。
- 全長のチャンクボール（閾値前の最大8候補を含む）・固定カメラ校正・Refiner の重みの置き場所は、C7 の worktree（`.claude/worktrees/parent-2748-issue-2992-primary`）の outputs と、記録の再現の節で確かめます。ハッシュを照合してから使います。
- 既存の X3D/CSN＋DPT T32 プロファイル: knowledge `run-scene-x3d-dpt-20261116`（scene の明示設定、artifact の SHA-256 は記録のとおり）。

## やること
1. **事前登録**
   - 記録の branch `codex/parent-2748-issue-3021-record` に、測る前に次を登録して commit・push します。
     - 対象の区間（C7 の連続性の区間: サーブから着地・返球まで、終端を決める接触の前後）
     - 参照（v5 の注釈の2D。ない視点は注釈の3Dを固定校正で投影）と、近傍とみなす距離（px）
     - 段階の定義（2D 候補・2D 受理・3D 復元）と、主な原因を決める規則
     - T32 の比較に進む条件と、比較の候補・選択規則・GPU の上限
   - knowledge の番号は、記録を作る時点の `origin/main` の `knowledge/nodes/tennis_scene/.sequence` より大きくします。
2. **段階別の欠落の測定（CPU）**
   - train/val の58本で、フレームと視点ごとに数え、split 別と合算で表にします。
   - 欠落が、どの事象（サーブ・着地・返球・終端の接触）の付近に集まるかも示します。
3. **T32 との比較（登録した条件を満たす場合だけ）**
   - training queue（half）で、train/val の短い区間に T32 と i935 を同じチャンク・同じ固定校正でかけます。GPU は合計約4時間までです。
   - 段階別の欠落、2視点以上で参照の近傍の候補が揃う率、位置誤差、C7 と同じ評価での Auto の判定・正解・誤確定を比べます。
   - 投入したら、parent-session の待機の手順に従います（`PARENT_RESULT` を `waiting`、`job_ids` を付ける）。
4. **判定が回復した場合**
   - 選んだ設定で test を1回だけ報告します。
   - C6 の試験区間の既存の9窓で、ボール3Dだけを替えて Auto を再評価し、C6 段階 A・C7 の表と並べます。
   - 全長の工程別の見積もりを更新します。全長は実行しません。
5. **回復しない場合・2D 候補の不足が主な原因でない場合**
   - 結果と、必要な次の手（たとえば検出器の学習、2D の選択、三角測量。その場合に担当すべき Issue）を記録して止めます。
6. コードを変えた場合は、テストを設計してから書きます（`tests/README.md`）。commit・push までにして、PR はまだ作りません。

## 規則
- 検出器と Refiner の学習はしません。重みは固定します。イベントの規則と状態機械も変えません。
- 注釈は参照と評価にだけ使います。Auto の本番経路に入れません。
- test では調整しません。
- 静かなフォールバックは禁止です。入力のハッシュが合わない場合は止めます。
- 共有 `.venv` で `uv sync` を実行しません。PostgreSQL のテストには、repo の `.claude/worktrees/parent-2748-issue-2914-primary/outputs/analytics-test-deps` を `PYTHONPATH` で渡します。
- 互換 manifest（`pipeline/provenance/*_cache_compatibility.json`）は変えません。
- 公開する文書（knowledge・PR・コミット）に、ローカルの絶対パス・セッション ID・メールアドレスを書きません。

## 最終報告
- 受入条件ごとの状態
- 段階別の欠落の表（split 別・合算）と、主な原因の判定
- T32 と i935 の比較表（行った場合。C7 の表と並べる）
- 判定が回復した場合: 採用した設定、test の値、試験区間の再評価、全長の見積もり
- 使った GPU の時間
- 実装と記録の HEAD
