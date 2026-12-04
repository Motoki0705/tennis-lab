# 実験 E006 の具体指示: 向きの誤差の内訳と、既存の配置設定の感度（H005）

研究issue #3277（消失と向き）の研究ループの子 #3308 の実験 E006。担当は `e006` ワーカー。

## 背景
- 向きの主指標（強い幾何参照との差、135°以上の件数と clip 平均 P95）について、改善の仮説がまだ無い。
  - v6 validation の baseline: 135°以上 22 / 28,906 frame、heading P95 17.004°（clip 平均）、中央値 4.632°。
  - E001 では、135°以上の22件の原因を判定できなかった。
- #2743（`knowledge/runs/run-meiji-player-motion-ablation/README.md`）では、向きの事後の平滑化（One Euro と頑健な時間窓平滑化）を試したが、P95 は改善しなかった。
- 一方、配置の fit で向きを決める既存の設定の感度は、まだ測られていない。設定は `src/tennis_scene/motion_alignment/temporal.py` の `TemporalPlacementConfig`。
  - `orientation_mode`（既定 `correction_yaw`。ほかに `final_rotation`・`off`）
  - `orientation_weight`
  - `temporal_weight`（0.05）
  - `yaw_acceleration_sigma`（20）
  - `root_acceleration_sigma`（10）

## 目的
1. **内訳の診断（コード変更なし）**: 強い参照で採点される frame（heading_score_mask、28,906 frame）で、向きの誤差（mesh の物理的な向き − 参照）が何から来ているかを分ける。
   - 選手の track（clip・選手・身体区間）ごとの一定の偏り（円周平均）と、そのまわりの揺らぎに分ける。偏りを除くと、clip 平均 P95 がどれだけ下がるかも出す。
   - 配置した mesh の COCO 関節から、肩と腰の左右の軸の水平法線を作り、参照の胴体の軸（符号なし）と比べる。
     - 差が小さく、向きの差が大きい場合は、前方の定義の違い（SMPL の +Z と、胴体の法線＋顔の符号）による差である。
     - 差が大きい場合は、mesh の姿勢自体が観測と合っていない。
     - どちらが P95 に効いているかを出す。
   - 誤差と、root の速さ・向きの変化の速さ・身体区間の端からの距離・胴体を支持するカメラの台数・GVHMR の区間との関係を出す。
   - P95 を超える frame がどの clip・選手に集中しているかを、一覧にする。
2. **既存の設定の感度（事前に決めた表だけ）**: 評価の入口の `replay --placement-overrides` で、次の6条件を validation で再生して採点する。表の外の値は試さない。
   | 条件 | override |
   |---|---|
   | S1 | `{"orientation_mode": "final_rotation"}` |
   | S2 | `{"temporal_weight": 0.02}` |
   | S3 | `{"temporal_weight": 0.2}` |
   | S4 | `{"yaw_acceleration_sigma": 60.0}` |
   | S5 | `{"yaw_acceleration_sigma": 7.0}` |
   | S6 | `{"orientation_mode": "off", "orientation_weight": null}` |
   - 条件ごとに、`score` の主指標・副指標と95%区間、`decision` を出す。
   - mesh可用率や消失区間も変わりうるので、それも出す。
   - 実装が条件を受け付けない場合（検証エラーなど）は、その事実を記録して次へ進む。値を変えて試さない。
   - 各条件で、mesh が新しく有効になった frame・新しく棄却された frame の数も出す。回収 frame がある条件では、親の品質確認の材料として次を出す。
     - 前後の採用 frame の向きとの差
     - 弱い参照との差
3. 内訳と感度から、向きの主指標を改善しうる変更（配置の fit の目的関数、前方の定義、区間の扱いなど）を、根拠付きで最大3件提案する。実装はしない。

## この実験の制約
- 上流のコードは変更しない（診断スクリプトは `outputs/e006/` に置く）。
- 参照と基準は、開始commitの clean な checkout で作るか、E002 の出力（`[local path]` の `reference/` と `baseline/`。同じ評価commit・同じ既定値で作られ、SHA-256 を照合済み）を再利用してよい。再利用する場合は、SHA-256 と出所を記録する。

## 固定条件（全実験で共通。正本は #3277 本文の「指標」「Baseline」「評価方法」「変更範囲」）
- データ:
  - multiview-v6（manifest SHA-256 `24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955`）。
  - D0 評価manifest（SHA-256 `6cd26882b242cdce2a3473e3261e6b52736b0e0083f530c6a9a7aa42cb4a2609`）の validation 11 clip だけを使う。
- **test split は開かない・読まない・集計しない。**
- 評価は評価commit `9bdf7f649946b5942475cb6eb52db7cb39ac7c28` の `python -m src.tennis_scene.evaluation.body_placement` で行う。手順は同じディレクトリの README「Meiji multiview-v6 evaluation」節に従う。
  1. 開始commit（この実験のworktreeの最初のHEAD）の clean な checkout で、`reference` と基準の `replay` を作る。checkout は `git worktree add --detach` などで作る。
  2. 変更を commit した clean な checkout で、候補の `replay` を作る。
  3. `score` で比較する。
  - 基準は override なしで作る。`score` が公開版との同等性を照合する。
  - 出力先は自分の worktree の `outputs/` の下にし、バンドルごとに新しいディレクトリを使う。
- 採否規則 `meiji_player_gap_heading_v1`: 主指標の片方が95%区間で改善し、もう片方の主指標と全副指標が非劣性であること。`score` の `decision` に出る。
  - 135°以上のframe数・消失区間数・mesh可用率の非劣性は「区間が悪化方向に0を超えない」なので、1 clipで1件増えただけでも不合格になりうる。
- 変更してよいのは、v6 公開物の段からCPUで再実行される処理（身体配置・SceneResult の組立）だけ。
- 次は変更禁止:
  - 評価コード `src/tennis_scene/evaluation/body_placement/`
  - 幾何参照、D0 の評価manifest、v6 の公開物と選手GT
- GPU は使わない（`CUDA_VISIBLE_DEVICES=`、`OMP_NUM_THREADS=2`・`OPENBLAS_NUM_THREADS=2`・`MKL_NUM_THREADS=2`）。
- 本番の設定の既定値は変えない。実験の挙動は明示的な設定（新しい設定キー、または `--placement-overrides`）で有効にし、既定値のままなら基準と完全に同じ出力になるようにする。

## 前提となる診断（E001、v6 validation）
- 欠落は122 frame・46区間で、内訳は次のとおり。
  - ⑤ 配置・再投影棄却: 87
    - mesh再投影 82（8 clip）、関節不足 5
  - ④ GVHMR区間外: 24
    - clip末尾 16、保存区間の継ぎ目 8
  - ② ID対応: 6
  - ③ 三角測量の支持不足: 5
- mesh再投影で棄却された82 frameは、すべて 40 px を超えたカメラが1台だけだった。
  - 超過したカメラ: cam0 13、cam1 2、cam2 12、cam3 55。
  - 各frameに、残差を測れる別の支持視点が2台以上あった。
  - その最大残差は、中央値 17.90 px、P95 27.27 px、最大 31.33 px。
- 棄却されたframeでも、root と yaw は残っている（root理由コード 0）。
- ゲートの実装は `src/tennis_scene/pipeline/components/body/reconstruction.py`。
  - 判定値は、カメラごとの胴体関節（肩・腰の inlier）の最大残差の、カメラ間の最大値。`_place_player` の `errors` で計算する。
  - mesh は `reconstruct_player_bodies` の `accepted = heading_valid & (error <= reprojection_px)` で有効になる。
- E001 の診断スクリプトと clip別の詳細は `[local path]` にある（読むだけ）。
- 過去に採用されなかった試み（#2743）: 向きの平滑化と、観測の無い短い欠落の補完。補完では53 frame中1 frameしかゲートを通らなかった。

## 報告（全実験で共通）
- 実装:
  - 変更は自分の worktree で commit する（PRは作らない）。
  - 報告に、開始commit・実行commit、`git diff --stat`、要点の差分、設定値を書く。
- 評価:
  - `score` の主指標・副指標の値と95%区間、`decision` の全項目、clip別の値を書く。
  - 次の診断値も書く。いずれも report.json の clip別の値から計算できる。
    - 主指標が改善した clip の数
    - 採点できた frame あたりの 135°以上の率
    - 回収された frame の内訳
- 回収された frame の品質（この実験の主張の根拠）。固定点の副指標は共通の観測だけで計算されるため、回収された frame の品質を測らないので、別に測る。
  - 回収された各 frame について、カメラ別の胴体残差、heading と幾何参照の差（参照がある frame）、前後の frame との root の跳びを出す。
  - 悪い例を目視で確認できるよう、clip・選手・frame の一覧を付ける。
- 実行記録: 実行コマンド、job ID、実行時間、入力と出力の SHA-256。
- 「観測」（実測の事実）と、原因や効果についての推定を分けて書く。
- 長いCPU実行は、[CI・ローカルqueueの待機](.agents/skills/parent-session/references/workers.md#ciローカルqueueの待機) のローカルjobとして起動する。job ID を `kind: "local"` で宣言して終了し、結果を受け取ったターンで集計する。
- 完了したら `state: "done"` で返す。固定条件に触れないと進められない場合は、`state: "needs_parent"` で理由を返す。
