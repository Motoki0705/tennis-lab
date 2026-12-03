# 実験 E007 の具体指示: GVHMR 区間端の1 frame保持を、既存の配置を動かさずに行う（H003）

研究issue #3277（消失と向き）の研究ループの子 #3308 の実験 E007。担当は `e007` ワーカー。

## 前の実験 E004 の結果（開始commit `fc8411715f2ed1eedbbe41b8f1ee80c234811732` がその実行commit）
- 変更:
  - 設定 `placement.gvhmr_boundary_hold=true` で、GVHMR 保存区間の1 frame外にある採用済みの観測行を、最寄りの保存端点の pose・β で復元する。
  - その行を、元の区間の時系列 fit と、選手単位の scale の推定に入れた。
- 結果:
  - 採否規則は `eligible=false` だった。
  - 対象の22件は全件が通常のゲートを通った。
    - 強い参照がある12件では、向きの差は中央値 4.8°、最大 16.0°だった。
    - 回収した frame の視点間の胴体最大残差は、中央値 10.3 px だった。
  - しかし、保持した行が既存の区間の fit を動かし、対象外の frame に変化が出た。
    - clip_012 P3: 既存の mesh が6件欠落し（f779・785〜789）、固定点の欠測が276点出た。f780 の向きの差は 128°→151°になり、135°以上が1件増えた。f784 の物理的な向きは168°変わった。
    - clip_012 P1 f338: 区間内の棄却 frame が残差 39.98 px で有効になった（弱い参照との差は101°）。
  - 記録: `[local path]`。出力は同じ worktree の `outputs/e004/validation-fc8411715/`（読むだけ）。
- 保存区間の照合の結果:
  - 末尾の16件は、約30 fps のサンプル格子に最終 native frame が入らないことで生じている。
  - 継ぎ目の8件のうち6件は端点から1 frame、2件は3 frame離れている。

## 仮説と変更
- 仮説 H003（改良）: 保持した行が既存の fit に影響しなければ、対象の22件だけを回収できる。対象外の frame の出力は基準と完全に同じになり、採否規則の向き側と副指標が差0で非劣性になる。
- 変更（E004 の実装の上に）:
  1. 既存の区間の時系列 fit と、選手単位の scale の推定は、保持行を入れずに基準と同じに行う。
  2. その後、保持行ごとに、次の条件で root と yaw を推定する。
     - pose・β: 最寄りの保存端点の値
     - scale: 既存の fit で求めた選手の scale
     - データ項: その frame の観測（既存の fit と同じ3D関節と重み）
     - 時間の項: 隣の fit 済みの frame（保持元の端点 frame）の root と yaw を固定し、既存の加速度の正則化と同じ考え方で、そこからの変化に重みを付ける
  3. 通常のゲート（胴体の再投影 40 px、root 速度 12 m/s）で判定する。
  4. 保持行の推定は、既存の fit の結果を書き換えない。
- 明示的な設定で有効にし、既定は無効にする（例: `gvhmr_boundary_hold` を、新しい方式を表す値をとる設定に変えるか、別のキーを足す）。無効のときは、基準とバイト一致させる。
- **確認すること**: 対象外の全 player-frame で、root・yaw・物理的な向き・mask・理由コード・固定点の残差が、基準と完全に一致すること。1件でも違えば、原因を調べて報告する。
- 期待:
  - 回収は最大22件（+0.060 pp）、消失区間は約−15。
  - 135°以上の件数・向き・副指標は差0。
- 対象にしないもの: 端点から2 frame以上離れた継ぎ目（clip_023 P4 f77・79）、区間内の棄却行。

## E007 の追加の報告（親の品質確認に使う）
- 回収した各 frame について、次を出す。
  - カメラ別の胴体残差
  - 強い参照・弱い参照との向きの差
  - 隣の採用 frame との root の距離と、向きの差
- 前後±15 frame以内で、基準でも mesh が有効な最寄りの frame の向き（片側だけならその値）との差を出す。90°以上の件数も出す。
- 弱い参照での誤差の率を、回収 frame と、その前後の採用 frame とで比べる。
- E004 で弱い参照と125.6°ずれた clip_045 P3 f311 が、E007 でどうなるかを書く。
- 基準の reference と基準の replay は、E004 の出力（同じ評価commit・同じ既定値で作られ、SHA-256 を照合済み）を再利用してよい。再利用する場合は、SHA-256 と出所を記録する。
- 研究記録（`knowledge/research/`）には書かない。実験記録は `outputs/e007/` に置く。研究記録は親が書く。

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
