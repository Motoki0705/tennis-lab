# 実験 E003 の具体指示: 外れた1台を除いて配置をやり直す（H002、再配置）

研究issue #3277（消失と向き）の研究ループの子 #3308 の実験 E003。担当は `e003` ワーカー。

## 仮説と変更
- 仮説 H002: 再投影で棄却された82 frameは、1台のカメラの2Dの外れで生じている。その1台を除いて配置を推定し直せば、残りの視点に合う mesh が得られ、mesh可用率が上がり消失区間数が減る。向きの主指標と副指標は非劣性に保たれる。
- 変更:
  - ゲートで 40 px を超えたカメラがちょうど1台で、残りの支持カメラが2台以上ある frame を対象にする。
  - その1台の観測を除いて、その frame の配置（その frame に使う3D関節の三角測量や、yaw と平行移動の fit）を推定し直す。
  - 残りのカメラ（2台以上）で、同じ 40 px のゲートを判定する。
  - 再配置した frame と除外したカメラを診断に記録する。
  - 再配置が元の配置より悪くなる場合や、収束しない場合は、元の結果（棄却）のままにする。
- 明示的な設定で有効にし、既定は無効にする。
- 実装の前に、配置の fit がどの入力（三角測量した3D関節か、2D観測か）から yaw と平行移動を求めているかを読み、除外がどこに効くかを報告に書く。
- 期待: E002（同時に実行中。ゲートだけの変更）より少ない回収数で、回収した frame の残差が小さくなる。
- リスク:
  - 再配置で root や yaw が前後の frame から跳ぶ。
  - heading の変化で 135°の件数や P95 が変わる。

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
