# 実験 E008 の具体指示: E005 と E007 を組み合わせた最終候補を作る

研究issue #3277（消失と向き）の研究ループの子 #3308 の実験 E008。担当は `e008` ワーカー。

## 背景（どちらも validation で採否規則に適格で、親の品質確認も通った）
- **E005**（H002）: 外れた1台の除外に、前後の採用 frame の向きとの一貫性の条件を加えた。
  - 実行commit `8e5502a7cadd98df03fb7274292b8ce099f4d858`（branch `codex/parent-3277-issue-3308-e005`。E002 `9d5ac398` の上）。
  - 設定: `{"exclude_single_outlier_view": true, "outlier_view_heading_window_frames": 8, "outlier_view_heading_max_deg": 45}`
  - 結果: mesh可用率 +0.187 pp、消失区間 46→29。回収68 frame（7 clip）。
  - 出力は `[local path]`。
- **E007**（H003）: GVHMR 保存区間の1 frame外にある採用済みの観測行を、既存の区間の fit と scale を固定したまま、隣の fit 済み端点に結び付けて配置した。
  - 実行commit `b135af55ba987700f4a0c2122f86a2aee1fa0134`（branch `codex/parent-3277-issue-3308-e007`。E004 `fc841171` の上）。
  - 設定: `{"gvhmr_boundary_hold": "fixed_endpoint"}`
  - 結果: mesh可用率 +0.060 pp、消失区間 46→30。回収22 frame（5 clip）。対象外の frame は基準とバイト一致した。
  - 出力は `[local path]`。
- 2つの共通の祖先は `0bc1cec7d843ad0b8a50dd12adebf127dd4b0989`。対象の frame は重ならない。

## やること
1. **実装の統合**: 開始commit（E005 の実行commit）に、E007 の実行commit `b135af55` を merge する。
   - 衝突は `reconstruction.py`・`temporal.py`・`configuration.py` とテストに出る見込み。両方の意図を保って解消する。
   - 仕様:
     - 2つの機能は独立に有効・無効にできる。両方無効なら、基準とバイト一致する。
     - 処理の順序: E007 の保持行の配置は既存の fit の後に行う。E005 のゲートの判定は、全 frame の配置が決まった後に行う。
     - E005 の一貫性の条件の「前後の採用 frame」には、元のゲートで有効な frame を使う。E007 の保持行は、元の通常ゲートを通っていれば含めてよい。どちらにしたかを報告に書く。
   - 統合で冗長になった部分は整理してよいが、挙動は変えない。
2. **加法性の確認（必須）**: 両方を有効にした候補（`{"exclude_single_outlier_view": true, "outlier_view_heading_window_frames": 8, "outlier_view_heading_max_deg": 45, "gvhmr_boundary_hold": "fixed_endpoint"}`）を validation で再生する。次の3つを全 player-frame で照合する（root・yaw・物理的な向き・mask・理由コード・固定点の残差）。
   - E005 で回収された68 frame: E005 の候補の出力と一致する。
   - E007 で回収された22 frame: E007 の候補の出力と一致する。
   - それ以外の全 frame: 基準と一致する。
   - 1件でも違えば、原因を調べて報告する。相互作用が意図どおりなら、その理由を書く。
3. **評価**: `score` で採点し、採否規則の判定と全指標を出す。
   - 親の品質確認の材料（回収 frame の、前後の採用 frame の向きとの差と、弱い参照での誤差の率。前後の採用 frame との比較を含む）も、合わせた回収 frame について出す。
   - 単独の値との比較（E005 単独、E007 単独、組み合わせ）を表にする。
4. **テスト**: 組み合わせの単体テスト（両方有効、片方だけ、両方無効）を追加する。関連 pytest と pre-commit を通す。
5. **最終候補として固定**: 実行commit・完全な設定（JSON）・評価コマンドを、再現検証にそのまま渡せる形で報告にまとめる。
- 基準の reference と replay は、E002 または E004 の出力（同じ評価commit・同じ既定値で作られ、SHA-256 を照合済み）を再利用してよい。再利用する場合は、SHA-256 と出所を記録する。
- 研究記録（`knowledge/research/`）には書かない。実験記録は `outputs/e008/` に置く。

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
