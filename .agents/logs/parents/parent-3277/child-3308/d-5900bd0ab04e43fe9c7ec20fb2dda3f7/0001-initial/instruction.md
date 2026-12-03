# 実験 E015 の具体指示: 向き側の候補 E014（G90F45）の独立した再現検証

研究issue #3277（消失と向き）の研究ループの子 #3308 の実験 E015。担当は `e015` ワーカー。あなたは E014 の実装者とは別の担当で、**実装から独立した再現検証**を行う。予算の最後の実験である。

## 再現の対象（E014 の G90F45。親が選んだもの）
- 実行commit `dded860a3caec44aceab5609a3c1347e408f3de3`（この worktree の開始commit、branch `codex/parent-3277-issue-3308-e014`）。E008 の実行commit `849cdea7e6d973dab28ce6278d59cf8aaeead43b` の上に、E008 の後段の局所的な配置し直しを加えたもの。
- 設定（`--placement-overrides`）:
  `{"exclude_single_outlier_view": true, "outlier_view_heading_window_frames": 8, "outlier_view_heading_max_deg": 45, "gvhmr_boundary_hold": "fixed_endpoint", "gvhmr_flip_refit_seed_deg": 90, "gvhmr_flip_refit_grow_deg": 90, "gvhmr_flip_refit_max_deg": 45, "gvhmr_flip_refit_sigma_deg": 10}`
- 無効対照（E008 と同じ出力になるはずの設定）: 上の4つの `gvhmr_flip_refit_*` を null にしたもの。
- 評価commit `9bdf7f649946b5942475cb6eb52db7cb39ac7c28`。データは multiview-v6 と D0 評価manifest の validation 11 clip（固定条件を参照）。
- E014 が報告した値（照合の相手。生成には使わない）:
  - 基準（E002）比: `eligible=true`。mesh可用率 99.66465 → 99.91204%（差の95%区間 [+0.11549, +0.43778]）、消失区間 46 → 13（[−53, −14]）、強い参照の135°以上 22 → 22、heading P95 17.003937° → 17.003937°、固定点の再投影 P95 11.769368 → 11.761734 px、ほかの副指標は差0。
  - E008 比: 主指標はすべて差0。E008 と違う行は65行（clip_002 12、clip_012 36、clip_022 1、clip_063 16）で、それ以外の36,315行は全配列で E008 とバイト一致。
  - 対象区間: 種から9区間、旋回の規則で3区間を除外、局所 fit 6区間、置き換え5区間・65行、ゲートで全体を戻した1区間（clip_002 P1 f418〜431）、未収束0。
  - 弱い参照（E008 と共通の3,454行）: 45°以上 321 → 306、90°以上 76 → 53、135°以上 24 → 13。
  - E014 の出力: `[local path]`（記録 `E014.md`、再生と採点 `validation.replay.NzmafE/G90F45/`、集計 `analysis.validation.undKyo/`）。
  - E008 の出力（E011 で再現済み）: `[local path]`。基準の出力: `[local path]`。
- 背景の記録（読むだけ）: E012 の映像判定 `[local path]`（区間一覧 `validation.tbEBvB/diagnosis/intervals.csv`）、E013 の記録 `[local path]`。

## やること
1. **作り直し（既存の出力は生成に使わない）**: 新しい出力先（自分の worktree の `outputs/e015/` の下、バンドルごとに新しいディレクトリ）に、次をすべて作り直す。
   - 評価commit `9bdf7f64` の clean な detached checkout（新しく作る）で `reference` と基準の `replay`（override なし）。
   - この worktree（`dded860a`、clean）で、候補（G90F45）と無効対照の `replay`。
   - 評価commitの checkout で、候補を基準に対して `score`。
   - checkout とデータのパス、実行コマンド、job ID、実行時間、入出力の SHA-256 を記録する。
2. **照合**:
   - 主指標・副指標・`decision` の全項目と clip 別の値が、E014 の G90F45 の `report.json` と一致するか。違えば差と原因を調べる。
   - 候補の NPZ が E014 の G90F45 の候補と、無効対照の NPZ が E008 と、基準と reference の NPZ が E002 と、SHA-256 で一致するか。
3. **独立した品質確認**（E013・E014 の解析スクリプトは使わず、自分で書く）:
   - 候補と E008 の NPZ を全配列で比べ、違う行の集合を作る。E014 の報告の65行と一致するか。それ以外の行がすべてバイト一致か。
   - 置き換えた区間ごとに、E008 と候補の mesh の向き、保存 GVHMR の向き（E012 の `diagnose.py` の変換を使ってよい）、強い参照・弱い参照との差を並べる。
   - E012 の判定別（mesh が誤り・参照が誤り・判別できない・区間の外）に、置き換えた行の数と、参照との差の変化（90°・135°以上の行数）を出す。参照が誤りの区間の行が変わっていないかを確かめる。
   - E008 と候補の両方で mesh が有効な弱い参照の行で、45°・90°・135°以上の行数。
   - E008 の回収90行が候補でも有効か。
   - 候補の診断から、旋回の規則で除外された区間と、ゲートで戻された区間を一覧にし、それらの行が E008 のままであることを確かめる。
4. **映像による独立の確認**:
   - 置き換えた5区間それぞれで、置き換え前後の向きの差が最大の frame と、区間の始め・終わりを、4カメラで切り出す。重ねるのは、2D keypoint、E008 の前方、候補の前方、参照の前方（あれば）。描画には E012 の `render.py` を使ってよいが、判定は E014 の判定を見ずに自分で行う。
   - 区間ごとに、E008 と候補のどちらの前後が映像と合うか、または判別できないかを、根拠（胸の文字、顔、背面、つばの向きなど）とともに書く。E008 では合っていたのに候補で合わなくなった区間の数を数える。
5. **コードの確認**: `git diff 849cdea7e6d973dab28ce6278d59cf8aaeead43b dded860a3caec44aceab5609a3c1347e408f3de3` を読み、次を確かめて報告する。
   - 評価コード・参照・データ・本番の既定値に変更がないこと。
   - 既定値（設定なし）では新しい処理が一切働かないこと。
   - 置き換えない区間（ゲートで戻す・未収束・旋回の規則で除外）が、診断に記録されていて、黙って捨てられていないこと。その他の静かなフォールバックがないこと。
   - 旋回の規則と区間の選択が、顔の参照や映像を実行時に使っていないこと。
   - 局所 fit が区間の外の状態を変えないこと。
   - 関連 pytest を実行し、件数と結果を書く。
- **コードは変更しない**（バグを見つけたら直さずに報告する）。研究記録（`knowledge/research/`）には書かない。実験記録は `outputs/e015/E015.md` に置く。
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
