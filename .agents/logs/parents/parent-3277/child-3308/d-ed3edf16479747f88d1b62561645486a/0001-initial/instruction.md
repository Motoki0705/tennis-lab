# 実験 E010 の具体指示: 肩の無向の軸を配置 fit の観測項に加える（H009）

研究issue #3277（消失と向き）の研究ループの子 #3308 の実験 E010。担当は `e010` ワーカー。

## 仮説 H009
mesh の胴体軸（肩・腰の水平軸）が観測からずれていることが、heading P95 の主な成分である。三角測量した肩の無向の軸角の残差を配置 fit の観測項に加えれば、heading P95 が下がる。

## 評価上の注意（必ず守る）
幾何参照は、同じ frame の三角測量した肩・腰の軸と、顔（鼻と両耳）の符号から作られる（評価の README「Use measured COCO17 joints on the same frame」の段落）。参照に使う手がかりを fit に加えると、参照との一致の改善の一部は構成上生じる。そこで次の設計にする。
- 主な設定では、fit に加えるのは**肩の対（5, 6）の無向の軸だけ**にする。腰の対と顔は使わない。
- 使わなかった腰の対の参照（`reference_hip_heading_rad`。顔の符号付き）との一致が、基準より良くなるかを報告する（強い参照の frame と、腰の参照が有限な frame の両方で、中央値・P95・135°以上）。腰との一致も改善すれば、mesh の向きが全体として良くなった独立の裏付けになる。肩の参照（`reference_shoulder_heading_rad`）との一致も並べる。
- 比較のための設定として、肩と腰の両方の軸を使う設定を1つまで加えてよい。その結果は、構成上の改善を含むものとして区別して報告する。

## やること
1. **実装**: 配置 fit の目的関数に、mesh の肩の対の水平の無向の軸と、三角測量した肩の対の水平の無向の軸との角度差の残差を加える。
   - 無向なので、角度を2倍した空間で比べる（例: 倍角の単位ベクトルの差）。180°の曖昧さで符号が反転しないこと。
   - 対象は、肩の両関節が三角測量されていて、水平の幅が評価と同じ0.12 m以上ある frame。関節の inlier カメラ数などの条件は、既存の fit の関節の扱いに合わせ、報告に書く。
   - 重みは角度の σ（度）で指定する設定キー（例: `torso_axis_sigma_deg`、`torso_axis_pairs`）。既定は無効。既定のままなら基準とバイト一致すること。
   - 既存の観測項・時間項・ゲートは変えない。
2. **設定（最大3つ）**: σ を2つ（例えば観測の軸の雑音の水準とその2倍。雑音は静止に近い frame で測る）と、必要なら肩と腰の両方の比較設定を1つ。validation の前に固定する（共通の条件を参照）。
3. **評価**: 各設定を validation で再生し、`score` で採点する。共通の報告、向きの実験の報告、上の腰の参照との一致を出す。
4. **テスト**: 倍角の残差（180°の反転で不変、90°で最大）、対象 frame の選び方、無効時に既存の目的関数と一致することの単体テストを追加する。関連 pytest と pre-commit を通す。
- 研究記録（`knowledge/research/`）には書かない。実験記録は `outputs/e010/E010.md` に置く。

## 向きの実験に共通する条件（E009・E010）
- 背景（E006 の診断。記録は `[local path]`、出力は同じ worktree の `outputs/e006/`。読むだけ）:
  - heading P95 を上回る行では、mesh の胴体軸（肩・腰の水平軸）と参照の軸のずれが大きい（無向軸差の中央値13.3°）。135°以上の22行のうち15行は軸差が20°を超えた。
  - 大きな誤差は速い旋回に集中する（mesh の向きの速度が360°[local path] P95 144.6°、135°以上22行中10行）。区間端や ±π の扱いは主因ではなかった。
  - S6（`{"orientation_mode":"off","orientation_weight":null}`、向きの時間項なし）は P95 −0.346°［−0.604, −0.084］と mesh可用率 +0.085 pp だった。しかし135°以上が clip_002 P1 f431–434 と clip_012 P3 f780・f784 で新たに6行増え（clip_023 P4 f1568–1571 の4行は解消）、消失区間と新規固定点欠測も非劣性を外れた。S6 の出力は `outputs/e006/validation.Sg7CEV/S6/`。
- 開始commitは `0bc1cec7d843ad0b8a50dd12adebf127dd4b0989`（基準と同じコード）。基準の reference と replay は E002 の `[local path]` を再利用してよい（receipt と NPZ の SHA-256 を照合し、出所を記録する）。
- **非劣性の余裕は厳しい。** 135°以上・消失区間・mesh可用率・新規固定点欠測は許容損失0で、clip 単位の bootstrap の区間が悪化方向に0を超えると不適格になる。1 clip で1行増えるだけで落ちうる。設計の段階で、向きの変更が mesh のゲート（40 px）と固定点の欠測に与える影響を考える。
- **設定は validation の前に固定する。** 試す設定は最大3つ。値と選んだ理由を `outputs/<実験ID>[local path]` に書いて commit してから、validation の再生を始める。結果を見て値を変えない。
- 報告に加えるもの（共通の「報告」に加えて）:
  - 3つの設定それぞれの採点結果と `decision` の全項目。
  - 135°以上の行の、新規と解消の一覧（clip・選手・frame）。
  - 強い参照の frame の、向きの誤差が10°以上変わった行の数と、良化・悪化の内訳。
  - **弱い参照の frame での比較**: 基準と候補の両方で mesh が有効な frame で、弱い参照との差が45°・90°・135°以上の率を、基準と候補で並べる（強い参照の外で悪化していないことの確認）。
  - mesh の回収と新規の棄却の数。回収があれば、共通の報告の「回収された frame の品質」も出す。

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
