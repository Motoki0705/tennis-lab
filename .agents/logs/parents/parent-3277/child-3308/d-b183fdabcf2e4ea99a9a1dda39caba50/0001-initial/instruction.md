# 実験 E005 の具体指示: 外れた1台の除外に、前後の向きとの一貫性条件を加える（H002）

研究issue #3277（消失と向き）の研究ループの子 #3308 の実験 E005。担当は `e005` ワーカー。

## 前の実験 E002 の結果（開始commit `9d5ac398585b813cce76ef8e7e0c3686ac1bb706` がその実行commit）
- 変更: 胴体の inlier を持つカメラが3台以上あり、40 px を超えたカメラが1台だけの frame で、その1台をゲートの判定から外す。設定 `placement.exclude_single_outlier_view=true` で有効になる。
- 結果:
  - 採否規則は `eligible=true` だった。8 clipで82 frameを回収し、mesh可用率は 99.665→99.890%、消失区間は 46→26 になった。副指標は差0。
  - 出力は `[local path]`（読むだけ）。`recovered-frames.csv` が回収frameの一覧。
- 親の追加の確認で分かったこと:
  - **向きの指標は、比べる方法すべてで向きが有効な frame の共通部分で計算される。** そのため、回収した frame は向きの主指標にも135°の件数にも入らず、回収した mesh の向きの誤りは採否規則に現れない。
  - 回収した frame の mesh の向き（`heading_rad`）を、その frame の幾何参照（`reference_heading_rad`。強い参照を満たさない「弱い参照」を含む）と比べた。

    | 群 | n | 45°以上 | 90°以上 |
    |---|---:|---:|---:|
    | 基準で mesh が有効な frame（弱い参照） | 3,402 | 8.8% | 1.8% |
    | E002 で回収した frame（弱い参照） | 63 | 47.6% | 36.5% |

  - 回収した frame の向きを、前後±15 frame以内で基準でも mesh が有効だった最寄りの frame の向き（両側にあれば円周上の線形補間）と比べた。
    - 差の中央値は 0.4°、75%点は 1.6°。
    - 45°以上は14件、90°以上は9件。
    - 前後の frame からの最大の距離は8 frame。
  - 参照と90°以上ずれた23件の多くは、前後の採用 frame も参照から大きくずれていた（中央値72°）。例: clip_012 P1 f227 付近と f326〜329、clip_002 P1 f424 付近。これらの区間はもともと向きが誤っており、E002 はその間の穴を埋めた形になっている。
  - 一方、clip_024 P1 f229 では、前後の採用 frame は参照と4°しかずれていないが、回収 frame は127°ずれていた。ゲートが局所的な向きの誤りを捕まえていた例である。

## 仮説と変更
- 仮説 H002（改良）: 外れた1台の除外で回収した frame のうち、前後の向きと一致するものは配置が正しい。前後と大きく食い違うものは向きの誤りなので、棄却を続けるべきである。一貫性の条件を加えれば、可用率の改善の大半を保ったまま、局所的な向きの誤りを mesh として出さずに済む。
- 変更（E002 の実装の上に追加する）:
  - 対象: 外れた1台の除外で初めてゲートを通る frame（元の判定値では 40 px を超える frame）だけ。元のゲートを通る frame は変えない。
  - 比べる向き: その frame の mesh の物理的な向き（SceneResult の heading と同じ定義。SMPL の前方 +Z を `global_orient` で回したコートXY上の方位）。
  - 前後の基準: 同じ選手で、前後 `K` frame以内にある、元のゲートで mesh が有効な最寄りの frame の向き。
    - 両側にあれば、frame の距離で円周上の線形補間をする。片側だけならその値を使う。
    - どちらにも無ければ、棄却を続ける。
  - 判定: 円周差が `θ` 以下なら mesh を有効にし、超えれば棄却を続ける。
  - 値は事前に `K = 8`、`θ = 45°` に固定する。
    - `K` は E002 の前後の最大距離が8だったことに合わせた。
    - `θ` は、E002 の一貫した回収（差の75%点 1.6°）と食い違い（90°以上）の間に置いた。
    - validation で値を探索しない。
  - 明示的な設定キーで有効にする（例: `outlier_view_heading_window_frames`、`outlier_view_heading_max_deg`）。`exclude_single_outlier_view=false` のときや既定値のときは、E002 の開始commitの既定と同じ出力にする。
  - 一貫性の条件で棄却を続けた frame と、その差を診断に記録する。
- 期待: 回収は約68 frame（親の試算）。可用率の改善と消失区間の減少は採否規則の改善判定に残り、前後と90°以上食い違う回収は0件になる。
- リスク: 前後の採用 frame 自体の向きが誤っている区間（上の clip_012 P1 など）では、この条件では誤りを防げない。それは H005 の範囲として記録だけする。

## E005 の追加の報告（親の品質確認に使う）
- 回収した frame（E005 で有効、基準で棄却）の一覧を、E002 の `recovered-frames.csv` と同じ列で出し、次の列を加える。
  - 前後の基準の向きとの差
  - 使った前後の frame
  - 弱い参照・強い参照の区別
  - 前後の採用 frame の参照との差（中央値）
- 一貫性の条件で棄却を続けた frame の一覧と、その参照との差も出す。
- 上の表と同じ集計（基準の mesh 有効 frame と回収 frame の、参照との差45°以上・90°以上の率）を、強い参照と弱い参照に分けて出す。
- 回収 frame と前後の採用 frame の、参照との差の比較も出す。回収した向きが文脈より悪いかどうかを判断するため。
- 基準の reference と基準の replay は、E002 の出力（同じ評価commit・同じ既定値で作り、SHA-256 を照合済み）を再利用してよい。その場合は、SHA-256 と出所を記録する。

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
