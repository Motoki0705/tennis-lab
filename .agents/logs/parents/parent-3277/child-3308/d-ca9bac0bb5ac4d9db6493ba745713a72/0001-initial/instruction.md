# 実験 E001 の具体指示: v6 validation での欠落と向きの急変の内訳診断

研究issue #3277（消失と向き）の研究ループの子 #3308 の実験 E001。担当は `e001b` ワーカー（`e001` の名前は起動失敗で別の開始commitに紐付いたため使わない）。

## 固定条件（正本は #3277 本文の「指標」「評価方法」「変更範囲」）
- データは multiview-v6（manifest SHA-256 `24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955`）。D0 の評価manifest（SHA-256 `6cd26882b242cdce2a3473e3261e6b52736b0e0083f530c6a9a7aa42cb4a2609`）の validation 11 clip だけを使う。
- **test split は開かない・読まない・集計しない。**
- 評価の入口は `src/tennis_scene/evaluation/body_placement`（#3317 でmain入り。評価commit `9bdf7f649946b5942475cb6eb52db7cb39ac7c28`。この実験の開始commitは、これを研究記録branchに取り込んだ `0bc1cec7d843ad0b8a50dd12adebf127dd4b0989`。上流のコードは評価commitと同じで、差分は `knowledge/research/` の研究記録だけ）。使い方は同じディレクトリの README の「Meiji multiview-v6 evaluation」節。
- v6 validation の再生・採点の既存出力（基準の再生バンドル、参照、report.json）は #3307 の worktree `[local path]` にある。読むだけにして、書き換えない。新しく再生する場合は自分の outputs に出す。
- 次は変更禁止: 評価コード・幾何参照・D0 の評価manifest・v6 の公開物と選手GT。
- GPU は使わない（`CUDA_VISIBLE_DEVICES=`、`OMP_NUM_THREADS=2` など）。

## 目的
上流処理を変える前に、v6 baseline の主指標を動かしている欠落と向きの急変の原因を、frame単位の内訳として測る。

v6 validation の baseline:
- mesh 有効は 36,258 / 36,380 player-frame（99.665%）
- 消失は46区間
- 幾何参照と135°以上ずれたframeは22件
- heading P95（clip平均）は 17.004°

v5 では欠落703 frameで、その81%は長い未確定区間2つ（571 frame）だった。v6 では欠落が122 frameに減ったが、区間数はほとんど変わっていない。

この診断で、次の仮説のどれに予算を使うかを決める。

| 仮説 | 想定する原因 | 想定する対処 |
|---|---|---|
| H001 | カメラ間のID対応と追跡の断片化 | ― |
| H002 | 身体配置の再投影棄却（1台の外れ値） | ― |
| H003 | GVHMR区間の継ぎ目 | ― |
| H007 | 2D観測が1台だけのframe | 接地による配置 |

## やること
1. 公開物の再生出力（評価の入口の `replay`。変更なしの main）から、validation 11 clipの欠落player-frameを全件抽出する。区間ごとに、選手・clip・開始と終了のframe・長さを出す。
2. 各欠落frameを、#2743 のD0診断の分類で原因に割り当てる。分類の実装は `knowledge/runs/run-i2743-player-motion-d0/`（`README.md`・`diagnose.py`・`episodes.py`・`observations.py`）にある。v6 の入力に合わせて移植・実行する。分類は次の7つ。
   - ① 検出候補不足
   - ② ID対応
   - ③ 三角測量の支持不足
   - ④ GVHMR身体区間の対象外
   - ⑤ 配置・再投影棄却
   - ⑥ scene公開で欠落
   - 上流の原因未確定
3. 原因ごとに、次を追加で測る。
   - ⑤: frameごとに、カメラ別の胴体の再投影残差を出す。「1台だけ大きい」「2台以上で大きい」「全カメラで大きい」の件数を数える。棄却理由コードの内訳も出す。
   - ④と区間端: 欠落frameが GVHMR の区間の端か内側か。前後の区間に GVHMR 出力が保存されているか。区間をまたぐ root の跳び（m）と、β の差。
   - ②と未確定: 有効な2D観測（信頼度が評価と同じ基準を満たす）があるカメラの台数。カメラ内の追跡IDが前後で安定しているか。そのframeに GVHMR 出力があるか。
   - 区間をまたぐかに関係なく、各欠落区間の両端で同じIDが続いているか。
4. 幾何参照と135°以上ずれた22 frameを分類する。
   - 欠落・GVHMR区間端・ID切替の近くか（前後何frame以内か）。
   - ±π 境界か。
   - 左右交換の疑いか。
   - 実ターンか。
   - 判定不能か。
   - 採点できたframeあたりの135°の率と、heading P95 への寄与が大きい clip と frame も出す。
5. 欠落と135°が clip ごとにどう分布しているかを表にする。改善が何 clip に及びうるかを判断する材料にする。

## 出力と報告
- 診断用のコードと出力は、専用worktree の `outputs/e001/` に置く。この実験ではPRを作らない。上流処理のコードは変更しない。
- 結果を Markdown の報告にまとめ、最終回答に含める。報告には次を書く。
  - 上の各項目の表（clip・選手・frame番号つき）
  - 入力のSHA-256と実行commit
  - 実行コマンド
  - 実行時間
  - 分類できなかったframeと理由
- 「観測」（実測の事実）と、原因についての推定を分けて書く。推定には根拠を添える。
- 長いCPU実行は、[CI・ローカルqueueの待機](.agents/skills/parent-session/references/workers.md#ciローカルqueueの待機) のローカルjobとして起動する。job ID を `kind: "local"` で宣言して終了し、結果を受け取ったターンで集計する。
- 完了したら `state: "done"` で返す。分類の定義を変えないと進められない場合は、`state: "needs_parent"` で理由を返す。
