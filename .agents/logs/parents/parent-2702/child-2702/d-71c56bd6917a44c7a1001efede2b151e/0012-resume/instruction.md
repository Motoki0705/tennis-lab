# #2702 primary 第4ターン: TRT16失敗の原因特定と、比較・診断の作成

第1段の結果を受け入れる（HEAD `3a1e5802f72e90ec12a0d9c5a1160ebe853b8e03`）。
- Co-DINO の PT16 全件精度と B=1 速度は両モデルとも照合済み。
- CUDA FP32 対照で、Swin-L の PT16 とのずれ（score≥0.50 で IoU P05 0.971）は主に精度差だと判明した。
- ViT-L の FP32 は OOM で未計測。

残る問題は TRT16 の失敗原因。今の記録は「必要な workspace と失敗した演算は未特定」で止まっていて、完了条件1の「実行不能の具体的根拠」としては弱い。このターンでは、上限を決めて原因を特定する。並行して、CPU だけでできる比較と診断を進める。

## 1. TRT16 の原因特定（GPU の上限あり）

既存ログから分かっていること:
- 失敗しているのは、グラフ全体を一つにまとめた Myelin の `ForeignNode[graph_input_cast0...graph_output_cast0]`。
- skip された tactic の要求量は、上限を上げるとちょうど同じだけ増えた。workspace を増やすだけでは解決しない可能性が高い。

この見立てを前提に、次の順で進める。

1. **既存比較の TRT16 build 条件を確かめる。** `knowledge/runs/run-meiji-player-model-comparison/` 内の rtdetrv4.py、rfdetr.py、edgecrafter_trt.py、rtdetrv4_fp32attn.py と、src/utils/models/tensorrt_build.py を見る。確かめる項目は次の4つ。Co-DINO の build をこれに揃える。
   - workspace
   - optimization level
   - precision の指定
   - attention の FP32 化の前例
2. **CPU とログで失敗箇所を絞る。**
   - 1 GiB の verbose build ログが手元にあれば、それを解析する。無ければ GPU の短い build で取得する。
   - 必要なら ONNX を backbone、encoder、decoder・head などの部分グラフに分け、どの範囲で Myelin が失敗するかを特定する。部分グラフの export は CPU で行う。
3. **GPU の短い診断 build を投入する。**
   - 本数は合計4件まで、GPU 時間の目安は合計1時間以内。
   - 毎回、投入直前に queue の実行中・待機中ジョブが無いことを確かめる。あれば投入せず `needs_parent` で返す。
   - 既存の 14 GiB device guard と host RAM guard の下で走らせる。
   - 候補は、部分グラフ build、verbose build、モデルの意味を変えない build 設定の変更（optimization level、tactic source など）。
   - LayerNorm や attention を FP32 に保つといった層精度の指定は、主条件の TRT16 とは別条件として扱う。名前と記録を分け、主条件の代わりにはしない。
4. **plan ができた場合**は、その plan で PT16 との parity を逆順込みで取る。parity に通れば、第2段として TRT16 全件精度と速度 B=1 を投入してよい。投入前の queue 確認は同じ。
5. **上限内で plan ができない場合**は、原因（失敗した部分グラフ・演算、TensorRT の版、メッセージ、試した設定）を具体的な実行不能根拠として CODINO.md に記録する。そこで止める。それ以上の大きな workspace や別 backend は試さない。

ジョブが queue にある間は、ジョブが使うファイルを変更しない。必要なコード変更は、投入前に commit しておく。

## 2. 比較と診断（CPU のみ。ジョブが使わない新しいファイルで作る）

既存の run のファイルは読み取り専用で使い、新 run の中に作る。ジョブを待っている間に進めてよい。

1. **比較表**: 既存の比較表（DINO、RF-DETR-L、ECDet、RT-DETRv4。公開表の出典を維持）に Co-DINO の2重みを加え、DINOv3 7B の行も置く。
   - 列: Recall@0.50/0.75、小人物 Recall、共通 score 0.50 の Recall、モデル別閾値の Recall、stage wall P50/P95、NVML peak delta、変換可否、parity
   - DINOv3 7B は「ローカル RTX 5060 Ti では実行不能（根拠は DINOV3.md）、別機材での実行は人間に確認中」と書く。
2. **Pareto 図**: 精度と速度の Pareto 図を拡張する。parity に通っていない TRT16 は候補に入れない。
3. **既存指標・定義での診断**: clip・camera 別、近接・遮蔽・画像端別、matched IoU の分布と欠測を算出する。
4. **追加の診断**: 連続する評価フレームでの検出の途切れ、同じ box への複数選手の重なり、重複・分裂の疑いを、既存の上位候補と Co-DINO で比べる。
5. **代表 overlay**: 改善した例と悪化した例を、横並びの overlay で数枚ずつ示す。疑似 GT の限界（循環性と選択バイアス）を明記する。
6. **#2636 との関係**: 失敗事例との関係を考察する。追跡・3D で次に確かめるべき候補を書く。下流の本格比較は別の採用判断に残す。

予測ファイル・図・指標は hash 付きで knowledge に記録する。既存の比較結果と標準経路が変わっていないことを確かめる。PR は `Refs #2702` のままにする。

## 終了の仕方

- GPU ジョブを待つ場合は、投入した全 job ID を `wait.kind: "queue"` で宣言して終える。
- 1 と 2 が両方終わった場合は `done` で返す。最終報告には、残っている作業と、DINOv3 7B を除いた完了条件の充足状況を書く。
