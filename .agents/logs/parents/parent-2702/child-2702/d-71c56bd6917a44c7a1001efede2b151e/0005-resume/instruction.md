# #2702 primary 第2ターン: DINOv3担当の統合と、Co-DINO本番GPU計測（第1段）の投入

前ターンのPR #3197（HEAD `ae48fe9dfa2e0c389c07999490e36a260cee0313`）を確認した。資産固定・推論契約・CPU照合・smoke・見積もりを受け入れる。親がGPUの空き（queueの実行中・待機中ジョブ0、GPU使用14MiB）を確認し、他の親に投入予定を共有した。人間の指示により、この時点での再確認は不要。

## 1. 先にDINOv3担当のbranchを統合する（GPUジョブ投入の前）

- 別担当「dinov3」の成果 `origin/codex/parent-2702-issue-2702-dinov3`（PR #3192、HEAD `b0341c8c139932336257f9f3eb3da685e82c045e`）を、このbranchへmergeする。追加されるのは `knowledge/runs/run-meiji-codetr-dinov3-detection/DINOV3.md`、`dinov3_detr.py`、`tests/unit/knowledge/test_dinov3_detr_comparison.py` の3ファイルで、Co-DINOのファイルとは重ならない想定。重なったら内容を確認して解消する。
- run直下の `README.md` の DINOv3 節に、`DINOV3.md` へのリンクと現状を1〜2文で書く。DINOv3 7B は公式設定でRTX 5060 TiのVRAMを超えるので未計測。別機材での実行は人間に確認中。DINOv3のファイルの中身は変えない。
- 関連テスト（両adapterのテストと既存比較のテスト）・pre-commit・`scripts.ci_metrics.prepush` を通してcommit・pushする。PR #3197 の本文にDINOv3の統合を追記する。`Refs #2702` のままにし、closingはまだ書かない。PR #3192 の close は親が行う。
- このcommitを本番ジョブの実行commitにする。**ジョブがqueueにある間は、このworktreeでジョブが使うファイル（codino.py・codino_run.sh・依存先）を変更しない。** queueはジョブ開始時のworktreeの内容で実行する。

## 2. 本番GPU計測の第1段を投入する（すべて `--resource all`、`--issue 2702`、共有queue）

投入直前に `training_queue.sh status` と `list` で、他の実行中・待機中ジョブが無いことをもう一度確認する。あれば投入せず、状況を報告して `needs_parent` で返す。次の順で、CODINO.mdの「Full-cohort commands」の形で投入する。

1. Swin-L: PT16全件精度（B=1、6,844画像）→ PT16速度 B=1 → TRT16 build（qualification-v1のB=1 graphを複製した新しいengine dir）→ TRT16 parity（PT16との比較、逆順を含む）
2. ViT-L: 同じ4つ
3. 両モデル: 限定的なCUDA FP32対照。固定96画像の速度入力で、PT16とCUDA FP32の検出を既存の共通parity比較器で照合する。目的は前ターンのCPU FP32とCUDA PT16のずれ（ViT-L は score≥0.50 で IoU P05 0.9757）の原因が、精度なのかattention kernelなのかを分けること。全件のPT32はスコープ外（2026-11-25のユーザー判断）なので、96画像を超えない。adapterにCUDA PT32の経路が無ければ、受入済みのコードを広く変えずに追加できる範囲で追加し、テストする（1の統合commitに含めてから投入する）。

TRT build がVRAMやhost RAMの上限に近づく恐れがある場合は、build時のpeakを記録できるようにする。16GB GPUのVRAM上限付近でWindowsホストが固まった事例がある。投入後は全jobのIDを `wait.kind: "queue"` でまとめて宣言して終了する。

## 3. 結果を受けたターンでやること

- 各receiptの検証（exit code、予測hash、6,844画像・26,276採点対象、速度300反復、NVML/torch peak）と、精度（Recall@0.50/0.75、小人物、共通score 0.50）・速度の要約。
- parityが通ったTRT16 planについて、TRT16全件精度と速度B=1を第2段として投入してよい。投入前に、queueに他の親の実行中・待機中ジョブが無いことを確認する。無ければ投入して、同じく `wait.kind: "queue"` で宣言する。他のジョブがあれば投入せず、`needs_parent` で返す（親が空きを待つ）。parityが通らなければ、TRT16は「変換不具合」として診断と根拠を記録する。Pareto候補にはせず、別backendへの暗黙fallbackもしない。
- B=2速度は余裕があれば別集計する。Torch allocatorを12GiB程度に制限した短いqualificationでpeakが14GiB未満に収まることを確かめてから投入する。収まらなければ未計測とし、根拠を記録する。主条件より後に回す。
- 結果はCODINO.mdとrun READMEに記録し、raw receiptのhashとqueue job IDを残す。既存の比較表・Pareto図の拡張（既存runのファイルは読み取り専用、新run内に作る）、代表画像、近接・重複・欠測・連続性の診断は、TRT16の結果が揃ってから親が次のターンで指示する。
