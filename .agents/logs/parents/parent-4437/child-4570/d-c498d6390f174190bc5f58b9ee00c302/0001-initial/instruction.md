前提の #4445（PR #4537）は merge commit `0dff0cc42f6763d4cd9c31a016cfef4e9c7d8079` でmainに入った。E: の `[local path]` が登録済みで、digest は Web `ae40f4872de420b7e6c958183c5e5912b9beb5eb6b6232dead1bd5c388fd6a0a`、TrackNet `ee2d0302ce35d0d844a3971976c0a2be8bed9f0edb50a02c19fea8d0da12d9d1`、Meiji `d05b23362a95ee9e5f8fc18bd8a9822200820d1d5a9edd3a1c817b5fb55b3332`。これらのdatasetは読むだけにし、書き換えない。

#4569・#4570・#4571 は並行で進む。旧store reader（`src/tasks/ball_detection/data/store`）と旧データは最後の子で消すので、自分の担当の利用箇所を外すだけにする。`src/utils/configuration` やREADMEでmainと衝突したら、最新のmainを取り込んで解消する。

mainの全体CIの既存の失敗は ball_detection の外で約214件（#4328 の修正で3件減った）。比較には同じ時期に手動実行したmainのCIを使う。

正式レビューの修正ターンで検証jobの完了を待つときは、wait を返すターンでは push しない。jobの結果を受けた再開ターンで push し、そのHEADを報告する（#4537 で、待機前の push により照合が止まった）。

注釈の事前推論は #4501 で ConvNeXt heatmap（`ball_detection/i935-mixed-ft-s42-epoch09.ckpt`、scene pipelineと同じ）に切り替わっている。この経路は変えない。
