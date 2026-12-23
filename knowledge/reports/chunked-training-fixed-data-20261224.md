# 2026年6〜7月の「chunk学習」43件は、固定データだけで学習していた

2026-12-24に確認した。

## 結論

- chunk学習として記録した43件（PLCS 33件、BLCS 10件）は、途中で生成したシーンを1つも学習に使っていない。固定データの学習用シーン（約800件）だけで学習していた。
- 測った値（位置誤差、角度誤差など）は変わらない。誤っていたのは、学習データの説明である。
- 「データを増やした（data-rich）ので」とした説明には根拠がない。データを増やしたときの効果は、まだ調べていない。
- 同じ固定データで学習したrunどうしの比較は、そのまま使える。
- 2026-12-24時点で標準のcheckpointは固定データの設定で学習したもので、影響はない。

## 原因

chunkの切り替えは、datasetを差し替えるだけだった。学習側（Lightning）は、`reload_dataloaders_every_n_epochs` が1以上のときだけ読み込み部を作り直す。当時はこの設定がなく既定の0だったので、最初に作った固定データの読み込み部を最後まで使っていた。切り替えのログは出るため、動いているように見えた。

BLCSは [#1044の作業](../nodes/blcs/000053-group-i1044-qualification.md) で1に設定した。PLCSは2026-12-24に1へ直し、chunk学習で1以外を指定すると、学習を始める前に拒否するようにした（#4957）。

## 根拠

1. **当時のコードを動かした。** 43件のcommitは21個ある。それぞれのcommitのDataModuleと切り替え処理を、本物のTrainerで6 epoch動かした。chunkの生成だけは、目印を付けた偽のdatasetに置き換えた。21個すべてで、全epochが固定データを読んだ。`reload_dataloaders_every_n_epochs=1` を加えると、同じコードがchunkを読んだ。
2. **run自身の記録も合う。** 各runの `curves.png` の最終stepから、1 epochで読んだシーン数を計算した。43件すべてで約780〜810シーンになり、固定データの件数と合う。chunk（1,000シーン）を読んでいれば、切り替え後は1,000シーンになる。例: `run-i545-s4-h4` は200 epoch、batch 8で20,000 step。1 epochは100 stepで、800シーンにあたる。
3. **未commitの変更も見た。** `uncommitted.patch` が空でない4件に、読み込み部の作り直しに関わる変更はなかった。

## 結論が変わる記録

| 記録 | 変わること |
|---|---|
| [#539 容量検証](../nodes/plcs/000048-group-i539-chunked-capacity.md) | wideの回復は、データを増やした効果ではない。固定データのrunとの違いは、勾配累積で実効batchを2から8にしたことだけだった |
| [#535 非対称容量](../nodes/plcs/000036-group-i535-asym-capacity.md) | 次手としていた、データを増やした公平判定は、まだ行われていない |
| [#545 共有と分岐の配分](../nodes/plcs/000051-group-i545-trunk-allocation.md) | 配分の比較は変わらない。悪化の原因とした「チャンクローテーション」は起きていない |

[#545 損失とhead](../nodes/plcs/000067-group-i545-loss-head-tuning.md)、[#560 canonicalなし](../nodes/plcs/000073-group-i560-nocanon-sweep.md)、[#576 カメラ別の読み出し](../nodes/plcs/000074-group-i576-camtoken-posw.md) は、同じ固定データどうしの比較なので、結論は変わらない。

## 対象のrun

各runのノードにも訂正を書いた。

- PLCS 33件: `run-i539-*-chunked` 3件、`run-i545-*` 14件、`run-i560-nocanon-*` 8件、`run-i576-camtoken-*` 3件、`run-i590-courtkp14`、`run-deploy-multiview-plcs-i590-courtkp14-v2`、`run-mono3d-plcs-*` 3件
- BLCS 10件: `run-deploy-multiview-blcs-v3-simfix-c3-6-v2`、`run-mono3d-blcs-*` 9件

次の記録は、chunkを読んでいたので対象ではない。

- [`run-i648-*`](../nodes/blcs/000013-run-i648-blcs-lifecycle-v4-large-pointattn32-rope2d-t512-b1-100ep.md)（2026-07-21）: 読み込み部を毎epoch作り直す設定だった。別の問題として、val/testのシーンが学習に入っていた可能性がある（ノードの注記）。
- `run-i1044-smoke-chunked-v1`、`v2`（2026-10-13）: 4 stepの動作確認で、性能の記録ではない。

## 確認していないこと

- chunkを実際に読ませた場合の精度。再学習はしていない。
- `run-mono3d-*` の固定データ（`data/{blcs,plcs}_broadcast`）が、カメラ設定の修正後に作り直されたかどうか。データは残っていない。
