単フレーム対照8条件の速度計測がすべて終了コード0で完了しました。実行 HEAD `e32943fe9033e9a4b11445e5dc8c4374fa0f9f73` を照合し、各条件の定常300件の入力順・P50・P95・スループットを生データから再計算しました。長系列も全条件で1,288フレームを処理しました。キューでの経過は約33分19秒です。

| 条件 | 定常 P50／P95（ms/frame） | NVML ピーク増分 短／長（MiB） |
|---|---:|---:|
| DINO PT16 | 188.62／232.86 | 2,406／2,366 |
| DINO TRT16 | 114.68／143.50 | 984／954 |
| RF-DETR-L PT16 | 135.76／208.08 | 368／328 |
| RF-DETR-L TRT16 | 54.78／167.75 | 142／112 |
| ECDet-L O365 PT16 | 84.46／211.93 | 324／284 |
| ECDet-X O365 PT16 | 66.25／152.62 | 432／392 |
| RT-DETRv4-L PT16 | 97.80／184.52 | 338／298 |
| RT-DETRv4-X PT16 | 151.19／216.67 | 570／530 |

長系列では30フレーム以降の全記録点で、各条件のNVML使用量は一定でした。集計値と入力・モデル資産・生レポート・保存ログのSHA-256を [baseline-speed-results.json](https://github.com/Motoki0705/tennis-lab/blob/f6a65386196e49495d000f497376f9217b948c92/knowledge/runs/run-meiji-temporal-detr-detection/baseline-speed-results.json) に記録しました。今回の数値は単フレーム対照の実測です。時系列モデルとの比較と数値 parity の確認は残っています。

記録コミットは `f6a65386196e49495d000f497376f9217b948c92` です。ナレッジ検証と記録差分の pre-push テストを登録し、CPU・メモリ枠の空きを待っています。検証完了後にこのコミットを push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T184542Z_247d89806d86_temporal-baseline-speed-evidence"]}}