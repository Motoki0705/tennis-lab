**MeMOTR TRT16は交差を含む61フレームで全件実行ゲートに合格しました。TAQ-MOTR Mix TRT16は2回の試行を終え、IoU基準に未達です。** 両モデルとも最終試行では全フレームが有限で、PT16とのnative ID照合とリセット後の再実行が完全一致しました。

| モデル | IoU P05（raw / track、基準 ≥0.98） | スコア絶対誤差 P95（raw / track、基準 ≤0.01） | 構築時間 | NVMLピーク増分（構築 / 推論） |
|---|---:|---:|---:|---:|
| TAQ-MOTR Mix | 0.975206 / 0.975198 | 0.002585 / 0.002585 | 753.49秒 | 802 / 524 MiB |
| MeMOTR | 0.988826 / 0.988826 | 0.001613 / 0.001613 | 359.13秒 | 864 / 548 MiB |

- **TAQ**は元のplanで、リセット直後のフレーム250からdecoder第0層の出力にNaNが出ました。第0層だけのFP32化では再発し、decoder全体をFP32にすると有限化しました。中間出力を追加すると元のplanの挙動が変わるため、最初にNaNを生じた演算は未特定です。TRT16を比較から外す判断は親に返します。 [試行記録とplan SHA-256](https://github.com/Motoki0705/tennis-lab/blob/e6ecc84f91a18ebad48849752f723b849cb8bb3f/knowledge/runs/run-meiji-temporal-detr-detection/TRT16.md#L121)
- **MeMOTR**はencoder第0層のMSDA出力ですでに差が見られました。encoder MSDAだけのFP32化では未達で、transformer全体のFP32化で合格しました。全件評価には `memotr-trt16-stride1` と試行2のframe・memory planを使用できます。統合プレビューでreceiptが要求する8ファイルのSHA-256も一致しました。 [全件実行の引数と成果物](https://github.com/Motoki0705/tennis-lab/blob/e6ecc84f91a18ebad48849752f723b849cb8bb3f/knowledge/runs/run-meiji-temporal-detr-detection/TRT16.md#L197)

両receiptを保存traceから再計算し、元のJSONとバイト単位で一致しました。対象テストは **15件合格、CUDAテスト1件skip（7.28秒）**。ruff・mypyと、非有限時の再現処理で修正した動画パスの模擬テストも通過しました。knowledge検証は実際の分岐点を基準にエラー0件でした。`origin/main` を直接比較すると、分岐後に追加された別runのファイルと採番の差で22件のエラーが出ます。

`codex/parent-2707-issue-2707-assets` のローカルHEADは `e6ecc84f91a18ebad48849752f723b849cb8bb3f` です。prepushはCPU・メモリ枠の空きを待っています。結果を受け取るターンで確認し、合格後にpushとCI起動を行います。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T121737Z_51ce82bf7f21_i2707-trt-final-prepush"]}}