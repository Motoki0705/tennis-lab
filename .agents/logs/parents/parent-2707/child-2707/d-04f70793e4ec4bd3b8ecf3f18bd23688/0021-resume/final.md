**major 2 は再現確認済みです。** 96行の固定CSVを明示入力にしました。元コミットを含まないGit環境で再採点し、27.43秒で保存済みJSONとバイト単位で一致しました。 [固定CSV](knowledge/runs/run-meiji-temporal-detr-detection/followup/standard-track-upstream.csv)

**major 1 は実測待ちです。** 保存済みTAQを標準の特徴計算・選手選別・選別後のpose出力へ接続するコードを追加しました。028/cam3を先に、続いて004/cam3を処理するGPUジョブを登録しました。両経路の受入、交差前後のBBoxとID、標準経路との比較overlayはジョブの成果物で確認します。

ローカルHEADは `43153e11c6d7cf3cc0e5ed1c26cb05e078adf588`。追加2件を含む対象テスト26件とpre-commitが成功しました。実測結果を反映し、push前検証を経て同じ [PR #3291](https://github.com/Motoki0705/tennis-lab/pull/3291) を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203733681916460257_2026-12-03T02-51-58-083539742Z_752305_i2707-tennis-scene-connection-v1.job"]}}