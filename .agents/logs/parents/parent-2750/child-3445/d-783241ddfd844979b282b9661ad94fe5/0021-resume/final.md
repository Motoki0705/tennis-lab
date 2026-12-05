tool call の初回スモークは LSF 3555 で 3 更新まで完了しました。loss は **0.111956 → 0.067906**、処理量は **739.80 token／秒**、ピーク VRAM は **61,457 MiB**、GPU 確保は 12 分 9 秒でした。 [実測と SHA-256](https://github.com/Motoki0705/tennis-lab/issues/3445#issuecomment-7419225872)

HEAD `e19cf055d5c41417b3fb229124380d05758edd81` のまま、更新 1 の checkpoint からの再開を登録しました。評価ジョブの終了後に投入し、更新 2・3 の loss と更新 3 の学習状態を連続実行と照合します。A0 比較用の #3506 の非思考 val 848 件も確認済みです。 [PR #3452](https://github.com/Motoki0705/tennis-lab/pull/3452) [A0 の結果](https://github.com/Motoki0705/tennis-lab/issues/3506#issuecomment-7411633058)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T173650Z_8d9b241e2661_i3445-tool-resume"]}}