A100 で checkpoint からの再開を確認しました。連続実行と再開で、更新 2・3 の loss、更新 3 の adapter 重み、optimizer・scheduler・乱数の状態が一致しました。adapter 設定の差分は `target_modules` の並び順でした。 [照合結果と SHA-256](https://github.com/Motoki0705/tennis-lab/issues/3445#issuecomment-7402511938)

再開した LSF 3511 は更新 16 まで完了しました。更新 3〜16 は平均 **57.92 秒／更新、738.73 token／秒**、ピーク VRAM は **61,529 MiB**、GPU 使用は 30 分 49 秒でした。

次は micro-batch だけを 2 に変え、同じ入力で比べます。HEAD は `38022b9d39c583a2115ff92f8e03e9ab80aae66b`。優先ジョブが稼働・待機中のため、独立 job が空きを監視しており、LSF には未投入です。 [PR #3452](https://github.com/Motoki0705/tennis-lab/pull/3452)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T053332Z_438e4df4f9a2_i3445-bf16-mb2"]}}