BF16・micro-batch 1・SDPA・全層 gradient checkpointing で、A100 上の最初の 3 更新が成功しました。更新 2・3 は平均 **58.29 秒／更新、742.25 token／秒**、ピーク VRAM は **60,731 MiB** でした。LSF 3510 の GPU 使用は 22 分 26 秒です。 [実測と成果物の SHA-256](https://github.com/Motoki0705/tennis-lab/issues/3445#issuecomment-7401875588)

更新 1 の checkpoint からの再開計測を **LSF 3511** に投入しました。更新 2・3 の loss と更新 3 の学習状態を連続実行と照合し、同じ構成で最大更新 16 まで測ります。HEAD は `38022b9d39c583a2115ff92f8e03e9ab80aae66b` です。 [PR #3452](https://github.com/Motoki0705/tennis-lab/pull/3452)

現構成の実測では、20 更新の計測はロード・保存込みで約 35 分です。本番の tool call 形式は入力 token 数に比例すると仮定して、3 epoch の更新だけで約 11.5 GPU 時間と見積もります。構成の選定は残りの計測後です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T045816Z_bac503da8dba_i3445-bf16-resume"]}}