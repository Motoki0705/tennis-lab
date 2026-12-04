Python 3.11.15 で監視した LSF 3525 は、更新 16 まで正常に完了しました。同じ更新 3〜16（224 例、599,032 token）では、micro-batch 1 の方が速く、ピーク VRAM も低くなりました。 [実測と SHA-256](https://github.com/Motoki0705/tennis-lab/issues/3445#issuecomment-7406322126)

| micro-batch | 秒／更新 | token／秒 | ピーク VRAM |
| --- | ---: | ---: | ---: |
| 1 | 57.92 | 738.73 | 61,529 MiB |
| 2 | 61.13 | 700.01 | 67,029 MiB |

次は micro-batch 1 で gradient checkpointing を隔層に変えます。HEAD は `38022b9d39c583a2115ff92f8e03e9ab80aae66b`。独立 job を登録し、評価ジョブの終了を待っています。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T084330Z_3f3c0a99f341_i3445-bf16-alternate"]}}