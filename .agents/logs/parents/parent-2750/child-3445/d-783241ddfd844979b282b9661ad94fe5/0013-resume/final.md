micro-batch 2 の計測を再登録しました。前回は LSF 未投入で、現在は LSF 3516 の終了待ちです。評価ジョブの RUN/PEND は上限なしで待機し、他の利用者だけが GPU を塞いでいる時間を累積して 2 時間で停止します。待機・投入判定の 9 ケースを確認しました。 [待機と検証の記録](https://github.com/Motoki0705/tennis-lab/issues/3445#issuecomment-7404976242)

固定の 3 epoch 分で、padding は micro-batch 2 で **2.61%**、4 で **6.61%** でした。まず micro-batch 2 と gradient checkpointing の効果を測り、その結果から varlen packing の採否を判断します。HEAD は `38022b9d39c583a2115ff92f8e03e9ab80aae66b` です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T074050Z_db966b8dcfd9_i3445-bf16-mb2"]}}