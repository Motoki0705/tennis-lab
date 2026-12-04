試行専用の監視ラッパーを Python **3.11.15**（`[local path]`）で起動するようにしました。以前の例外を起こす CPU 再現で正常終了し、venv がない場合は終了値 2 で停止することも確認しました。 [検証記録](https://github.com/Motoki0705/tennis-lab/issues/3445#issuecomment-7405755978)

HEAD `38022b9d39c583a2115ff92f8e03e9ab80aae66b`、同じ入力、BF16・micro-batch 2・SDPA・全層 gradient checkpointing で再投入を開始しました。現在はサーバー側で投入準備中で、LSF ID の発行待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T081714Z_b0fcad3a409b_i3445-bf16-mb2-py311"]}}