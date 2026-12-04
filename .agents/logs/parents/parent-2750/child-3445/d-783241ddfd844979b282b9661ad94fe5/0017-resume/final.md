隔層 checkpointing の LSF 3530 は、BF16 の初回 forward で CUDA OOM になりました。79.25 GiB 中の空きが 35.44 MiB の時点で、76 MiB の確保に失敗しました。GPU 確保は 112 秒、更新は 0 件です。全層の activation を保持する checkpointing 無効条件は、この結果を踏まえて省きます。 [失敗記録と SHA-256](https://github.com/Motoki0705/tennis-lab/issues/3445#issuecomment-7408618321)

次は micro-batch 1・全層 checkpointing を固定し、FlashAttention 2 を SDPA と比較します。固定版の import を確認し、独立 job を登録しました。HEAD は `38022b9d39c583a2115ff92f8e03e9ab80aae66b` で、現在は LSF の投入準備中です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T102201Z_a301f797249e_i3445-bf16-flash2"]}}