M2 の Transformers は val 64件を完走し、保存物の SHA-256 を確認しました。速度は **0.456件/秒**、ピークVRAMは **14,463 MiB**、厳格採点では64件すべて `parse_error` でした。

vLLM 初回は、起動時の FlashInfer コンパイルが `curand.h` の欠落で失敗しました。許可された1回の再試行として、オプションの sampler を無効にした排他ジョブ **3471** が実行中です。M2 の Transformers 出力は再利用します。M3 は GPU が空いてから同じ64件で照合します。 [vLLM 0.34.0 の sampler 実装](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/sample/ops/topk_topp_sampler.py)

ジョブ手順の更新を含む HEAD `64bc9bd9e25417b06bd8f2a3abc107d9fe7a4ac4` では push 前規約テスト292件が通過しました。本番の Drive 保存手順は準備済みです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T085110Z_9d8ae58447be_eval-3388-parity-sampler"]}}