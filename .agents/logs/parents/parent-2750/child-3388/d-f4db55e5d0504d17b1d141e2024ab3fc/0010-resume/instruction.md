## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T085110Z_9d8ae58447be_eval-3388-parity-sampler",
      "name": "eval-3388-parity-sampler",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 745.64,
      "log": "[local path]",
      "log_excerpt": "model=M2 engine=vllm exit=0 finished=2026-12-03T08:55:54Z\nmodel=M3\nJob <3472> is submitted to queue <gpu>.\n<<Waiting for dispatch ...>>\n<<Starting on meiji-ia>>\n<<Job is finished>>\nexperiment_head=c3d8de0fc7c1d979977d32cba635190e61ea8c67 lsf_job=3472 model=M3 flashinfer_sampler=0\nexperiment_head=c3d8de0fc7c1d979977d32cba635190e61ea8c67 lsf_job=3472 model=M3\nmodel=M3 engine=transformers batch=4 started=2026-12-03T08:56:19Z\nmodel=M3 engine=transformers exit=0 finished=2026-12-03T08:59:54Z\nmodel=M3 engine=vllm batch=8 started=2026-12-03T08:59:54Z\nmodel=M3 engine=vllm exit=0 finished=2026-12-03T09:03:22Z"
    }
  ]
}
