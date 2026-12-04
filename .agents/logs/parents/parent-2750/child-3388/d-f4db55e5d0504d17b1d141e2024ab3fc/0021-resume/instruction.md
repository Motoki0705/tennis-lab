## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T143108Z_ec7f76f8972d_eval-3388-production-m4-nonthinking",
      "name": "eval-3388-production-m4-nonthinking",
      "state": "failed",
      "exit_code": 255,
      "duration_seconds": 3511.773,
      "log": "[local path]",
      "log_excerpt": "experiment_head=59ed52700eb2df1494759a522c6aa11ba04462ec raw_review_lsf_job=3483\nNVIDIA A100 80GB PCIe, 10 MiB, 0 %\n      2 PSUSP\nsubmitting model=M4 mode=nonthinking engine=vllm batch=4\nmodel=M4 run_id=20261203T143109Z-4cee lsf_job=3484\nTimeout, server isc-iasrv.isc.meiji.ac.jp not responding."
    }
  ]
}
