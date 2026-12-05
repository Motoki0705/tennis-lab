## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T111847Z_1b7f12112afc_m5-3478-tool-off-64",
      "name": "m5-3478-tool-off-64",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1267.176,
      "log": "[local path]",
      "log_excerpt": "2026-12-04T11:20:21Z monitoring LSF job 3536 from PSUSP\nexternal(3536, \"m5EvaluationTerminal\") || ended(3536): Wait condition satisfied\nended(3536): Wait condition satisfied\nraw.jsonl: OK\nmetrics.json: OK\nrun.json: OK\nrun_request.json: OK\nd80b0\",\"dataset_sha256\":\"e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db\",\"candidate_order_sha256\":\"f17b0a5a5e89739035cfed11bd2520f738090f0509f2da425dbde02d2bea07ad\",\"generation\":{\"answer_format\":\"tool_call\",\"do_sample\":false,\"enable_thinking\":false,\"max_length\":8192,\"max_new_tokens\":1024,\"sampling\":null,\"seed\":null},\"batch_size\":8,\"max_num_batched_tokens\":16384,\"mtp_tokens\":null}\n},\"type\":\"function\"}],\"torch\":\"2.14.0+cu132\",\"transformers\":\"5.24.1\",\"trust_remote_code\":true,\"video_loader\":\"tennis_lab_presampled\",\"visible_cpus\":40,\"vllm\":\"0.1.dev26393+gf247de72b\",\"xgrammar\":\"0.2.9\"},\"model_load_seconds\":230.24948677502107,\"wall_seconds\":1078.9352763789939,\"samples_per_wall_second\":0.05931773795995427,\"generated_tokens_per_wall_second\":3.1039860066857323,\"peak_vram_mib\":79509}\n5c3263d3bee7b40d0e483fe73680281e0fabf9a4522f8943237141bb74da5516 raw.jsonl\n1393f338f799642bb6bbe2fee089043489b5964bf12a149a5a81a00455ffb3d7 metrics.json\n30b2908701b3f549e40a49b4f731555d4173b76875792c0d7531873b78ee3696 run_request.json"
    }
  ]
}
