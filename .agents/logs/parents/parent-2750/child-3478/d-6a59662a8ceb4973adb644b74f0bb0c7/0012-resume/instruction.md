## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T125841Z_84d0c4eed468_m5-3478-thinking-free-b4-read",
      "name": "m5-3478-thinking-free-b4-read",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1517.147,
      "log": "[local path]",
      "log_excerpt": "external(3544, \"m5EvaluationTerminal\") || ended(3544): Wait condition satisfied\nended(3544): Wait condition satisfied\n2026-12-04T13:23:58Z scheduler reports end of LSF job 3544 before the watchdog deadline\nraw.jsonl: OK\nmetrics.json: OK\nrun.json: OK\nrun_request.json: OK\n91727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db\",\"candidate_order_sha256\":\"f17b0a5a5e89739035cfed11bd2520f738090f0509f2da425dbde02d2bea07ad\",\"generation\":{\"answer_format\":\"free\",\"do_sample\":true,\"enable_thinking\":true,\"max_length\":69632,\"max_new_tokens\":65536,\"sampling\":{\"temperature\":1.0,\"top_k\":20,\"top_p\":0.95},\"seed\":0},\"batch_size\":4,\"max_num_batched_tokens\":4096,\"mtp_tokens\":1}\n\"Qwen4Tokenizer\",\"tokenizer_mode\":\"qwen4\",\"torch\":\"2.14.0+cu132\",\"transformers\":\"5.24.1\",\"trust_remote_code\":true,\"video_loader\":\"tennis_lab_presampled\",\"visible_cpus\":40,\"vllm\":\"0.1.dev26393+gf247de72b\"},\"model_load_seconds\":67.00864265102427,\"wall_seconds\":1333.0179599369876,\"samples_per_wall_second\":0.048011356128334015,\"generated_tokens_per_wall_second\":372.3723272441611,\"peak_vram_mib\":80125}\n1976a6666988cba0e3c05dd5afec1883b4eaa78091282263d53f36c546f14775 raw.jsonl\n09fbc0042487f167b079775b5f248d663883ef97e399992ebbd2833fca6cc09b metrics.json\n4f6aecfd34f1ace6d13e2812e9d145d98877b1b60916ee197d97e06b45be885a run_request.json"
    }
  ]
}
