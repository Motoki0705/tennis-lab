## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T003647Z_ff253dd1eae4_m5-3478-thinking-tool-val848",
      "name": "m5-3478-thinking-tool-val848",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 23053.223,
      "log": "[local path]",
      "log_excerpt": "JOBID STAT QUEUE JOB_NAME\n3569 PSUSP gpu tl-20261205T003655Z-2868\nended(3569): Wait condition satisfied\n3569 RUN gpu 20062 second(s) -\n{\"run_id\":\"20261205T003655Z-2868\",\"lsf_job_id\":\"3569\",\"state\":\"completed\",\"exit_code\":0,\"reason\":null,\"head\":\"fde2d8f327e1274875912fa8004b0b5ea0f213f0\",\"resume_of\":null,\"ended_at\":\"2026-12-05T07:00:50Z\",\"outputs\":{\"drive_path\":\"outputs/event_vlm/evaluate/a0-qwen4-val848/20261205T003655Z-2868\",\"last_saved_at\":\"2026-12-05T07:00:54Z\"}}\n2026-12-05T00:38:29Z monitoring LSF job 3569 from PSUSP\nexternal(3569, \"m5EvaluationTerminal\") || ended(3569): Wait condition satisfied\nraw.jsonl: OK\nmetrics.json: OK\nrun.json: OK\nrun_request.json: OK\n{\"count\":848,\"model_files_sha256\":\"2d0393a6fc9e3bedbbdcb7c7dc7c14759045bf836f56c21b765a5cd7b23d80b0\",\"candidate_order_sha256\":\"b2d2940791235d64e4c0a34e17cd78837c0a8d78514ce4fed5e3b6c9fc6874aa\",\"wall_seconds\":19973.256223495002,\"peak_vram_mib\":80345}"
    }
  ]
}
