## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261220T084402Z_e0be5c9b062e_i4854-submit-m2-71ad951fc",
      "name": "i4854-submit-m2-71ad951fc",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 72.011,
      "log": "[local path]",
      "log_excerpt": "epoch-02 6a470555735e888155b2ced5be0cd89fb7ae4190d33ba6cbd7be416023a5bd68 {'quarter/a1': 4871, 'quarter/db_qa': 5595} 68c8cba2640b0b9563977b51d00c6351cca55a336f14b746f88d292492ab149b\nepoch-03 613484e8e923c5280c3d2dfe55fdf4e9393d4c9b080983963d4f048295f7498d {'quarter/a1': 4871, 'quarter/db_qa': 5595} e6c6b957b118e1bbc28baccb12fc4be150b3b896ac2b4917a38cd5f6026da2a7\nVerified CPU prompt token counts and SHA-256 for every model, including all 317 IDs.\nPre-push tests for HEAD 71ad951fc06f76a3f0fb45652c91e6a6c3093956\nPre-push pytest exited 0 in 374.93s\nindex, name, memory.used [MiB], memory.total [MiB], utilization.gpu [%]\n0, NVIDIA A100 80GB PCIe, 74855 MiB, 81920 MiB, 86 %\nJOBID STAT QUEUE JOB_NAME\n4648 RUN gpu tl-20261220T074346Z-f3ee\n3187 PSUSP gpu reface-nodfd-20261119\n3273 PSUSP gpu reface-nodfd-eval98\n{\"run_id\": \"20261220T084404Z-3b70\", \"lsf_job_id\": \"4651\", \"drive_record\": \"operations/meiji-ia/rl-readiness-4854/20261220T084404Z-3b70\", \"record_synced_at\": \"2026-12-20T08:45:05Z\"}"
    }
  ]
}
