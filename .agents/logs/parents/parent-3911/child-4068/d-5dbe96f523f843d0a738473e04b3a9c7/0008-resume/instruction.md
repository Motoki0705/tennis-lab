## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T154706Z_90c29541d35a_i4068-republish-and-verify-mvp-E",
      "name": "i4068-republish-and-verify-mvp-E",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 706.561,
      "log": "[local path]",
      "log_excerpt": "[local path]"model_id\":\"m2-a1-e03\",\"format\":\"bf16\",\"sha256\":\"14571772bb204c49edf87986a19ddafbdf4b530bec1dc9e7db9a7ea83cc2dcf7\",\"model_path\":\"[local path]",\"adapter_path\":null}\n{\"model_id\":\"m2-a1-e03\",\"format\":\"lora\",\"sha256\":\"0cd5cc4271866bc3590dcc3532d0912198e0628ee911cd9ffc6c4d2e83988d65\",\"model_path\":\"[local path]",\"adapter_path\":\"[local path]"}\n{\"unit\":\"ckpt/event-vlm-m2-a1-e03-v1\",\"action\":\"indexed\",\"bytes\":9231470565,\"files\":12,\"sha256_tree\":\"367bad3ddb38b98236eb6d7ae7a6ea6a21dfda0edaf523d53b4b3a60bcbc574a\",\"atime_preserved\":true}\n{\"model_id\":\"m2-mixed-e01\",\"format\":\"bf16\",\"sha256\":\"4aa7d1ace631b8c09560e5f4c3ee0efc4ceedb5710967c7de1ec71c7b47ee913\",\"model_path\":\"[local path]",\"adapter_path\":null}\n{\"model_id\":\"m2-mixed-e01\",\"format\":\"lora\",\"sha256\":\"652ce7dec651293ed34bf88ea8799fccb23ddc5b55594238695ef3ebca27a547\",\"model_path\":\"[local path]",\"adapter_path\":\"[local path]"}\n{\"unit\":\"ckpt/event-vlm-m2-mixed-e01-v1\",\"action\":\"indexed\",\"bytes\":9231470785,\"files\":13,\"sha256_tree\":\"6e43c0bf3cca50f6b7e3a58d824939426e7576fab93d3cd33ffd39f16d2b361a\",\"atime_preserved\":true}\n{\"model_id\":\"m2-grpo-runA-e01\",\"format\":\"bf16\",\"sha256\":\"f02614460b6d882179924fbc9fd4e1639f48aec09ef924ac74b5a47b291fb7f0\",\"model_path\":\"[local path]",\"adapter_path\":null}\n{\"model_id\":\"m2-grpo-runA-e01\",\"format\":\"lora\",\"sha256\":\"9a57e2007a9ac9cef0a855c694c19d893e956b91c3d47ca08332ea28aea67ac5\",\"model_path\":\"[local path]",\"adapter_path\":\"[local path]"}\n{\"model_id\":\"m2-grpo-runA-e01\",\"format\":\"lora-training-base\",\"sha256\":\"584ce7e5f8ecc29a44775a02268f8149ce288a11d59689789c1a7c7507659024\",\"model_path\":\"[local path]",\"adapter_path\":\"[local path]"}\n{\"unit\":\"ckpt/event-vlm-m2-grpo-runa-e01-v1\",\"action\":\"indexed\",\"bytes\":9491279367,\"files\":15,\"sha256_tree\":\"556df3f5d65583f43764a0e610296f560070650af9041fd10e86bd437ac61c01\",\"atime_preserved\":true}"
    }
  ]
}
