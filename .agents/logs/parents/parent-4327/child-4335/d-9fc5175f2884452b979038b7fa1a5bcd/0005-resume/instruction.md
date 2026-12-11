## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261211T092926Z_a4266dc3b311_issue4335-legacy-verify-and-smoke",
      "name": "issue4335-legacy-verify-and-smoke",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 799.864,
      "log": "[local path]",
      "log_excerpt": "failed\n\"history\": [{\"state\": \"submitted\", \"at\": \"2026-12-11T09:36:21Z\"}, {\"state\": \"preflight\", \"at\": \"2026-12-11T09:39:25Z\"}, {\"state\": \"running\", \"at\": \"2026-12-11T09:39:52Z\"}, {\"state\": \"finalizing\", \"at\": \"2026-12-11T09:42:39Z\"}, {\"state\": \"failed\", \"at\": \"2026-12-11T09:42:39Z\"}], \"outputs\": {\"drive_path\": \"outputs/event_vlm/eval/rl-readiness-4335-smoke/20261211T093621Z-3d99\", \"last_saved_at\": null}}\n    raise TypeError(\nTypeError: Object of type <class 'function'> is not serializableSet VLLM_ALLOW_INSECURE_SERIALIZATION=1 to allow fallback to pickle-based serialization."
    }
  ]
}
