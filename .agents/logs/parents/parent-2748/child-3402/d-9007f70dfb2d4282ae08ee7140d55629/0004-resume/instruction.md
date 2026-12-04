## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T101448Z_b8f73117cf42_c22-development-overlap",
      "name": "c22-development-overlap",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 132.554,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n  File \"./outputs/error-propagation/repro.cPcYC5z5/knowledge/runs/run-meiji-v6-error-propagation/replay.py\", line 589, in <module>\n  File \"./outputs/error-propagation/repro.cPcYC5z5/knowledge/runs/run-meiji-v6-error-propagation/replay.py\", line 566, in main\n  File \"[local path]", line 88, in verify\n    raise ValueError(f\"C17 B parity failed: {case.label} {field} {where}\")\nValueError: C17 B parity failed: B1-5-s42 indexes observed.shot.count.0b35d477c20962b181d42e3f8c12d768f1a946744dcdaf1914b5162a8a65d45b.value.confirmation_evidence.stream_coverage.event_stream_ids"
    }
  ]
}
