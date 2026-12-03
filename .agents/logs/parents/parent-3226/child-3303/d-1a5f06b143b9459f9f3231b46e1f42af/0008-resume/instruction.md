## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T151824Z_ecbcda66a658_i3303-superlinear",
      "name": "i3303-superlinear",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3081.21,
      "log": "[local path]",
      "log_excerpt": "py-spy> Wrote raw flamegraph data to '[local path]'. Samples: 15318 Errors: 5\npy-spy> Wrote raw flamegraph data to '[local path]'. Samples: 5862 Errors: 80\npy-spy> Wrote raw flamegraph data to '[local path]'. Samples: 15086 Errors: 6\npy-spy> Wrote raw flamegraph data to '[local path]'. Samples: 15593 Errors: 3\npy-spy> Wrote raw flamegraph data to '[local path]'. Samples: 17194 Errors: 7\npy-spy> Wrote raw flamegraph data to '[local path]'. Samples: 16172 Errors: 6\npy-spy> Wrote raw flamegraph data to '[local path]'. Samples: 6601 Errors: 122\npy-spy> Wrote raw flamegraph data to '[local path]'. Samples: 15628 Errors: 7"
    }
  ]
}
