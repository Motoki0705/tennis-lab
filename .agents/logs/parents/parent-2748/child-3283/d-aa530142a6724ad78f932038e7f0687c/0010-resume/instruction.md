## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T073537Z_2d003004947f_c17-major-prepush",
      "name": "c17-major-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 285.898,
      "log": "[local path]",
      "log_excerpt": "run agents-documentation ('knowledge/runs/run-meiji-v6-error-propagation-pilot/README.md' matches '**[local path]')\nrun public-documentation ('knowledge/nodes/tennis_scene/000184-run-meiji-v6-error-propagation-pilot.md' matches '*.md')"
    }
  ]
}
