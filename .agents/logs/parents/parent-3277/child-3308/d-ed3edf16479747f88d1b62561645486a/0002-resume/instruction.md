## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T045351Z_cb2baa5f08f1_e010-validation",
      "name": "e010-validation",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1204.113,
      "log": "[local path]",
      "log_excerpt": "[S1 replay] cwd=[local path] --body-models [local path] --placement-overrides [local path] --output [local path] \n[S1 score] cwd=[local path] --candidate [local path] --output [local path] \n[S2 replay] cwd=[local path] --body-models [local path] --placement-overrides [local path] --output [local path] \n[S2 score] cwd=[local path] --candidate [local path] --output [local path] \n[S3 replay] cwd=[local path] --body-models [local path] --placement-overrides [local path] --output [local path] \n[S3 score] cwd=[local path] --candidate [local path] --output [local path] "
    }
  ]
}
