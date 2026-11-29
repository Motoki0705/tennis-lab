## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T042538Z_e3660b11fc4c_spin2711-scene-resume",
      "name": "spin2711-scene-resume",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1376.653,
      "log": "[local path]",
      "log_excerpt": "[late-stage-failure] .venv/bin/python -B -m spin setup --no-hooks --cuda-home [local path] --cuda-arch 12.0\n[late-stage-failure] exit=1 log=[local path]"
    }
  ]
}
