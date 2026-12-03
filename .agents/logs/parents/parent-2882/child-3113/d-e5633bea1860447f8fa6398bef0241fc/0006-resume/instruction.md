## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T155424Z_6f0fd98378dd_i3113-v6-pilot-release",
      "name": "i3113-v6-pilot-release",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1257.532,
      "log": "[local path]",
      "log_excerpt": "{\"clips\": 3, \"manifest_sha256\": \"0d85a380bccf71b7df933153c25ae341aa0f2ec280e918cd8ed076f77fa61211\", \"pilot\": true, \"sha256sums_sha256\": \"8c50bc2a75a77a7d8285d212e953dce463f3276e9ccc7fb2c36b38169c1b798f\", \"status\": \"built\"}\n{\"clips\": 3, \"manifest_sha256\": \"0d85a380bccf71b7df933153c25ae341aa0f2ec280e918cd8ed076f77fa61211\", \"pilot\": true, \"sha256sums_sha256\": \"8c50bc2a75a77a7d8285d212e953dce463f3276e9ccc7fb2c36b38169c1b798f\", \"status\": \"verified\"}"
    }
  ]
}
