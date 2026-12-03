## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T011349Z_30509174995c_i3307-prepush",
      "name": "i3307-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 280.746,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 292 passed in 274.55s (0:04:34) ========================\nPre-push pytest exited 0 in 280.56s"
    },
    {
      "job_id": "20261203T011354Z_6dc2bc839798_i3307-final-v6",
      "name": "i3307-final-v6",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 328.935,
      "log": "[local path]",
      "log_excerpt": "score video_000/clip_024\nscore video_000/clip_029\nscore video_000/clip_032\nscore video_000/clip_033\nscore video_000/clip_045\nscore video_000/clip_047\nscore video_000/clip_063\n\nreal\t0m8.430s\nuser\t0m6.912s\nsys\t0m1.315s\nReference and replay checksums and validation scoring reproduce exactly at 6946b618dd541cf940fef669bebeb6f0b979d8a1"
    }
  ]
}
