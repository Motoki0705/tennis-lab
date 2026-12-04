## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T023741Z_7e43abbc767b_i3445-split-prepush",
      "name": "i3445-split-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 246.434,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 59%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 61%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 286 passed in 241.55s (0:04:01) ========================\nPre-push pytest exited 0 in 246.24s"
    },
    {
      "job_id": "20261204T023900Z_b012829b6640_i3445-meiji-split",
      "name": "i3445-meiji-split",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2461.1,
      "log": "[local path]",
      "log_excerpt": "CPU LSF job 3495: RUN\ntokens\": 3828, \"phase\": \"train_cache_split\", \"receipt_sha256\": \"8ef0e3dd67f94c6e86b921e96f4e510425cde2ac226af0e2f01a359bd7e52aa7\", \"receipt_source\": \"drive\", \"state\": \"verified\", \"supervised_tokens\": 51765, \"text_bytes\": 279035288, \"tokens\": 8687200, \"vision_bytes\": 192182527080, \"vision_manifest_sha256\": \"b17a693b35a1acc2344238709201cbf51a9241faf852db9d38eaee58a7742789\", \"visual_tokens\": 7819900}"
    },
    {
      "job_id": "20261204T013111Z_89009c079cbf_i3445-meiji-flash20",
      "name": "i3445-meiji-flash20",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 5022.478,
      "log": "[local path]",
      "log_excerpt": "CPU LSF job 3490: RUN\n1-x86_64-linux-gnu.so\": \"8b8f82c3975bfb6e06db046b79df85e5ffe27da0938816f72a5ddda6edc17cc2\"}, \"lsf_job_id\": \"3490\", \"phase\": \"flash_attn_cpp20_build\", \"receipt_sha256\": \"304a228a7ecba7826b4c83080890323cbcda3e9ac8de7fe7d7d02e7a712a7900\", \"receipt_source\": \"drive\", \"requirements\": {\"flash-attn-requirements.txt\": \"8af340e6ff36918237f0b1aac374208167d2c96962c0b12edf609e9d37bf23a1\"}, \"state\": \"verified\"}"
    }
  ]
}
