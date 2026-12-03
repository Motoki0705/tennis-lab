## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T215034Z_e6c5c92a5a8e_i3113-release-tracking-and-audit",
      "name": "i3113-release-tracking-and-audit",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 7293.422,
      "log": "[local path]",
      "log_excerpt": "{\"clips\": 69, \"manifest_sha256\": \"c3c6d8006e3fd178557e0216ef0b54f381b33bdc118bcaee2ee0a471fa5537f5\", \"pilot\": false, \"sha256sums_sha256\": \"7844999d7546bbe5f15fe6989d71de5360b7b662469562d8fa346999812c7ef4\", \"status\": \"built\"}\n{\"clips\": 69, \"manifest_sha256\": \"c3c6d8006e3fd178557e0216ef0b54f381b33bdc118bcaee2ee0a471fa5537f5\", \"pilot\": false, \"sha256sums_sha256\": \"7844999d7546bbe5f15fe6989d71de5360b7b662469562d8fa346999812c7ef4\", \"status\": \"verified\"}\n25d08779f41e5520a957d0\", \"events\": 620, \"files\": 14959, \"manifest_sha256\": \"c3c6d8006e3fd178557e0216ef0b54f381b33bdc118bcaee2ee0a471fa5537f5\", \"pilot\": false, \"reused_t2_body_caches\": 69, \"sha256sums_sha256\": \"7844999d7546bbe5f15fe6989d71de5360b7b662469562d8fa346999812c7ef4\", \"status\": \"verified\", \"tracking_arrays\": 1242, \"tracking_matches_auto_link_inputs\": 69, \"tracking_matches_reviewed_gt\": 69}\nAudited 69 clips and wrote 4 comparison videos"
    },
    {
      "job_id": "20261201T215043Z_e878379b75f3_i3113-prepush-tracking-and-audit",
      "name": "i3113-prepush-tracking-and-audit",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 228.541,
      "log": "[local path]",
      "log_excerpt": "tests/unit/utils/configuration/test_audit.py ......                      [ 61%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 286 passed in 224.07s (0:03:44) ========================\nPre-push pytest exited 0 in 228.37s"
    }
  ]
}
