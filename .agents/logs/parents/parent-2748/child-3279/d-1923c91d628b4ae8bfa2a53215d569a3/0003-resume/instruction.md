## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T004427Z_af3392be50e6_issue-3279-prepush-boundary",
      "name": "issue-3279-prepush-boundary",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1326.844,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 293 passed in 292.82s (0:04:52) ========================\nPre-push pytest exited 0 in 299.98s\nobserved-unknown 8bfb61f044b8b60eb2448fdc85c5a892a7368a63 69 clips and reproducible results\nobserved-c2 8bfb61f044b8b60eb2448fdc85c5a892a7368a63 69 clips and reproducible results\noracle_clip-c2 8bfb61f044b8b60eb2448fdc85c5a892a7368a63 69 clips and reproducible results"
    }
  ]
}
