## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T134721Z_ab0adac6494c_i3144-sft-prepush-contract",
      "name": "i3144-sft-prepush-contract",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 443.287,
      "log": "[local path]",
      "log_excerpt": "tests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 293 passed in 366.19s (0:06:06) ========================\nPre-push pytest exited 0 in 372.28s\ning_digests\": 4, \"meiji_source_spans\": 276, \"meiji_window_files_verified\": 4392, \"schema\": \"event_vlm.sft_isolation.v1\", \"sha256sums_sha256\": \"2850abc11e235ddbd160ae0054e9409b009c4828014800aa970b928e4aac64f8\", \"source_or_split_collisions\": 0, \"train_teachers\": 22, \"unique_clip_or_window_digests\": 8422, \"web_recording_digests\": 57, \"web_youtube_videos_by_split\": {\"test\": 8, \"train\": 39, \"val\": 10}}"
    }
  ]
}
