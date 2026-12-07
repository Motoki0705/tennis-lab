## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T110314Z_6b2e56e39df9_issue-3718-review-audits",
      "name": "issue-3718-review-audits",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 246.266,
      "log": "[local path]",
      "log_excerpt": "sha256=6b74f195ccc488d6347753b8551ed3814bb99f655388d7f10a12166a0a93b3a4\n{\"held\": 1172, \"path_predictions\": {\"point_winner\": 22, \"point_winner_pair\": 21, \"score_after\": 27, \"score_before\": 26, \"serve_number\": 3}, \"sampled_clips\": 9, \"sampled_frames\": 36, \"scene_clips\": 69, \"scenes\": 1174, \"wrong_confirmed\": 2}\nscenes_sha256=12f433eb0d549f6de83317973c0dc8334f117c61e61b7ff39a50e70e977675db\nsha256=76a14234bbadf76ffe28611c3f87d0c7681eac5edb73f49a7d5be15733bc198e\n76a14234bbadf76ffe28611c3f87d0c7681eac5edb73f49a7d5be15733bc198e  ./outputs/issue-3718/review-fixes/auto-audit.json\n12f433eb0d549f6de83317973c0dc8334f117c61e61b7ff39a50e70e977675db  ./outputs/issue-3718/review-fixes/auto-scenes.json\nsha256=76a14234bbadf76ffe28611c3f87d0c7681eac5edb73f49a7d5be15733bc198e\n76a14234bbadf76ffe28611c3f87d0c7681eac5edb73f49a7d5be15733bc198e  ./outputs/issue-3718/review-fixes/repeat/auto-audit.json\nsha256=338a3d3a35df69ce6bce17355f17d8096da9efdfc366a09b38a5ed360c5fd6ed\n{\"held\": 2336, \"path_predictions\": {\"point_server_team\": 1, \"point_winner\": 27, \"score_after\": 41, \"score_before\": 40}, \"sampled_clips\": 9, \"sampled_frames\": 36, \"scene_clips\": 69, \"scenes\": 2342, \"wrong_confirmed\": 6}\nreviewed_sequence scene keys and shared SceneResult context unchanged\nauto scene keys and shared SceneResult context unchanged"
    },
    {
      "job_id": "20261207T110325Z_8885e1cee058_issue-3718-review-parity",
      "name": "issue-3718-review-parity",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 238.166,
      "log": "[local path]",
      "log_excerpt": "3304\n5fe35e8d9be5cc1a55828557deef8e44f4cacea0f7e065c0acc3775a74521a41  ./outputs/issue-3718/review-fixes/annotated_sequence.after.json\n3344\n8c44713d683dfb3bf5858817f51c871e58f1d80f05e813d45486159d8fbece96  ./outputs/issue-3718/review-fixes/auto.after.json\n{\n  \"manifest_sha256\": null,\n  \"split_counts\": {\n    \"train\": 1574,\n    \"val\": 419\n  },\n  \"total_records\": 1993\n}"
    },
    {
      "job_id": "20261207T110325Z_04348234ce86_issue-3718-review-regression",
      "name": "issue-3718-review-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 164.125,
      "log": "[local path]",
      "log_excerpt": "........................................................................ [ 17%]\n........................................................................ [ 25%]\n........................................................................ [ 34%]\n........................................................................ [ 42%]\n........................................................................ [ 51%]\n........................................................................ [ 59%]\n........................................................................ [ 68%]\n........................................................................ [ 76%]\n........................................................................ [ 85%]\n........................................................................ [ 93%]\n....................................................                     [100%]\n================= 844 passed, 9 warnings in 159.22s (0:02:39) =================="
    },
    {
      "job_id": "20261207T110325Z_b9a6549c1543_issue-3718-review-prepush",
      "name": "issue-3718-review-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 275.899,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 289 passed in 270.06s (0:04:30) ========================\nPre-push pytest exited 0 in 275.70s"
    }
  ]
}
