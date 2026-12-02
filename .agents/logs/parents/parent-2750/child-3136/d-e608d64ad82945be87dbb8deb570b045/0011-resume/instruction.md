## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T052157Z_e6c0dbc78bfa_i3136-round1-prepush",
      "name": "i3136-round1-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 4537.971,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 292 passed in 260.44s (0:04:20) ========================\nPre-push pytest exited 0 in 265.07s"
    },
    {
      "job_id": "20261202T052305Z_13c396007ac0_i3136-round1-offline",
      "name": "i3136-round1-offline",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3415.039,
      "log": "[local path]",
      "log_excerpt": "{\"clip_id\": \"5IGjCl99eEw__4f29fb3bdb17cf2c__f000016252-000017031\", \"split\": \"test\", \"checked_events\": 13, \"checked_video_frames\": 844}\n{\"clip_id\": \"5IGjCl99eEw__4f29fb3bdb17cf2c__f000022909-000023688\", \"split\": \"test\", \"checked_events\": 14, \"checked_video_frames\": 826}\n{\"clip_id\": \"0rEajKxTiwI__0e222f9caa2fb492__f000009523-000010302\", \"split\": \"train\", \"checked_events\": 15, \"checked_video_frames\": 672}\n{\"clip_id\": \"0rEajKxTiwI__0e222f9caa2fb492__f000016131-000016910\", \"split\": \"train\", \"checked_events\": 16, \"checked_video_frames\": 769}\n{\"clip_id\": \"0rEajKxTiwI__0e222f9caa2fb492__f000022739-000023518\", \"split\": \"train\", \"checked_events\": 17, \"checked_video_frames\": 714}\n{\"clip_id\": \"0rEajKxTiwI__0e222f9caa2fb492__f000029347-000030126\", \"split\": \"train\", \"checked_events\": 17, \"checked_video_frames\": 873}\n{\"clip_id\": \"4NhyMITa1ms__92a7d87a43d3ed85__f000002746-000003525\", \"split\": \"train\", \"checked_events\": 12, \"checked_video_frames\": 845}\n{\"clip_id\": \"4NhyMITa1ms__92a7d87a43d3ed85__f000009017-000009796\", \"split\": \"train\", \"checked_events\": 18, \"checked_video_frames\": 814}\n{\"clip_id\": \"4NhyMITa1ms__92a7d87a43d3ed85__f000021558-000022337\", \"split\": \"train\", \"checked_events\": 11, \"checked_video_frames\": 821}\n{\"clip_id\": \"4NhyMITa1ms__92a7d87a43d3ed85__f000027829-000028608\", \"split\": \"train\", \"checked_events\": 10, \"checked_video_frames\": 433}\n{\"clip_id\": \"Doil-Fy3EPU__a201aeae3500704b__f000023783-000024562\", \"split\": \"train\", \"checked_events\": 13, \"checked_video_frames\": 756}\n42407e72d8f3311c4f72f22529adf55ab\", \"report_sha256\": \"cffae8c44773894b88a6374a427cb3760c73c10f72c12497cb09c18c914e31be\", \"confirmed_clips\": 258, \"excluded_clips\": 776, \"irregular_clips_by_split\": {\"test\": 5, \"train\": 13}, \"verified_clips_by_split\": {\"test\": 3, \"train\": 9}, \"off_grid_events_by_split\": {\"test\": 38, \"train\": 129}, \"verified_video_frames\": 9233, \"evaluation_as_training_rejections\": 3}"
    }
  ]
}
