## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T065020Z_44aa0fd15710_issue3927-compare-all-scenes",
      "name": "issue3927-compare-all-scenes",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 238.317,
      "log": "[local path]",
      "log_excerpt": "59/69 match_001/clip_058\n60/69 match_001/clip_059\n61/69 match_001/clip_060\n62/69 match_001/clip_061\n63/69 match_001/clip_062\n64/69 match_001/clip_063\n65/69 match_001/clip_064\n66/69 match_001/clip_065\n67/69 match_001/clip_066\n68/69 match_001/clip_067\n69/69 match_001/clip_068\nAll 69 clips match: {'ball_m': 69, 'ball_valid': 69, 'players': 69, 'root_valid': 69, 'smpl_valid': 69, 'track_ids': 69, 'fps': 69, 'event_labels': 69, 'coverage': 69}"
    },
    {
      "job_id": "20261208T064912Z_942972b7f697_issue3927-main-prepush",
      "name": "issue3927-main-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 348.149,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 57%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 59%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 68%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 87%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 272 passed in 340.63s (0:05:40) ========================\nPre-push pytest exited 0 in 347.64s"
    }
  ]
}
