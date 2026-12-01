## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T142017Z_9ce25d42ac5c_i3113-prepush",
      "name": "i3113-prepush",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 34.432,
      "log": "[local path]",
      "log_excerpt": "collected 160 items / 2 errors\n==================================== ERRORS ====================================\n________ ERROR collecting tests/unit/utils/configuration/test_audit.py _________\n    raise RuntimeError(f\"Path boundary field is not explicit: {symbol}\")\nE   RuntimeError: Path boundary field is not explicit: src.tennis_scene.meiji_v6.__main__.PATH_BOUNDARY\n______ ERROR collecting tests/unit/utils/configuration/test_contracts.py _______\n    raise RuntimeError(f\"Path boundary field is not explicit: {symbol}\")\nE   RuntimeError: Path boundary field is not explicit: src.tennis_scene.meiji_v6.__main__.PATH_BOUNDARY\nERROR tests/unit/utils/configuration/test_audit.py - RuntimeError: Path bound...\nERROR tests/unit/utils/configuration/test_contracts.py - RuntimeError: Path b...\n!!!!!!!!!!!!!!!!!!! Interrupted: 2 errors during collection !!!!!!!!!!!!!!!!!!!!\n============================== 2 errors in 29.59s =============================="
    },
    {
      "job_id": "20261201T142017Z_43d73075cde9_i3113-v6-fixed-inputs",
      "name": "i3113-v6-fixed-inputs",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 162.549,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_058 fixed inputs verified\nvideo_000/clip_059 fixed inputs verified\nvideo_000/clip_060 fixed inputs verified\nvideo_000/clip_061 fixed inputs verified\nvideo_000/clip_062 fixed inputs verified\nvideo_000/clip_063 fixed inputs verified\nvideo_000/clip_064 fixed inputs verified\nvideo_000/clip_065 fixed inputs verified\nvideo_000/clip_066 fixed inputs verified\nvideo_000/clip_067 fixed inputs verified\nvideo_000/clip_068 fixed inputs verified\n{\"clips\": 69, \"receipt\": \"check-inputs.json\", \"seconds\": 155.02428120100012, \"status\": \"verified\"}"
    }
  ]
}
