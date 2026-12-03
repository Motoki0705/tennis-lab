## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T134337Z_d656ab4f638e_i3144-sft-prepush-cli",
      "name": "i3144-sft-prepush-cli",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 39.236,
      "log": "[local path]",
      "log_excerpt": "collected 243 items / 2 errors\n==================================== ERRORS ====================================\n________ ERROR collecting tests/unit/utils/configuration/test_audit.py _________\n    raise RuntimeError(f\"Path boundary field is not explicit: {symbol}\")\nE   RuntimeError: Path boundary field is not explicit: src.tasks.event_vlm.sft.__main__.PATH_BOUNDARY\n______ ERROR collecting tests/unit/utils/configuration/test_contracts.py _______\n    raise RuntimeError(f\"Path boundary field is not explicit: {symbol}\")\nE   RuntimeError: Path boundary field is not explicit: src.tasks.event_vlm.sft.__main__.PATH_BOUNDARY\nERROR tests/unit/utils/configuration/test_audit.py - RuntimeError: Path bound...\nERROR tests/unit/utils/configuration/test_contracts.py - RuntimeError: Path b...\n!!!!!!!!!!!!!!!!!!! Interrupted: 2 errors during collection !!!!!!!!!!!!!!!!!!!!\n============================== 2 errors in 33.82s =============================="
    }
  ]
}
