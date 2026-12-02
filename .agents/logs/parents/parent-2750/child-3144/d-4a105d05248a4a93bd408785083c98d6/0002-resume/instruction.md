## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T102006Z_d4daa605ce59_i3144-web-windows",
      "name": "i3144-web-windows",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 4718.797,
      "log": "[local path]",
      "log_excerpt": "test 27/37 windows=14\ntest 28/37 windows=0\ntest 29/37 windows=10\ntest 30/37 windows=17\ntest 31/37 windows=14\ntest 32/37 windows=15\ntest 33/37 windows=13\ntest 34/37 windows=14\ntest 35/37 windows=18\ntest 36/37 windows=10\ntest 37/37 windows=15\n863c726493185e4ce4145a50bc4599830f06390e4d943b25451b35ff9d2d1323  outputs/event_vlm/sft-v1/web-windows/manifest.json"
    },
    {
      "job_id": "20261202T104330Z_8794bbb4f846_i3144-event-vlm-regression",
      "name": "i3144-event-vlm-regression",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 71.596,
      "log": "[local path]",
      "log_excerpt": "E   ModuleNotFoundError: No module named 'pypdf'\n___ ERROR collecting tests/integration/tasks/event_vlm/test_domain_corpus.py ___\nImportError while importing test module './tests/integration/tasks/event_vlm/test_domain_corpus.py'.\nTraceback:\nE   ModuleNotFoundError: No module named 'pyarrow'\nERROR tests/unit/tasks/event_vlm/domain_corpus/test_curation_input.py\nERROR tests/unit/tasks/event_vlm/domain_corpus/test_curation_integrity.py\nERROR tests/unit/tasks/event_vlm/domain_corpus/test_curation_release.py\nERROR tests/unit/tasks/event_vlm/domain_corpus/test_dedup.py\nERROR tests/integration/tasks/event_vlm/test_domain_corpus.py\n!!!!!!!!!!!!!!!!!!! Interrupted: 5 errors during collection !!!!!!!!!!!!!!!!!!!!\n====================== 12 deselected, 5 errors in 11.04s ======================="
    },
    {
      "job_id": "20261202T104330Z_7d1ad1231ebb_i3144-reproduce-vfr-clip",
      "name": "i3144-reproduce-vfr-clip",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1161.732,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise ValueError(f\"Requested Web clip has no windows: {clip_id}\")\nValueError: Requested Web clip has no windows: 0rEajKxTiwI__0e222f9caa2fb492__f000002915-000003694"
    }
  ]
}
