## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T125154Z_43e11364c9d8_e2e-3095-dino-verification",
      "name": "e2e-3095-dino-verification",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1341.07,
      "log": "[local path]",
      "log_excerpt": "tests/unit/utils/models/loading/test_dinov3.py::test_require_dinov3_patch_tokens_rejects_contract_violations[outputs3-ValueError-shape] \n[gw0] [ 88%] PASSED tests/unit/utils/models/loading/test_dinov3.py::test_require_dinov3_patch_tokens_rejects_contract_violations[outputs3-ValueError-shape] \ntests/unit/utils/models/loading/test_dinov3.py::test_require_dinov3_patch_tokens_rejects_contract_violations[outputs4-ValueError-batch size] \n[gw0] [ 90%] PASSED tests/unit/utils/models/loading/test_dinov3.py::test_require_dinov3_patch_tokens_rejects_contract_violations[outputs4-ValueError-batch size] \ntests/unit/utils/models/loading/test_dinov3.py::test_require_dinov3_patch_tokens_rejects_contract_violations[outputs5-ValueError-token count] \n[gw0] [ 92%] PASSED tests/unit/utils/models/loading/test_dinov3.py::test_require_dinov3_patch_tokens_rejects_contract_violations[outputs5-ValueError-token count] \ntests/unit/utils/models/loading/test_dinov3.py::test_require_dinov3_patch_tokens_rejects_contract_violations[outputs6-ValueError-embedding width] \n[gw0] [ 94%] PASSED tests/unit/utils/models/loading/test_dinov3.py::test_require_dinov3_patch_tokens_rejects_contract_violations[outputs6-ValueError-embedding width] \ntests/unit/submodules/models/dino/test_extension.py::test_preflight_rejects_legacy_and_unrelated_errors[Undefined backend is not a valid device type-forward] \n[gw0] [ 98%] PASSED tests/unit/submodules/models/dino/test_extension.py::test_preflight_rejects_legacy_and_unrelated_errors[Undefined backend is not a valid device type-forward] \ntests/unit/submodules/models/dino/test_extension.py::test_preflight_rejects_legacy_and_unrelated_errors[Undefined backend is not a valid device type-backward] \n[gw0] [100%] PASSED tests/unit/submodules/models/dino/test_extension.py::test_preflight_rejects_legacy_and_unrelated_errors[Undefined backend is not a valid device type-backward] "
    }
  ]
}
