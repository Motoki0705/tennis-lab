## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T131248Z_6831ffc3ffeb_issue-3754-regression",
      "name": "issue-3754-regression",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 172.363,
      "log": "[local path]",
      "log_excerpt": "ERROR tests/unit/tasks/event_vlm/domain_corpus/test_curation_release.py - Imp...\nERROR tests/unit/tasks/event_vlm/domain_corpus/test_dedup.py - ImportError wh...\nERROR tests/unit/tasks/event_vlm/domain_corpus/test_supply_inventory.py - Imp...\nERROR tests/unit/tasks/event_vlm/domain_corpus/test_wide_audit.py - ImportErr...\nERROR tests/unit/tasks/event_vlm/domain_corpus/test_wide_extract_screen.py - ...\nERROR tests/unit/tasks/event_vlm/domain_corpus/test_wide_pilot.py - ImportErr...\nERROR tests/unit/tasks/event_vlm/domain_corpus/test_wide_review.py - ImportEr...\nERROR tests/unit/tasks/event_vlm/domain_corpus/test_wide_supply.py - ImportEr...\nERROR tests/unit/tasks/event_vlm/domain_corpus/test_wide_wikipedia.py - Impor...\nERROR tests/integration/tasks/event_vlm/test_domain_corpus.py - ImportError w...\nERROR tests/integration/tasks/event_vlm/test_wide_approval.py - ImportError w...\n= 1 failed, 1100 passed, 25 skipped, 9 warnings, 13 errors in 160.55s (0:02:40) ="
    },
    {
      "job_id": "20261207T131248Z_159878b0502f_issue-3754-prepush",
      "name": "issue-3754-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 267.325,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 289 passed in 261.67s (0:04:21) ========================\nPre-push pytest exited 0 in 267.13s"
    }
  ]
}
