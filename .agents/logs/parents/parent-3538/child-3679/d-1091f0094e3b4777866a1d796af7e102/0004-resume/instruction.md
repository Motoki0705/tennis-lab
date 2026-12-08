## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261206T083201Z_4de5ffb1137b_3679-r1-api-final",
      "name": "3679-r1-api-final",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 412.736,
      "log": "[local path]",
      "log_excerpt": "pc zones: 70 strip marks from 4.10422% to 78.5295%\nsp strokes: loaded in 247 ms\nsp strokes: 233 strip marks from 4.10422% to 94.6106%\nsp zones: loaded in 221 ms\nsp zones: 70 strip marks from 4.10422% to 78.5295%\n  ✓  12 tests/browser-auth/shot-screens.spec.ts:37:1 › the shot screens show the match's stored shot analysis, or say it has none (24.8s)\n[WebServer] INFO:     Shutting down\n[WebServer] INFO:     Waiting for application shutdown.\n[WebServer] INFO:     Application shutdown complete.\n[WebServer] INFO:     Finished server process [1608741]\n\n  12 passed (5.3m)"
    },
    {
      "job_id": "20261206T083335Z_6fdb74d9c12d_3679-r1-prepush",
      "name": "3679-r1-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 278.133,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 289 passed in 272.50s (0:04:32) ========================\nPre-push pytest exited 0 in 277.94s"
    }
  ]
}
