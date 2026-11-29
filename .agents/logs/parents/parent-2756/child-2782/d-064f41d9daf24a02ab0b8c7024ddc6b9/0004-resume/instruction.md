## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T010453Z_ca9e86e1e892_phase1-annotation-e2e",
      "name": "phase1-annotation-e2e",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 63.14,
      "log": "[local path]",
      "log_excerpt": "3.11.17 worktree Python pidfd verified\n============================= test session starts ==============================\nplatform linux -- Python 3.11.17, pytest-9.1.1, pluggy-1.6.0\nrootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncreated: 2/2 workers\n2 workers [2 items]\n\n..                                                                       [100%]\n--- generated xml file: [local path] ----\n========================= 2 passed in 60.30s (0:01:00) ========================="
    }
  ]
}
