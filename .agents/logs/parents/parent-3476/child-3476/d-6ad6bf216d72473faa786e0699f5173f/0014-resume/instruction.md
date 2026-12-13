## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T144059Z_9a67e8df2501_i3476-tensorrt-stage-local-bundles",
      "name": "i3476-tensorrt-stage-local-bundles",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 54.04,
      "log": "[local path]",
      "log_excerpt": "Verified staged rfdetr-l: 9c0f0f9f4fa6283b15d992be5c1951667b07eef60c07590e1b3e64040db14f9a\nVerified staged rtmpose-x: 059badc885cc01b23c7c465fc24d805f9b67df9f81d742bca129cbdc21921015\nVerified staged hmr2: 41c63f841352ec56407079fc9112e9beb8ca1326f095ea90c337336458852214\nVerified staged clip: f37dceb842351e53cd6b8eba314e11790a231a9aa2591b96d35166677d532a87\nVerified staged gvhmr: 3ae3d7bfc17a60c148093019ded21c128ce4ad4d884279c506ab2a669b221e6f\nPublished 5 bundle directories at [local path]"
    },
    {
      "job_id": "20261212T144542Z_27c1b8955384_i3476-tensorrt-evidence-prepush",
      "name": "i3476-tensorrt-evidence-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 284.914,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 76%]\n..................                                                       [ 81%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 81%]\ntests/e2e/development/test_precommit.py ...                              [ 82%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 89%]\n.......                                                                  [ 91%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 370 passed in 279.63s (0:04:39) ========================\nPre-push pytest exited 0 in 284.62s"
    }
  ]
}
