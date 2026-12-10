## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T160750Z_9cae1b780a54_i4068-e-only-storage-recheck",
      "name": "i4068-e-only-storage-recheck",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 298.109,
      "log": "[local path]",
      "log_excerpt": "{\"unit\": \"ckpt/event-vlm-m2-base-v1\", \"files\": 11, \"bytes\": 9342816694, \"sha256_tree\": \"18e40d73eb4076bbf0f6719c33706102df9222d40a866ca1a47d0b07fc815455\", \"audit_time\": \"2026-12-09T15:10:58.218744+00:00\", \"audit_event\": \"verified\", \"both_sides\": false}\n{\"unit\": \"ckpt/event-vlm-m2-a1-e03-v1\", \"files\": 12, \"bytes\": 9231470565, \"sha256_tree\": \"367bad3ddb38b98236eb6d7ae7a6ea6a21dfda0edaf523d53b4b3a60bcbc574a\", \"audit_time\": \"2026-12-09T15:50:54.169382+00:00\", \"audit_event\": \"verified\", \"both_sides\": false}\n{\"unit\": \"ckpt/event-vlm-m2-mixed-e01-v1\", \"files\": 13, \"bytes\": 9231470785, \"sha256_tree\": \"6e43c0bf3cca50f6b7e3a58d824939426e7576fab93d3cd33ffd39f16d2b361a\", \"audit_time\": \"2026-12-09T15:54:11.099124+00:00\", \"audit_event\": \"verified\", \"both_sides\": false}\n{\"unit\": \"ckpt/event-vlm-m2-grpo-runa-e01-v1\", \"files\": 15, \"bytes\": 9491279367, \"sha256_tree\": \"556df3f5d65583f43764a0e610296f560070650af9041fd10e86bd437ac61c01\", \"audit_time\": \"2026-12-09T15:58:53.273413+00:00\", \"audit_event\": \"verified\", \"both_sides\": false}"
    },
    {
      "job_id": "20261209T161020Z_5904ebc1de68_i4068-e-only-tests-prepush-and-push",
      "name": "i4068-e-only-tests-prepush-and-push",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 356.539,
      "log": "[local path]",
      "log_excerpt": "tests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 278 passed in 239.37s (0:03:59) ========================\nPre-push pytest exited 0 in 244.06s\nTo github.com:Motoki0705/tennis-lab.git\n   92bf57612..78fa29ad2  78fa29ad2864cf093a4abd0f2a38d0e9ea910fea -> codex/parent-3911-issue-4068-primary"
    }
  ]
}
