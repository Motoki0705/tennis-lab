## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T180203Z_51aa5bec0c1e_i4067-lora-default-prepush-and-queue",
      "name": "i4067-lora-default-prepush-and-queue",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 244.093,
      "log": "[local path]",
      "log_excerpt": "\n======================= 278 passed in 230.50s (0:03:50) ========================\nPre-push pytest exited 0 in 234.97s\nTo github.com:Motoki0705/tennis-lab.git\n   cc0a1a886..b769713d6  b769713d65911d96d8ff3a9324df82387a9e28b3 -> codex/parent-3911-issue-4067-primary\n[history] retaining 12 inconsistent jobs; inspect with list --include-expired (history=inconsistent)\nqueued: 0-8203160436896825851_2026-12-09T18-06-03-103174148Z_2652077_i4067-m2-base-offline24.job\n[history] retaining 12 inconsistent jobs; inspect with list --include-expired (history=inconsistent)\nqueued: 0-8203160436417024117_2026-12-09T18-06-03-582975882Z_2652136_i4067-m2-a1-e03-offline24.job\n[history] retaining 12 inconsistent jobs; inspect with list --include-expired (history=inconsistent)\nqueued: 0-8203160435942039721_2026-12-09T18-06-04-057960278Z_2652235_i4067-m2-a1-e03-shared-lora64.job\nhttps://github.com/Motoki0705/tennis-lab/pull/4081"
    }
  ]
}
