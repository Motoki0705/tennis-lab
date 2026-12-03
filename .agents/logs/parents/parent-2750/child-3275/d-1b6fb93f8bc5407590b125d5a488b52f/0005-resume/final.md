規約テストで指摘された5つのCLI入口を `scripts.analysis.wide_domain_corpus` に移しました。新しい入口で、固定標本と既存の監査結果のSHA-256が事前登録と一致することを確認しました。関連pytestは115件通過（4.84秒）し、pre-commitも通過しました。

branch `codex/parent-2750-issue-3275-primary` のHEADは `128c04a427ba269d2baf0022ec4e815dff8db437` です。このHEADでpush前の規約テストと、保存済みデータからの母集団・判定資料の再生成を起動しました。pushとPR作成は両方の結果確認後です。

初回監査の受入済みtrain本文は0トークンで、10万トークンの目標は未達です。 [監査結果](https://github.com/Motoki0705/tennis-lab/blob/128c04a427ba269d2baf0022ec4e815dff8db437/knowledge/nodes/event_vlm/000006-run-i3275-wide-text-pilot.md)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T194113Z_42c7663da142_wide-pilot-prepush-cli","20261202T194113Z_158bc68af9ed_wide-pilot-cli-replay"]}}