両モードの train・val baseline を2回測り、RSS と計時を除いた採点出力の SHA-256 が一致しました。終端条件ありでは train の M1 が28/47から30/47に増え、M2〜M4 は同じでした。対照と B5 は誤確定0で、58点の正解が1本の経路につながりました。E4 では誤確定と経路の欠落が出ました。test の採点は実施していません。[baseline の記録](https://github.com/Motoki0705/tennis-lab/blob/12d0555a8d5ba5331f6a9d0330149078a5346954/knowledge/research/match-sequence-confirmation/baseline.md)

関連 pytest 95件、PostgreSQL 17 の25件、Knowledge の規約検査が通りました。確認画面と参照の生成資料は Markdown に収録し、元のバイト列に復元して v2 を再生成できることを確認しました。

ローカル HEAD `12d0555a8d5ba5331f6a9d0330149078a5346954` の push 前規約テストを開始しました。成功を確認してから push し、PR を ready にします。[Draft PR #3502](https://github.com/Motoki0705/tennis-lab/pull/3502)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T182313Z_bc788103b2a5_issue3494-prepush-final"]}}