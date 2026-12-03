親の決定を `DESIGN.md` に反映し、共通ランナーの `result.json` からCodexの実行回数、cache込み・除外の入力、出力、所要時間、知識ID当たりの費用を集計できるようにしました。硬式の規則資料は #3145 で決定します。

`codex/parent-2750-issue-3143-primary` のHEADは `dae2cb64db030b213a500bff91299948568fe46b` です。対象pytestは37件成功し、pre-commitのRuff・mypyと `uv lock --check` も通過しました。実Codexの記録から実行回数・所要時間・キャッシュ内訳を読み取れることも確認しました。

push前の規約テストは、直列実行に合わせて1 CPU枠で実行中です。結果を受け取り、成功を確認してからpushとready PR作成へ進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T170245Z_89106da23e36_corpus-prepush-serial"]}}