PR #3676 の major 4件を修正し、`codex/parent-3538-issue-3664-primary` の `d1a3f6aa4d72981ecef75e9a6d966b80891d070b` にコミットしました。結果が記録済みの観測サーブコースには従来の番号条件を適用し、推定着地や未記録の結果を採用するときは独立した番号を求めます。判定領域と競合は両方で確認します。

対象の Python 回帰、PostgreSQL API の再現テスト、デモ対照表、frontend 単体157件、lint、型検査、pre-commit は通過しました。新しい失点グラフの Playwright テストはデスクトップとモバイルで通過しました。

最終 HEAD の V6 再計測、Python 回帰一式、Playwright 一式、prepush の完了後に、結果を `final.md` と PR に記録して push します。[PR #3676](https://github.com/Motoki0705/tennis-lab/pull/3676)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261206T040002Z_ecb6fd5b9adb_issue-3664-r1-final-v6","20261206T040002Z_5b6eb67fa251_issue-3664-r1-final-python","20261206T035434Z_e71998bf17ba_issue-3664-r1-demo-e2e","20261206T040002Z_4427ea729582_issue-3664-r1-final-prepush"]}}