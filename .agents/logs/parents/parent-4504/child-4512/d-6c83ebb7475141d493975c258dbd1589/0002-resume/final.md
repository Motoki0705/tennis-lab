`8dbda85e5` で、試合詳細専用の項目を一覧にも期待していたテストを修正しました。対象テストと pre-commit は合格しました。アプリ本体の変更はありません。

前のコミットでは規約テスト275件とブラウザ44件が合格しました。スマートフォン専用4件は PC でスキップされています。

**修正後の Web 全137件と規約テストを独立ジョブで再実行中です。** 結果確認後に push と ready PR 作成へ進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T180405Z_f280bb1ed6a5_p4512-summary-prepush","20261212T180406Z_8c06107a2440_p4512-summary-web"]},"pr":null,"head":"8dbda85e5259e5b93adfbd44619497f5f35e1bf9","verification":[{"status":"passed","summary":"8dbda85e5で一覧と詳細の期待値を修正。失敗していたPostgreSQL結合テストが単独で合格し、pre-commitのRuffとmypyも合格"},{"status":"passed","summary":"6d8867c6dでブラウザ44件合格、スマートフォン専用4件はPCでスキップ。以降の変更はPythonテストのみ"},{"status":"passed","summary":"6d8867c6dの規約テスト275件合格、293.92秒。更新したHEADで再実行中"}]}