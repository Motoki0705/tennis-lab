[PR #4804](https://github.com/Motoki0705/tennis-lab/pull/4804) の初回 CI で、保留理由の表示に関するデモ試験が PC・スマホともに失敗しました。表示を修正した `921084352` をローカルにコミットし、関連単体試験3件に合格しました。現在、再検証と push 前検査の結果待ちです。

全体 CI では担当外の Event VLM、親セッション運用、analytics の PostgreSQL 試験なども失敗しています。Web 関連の Python 試験に失敗はありません。担当外の変更は行っていません。

再開後に修正版を push し、Tennis Web の CI を再実行します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261219T170929Z_d50113a698ba_tl4781-prepush-r2","20261219T170929Z_9959cfd66109_tl4781-reviewed-r2"]},"pr":4804,"head":"2e5da2b892e1f8bd50c8dfece20e165d4f3c27c5","verification":[{"status":"failed","summary":"初回Tennis Web CIで理由文の完全一致がPC・スマホの各1件失敗。全体CIはEvent VLMの依存・親運用・analytics CLIなど担当外でも失敗"},{"status":"passed","summary":"修正版9210843525c0f2c35d69559db867bbbdbe29e5bcの関連単体試験3件合格。未push"},{"status":"not_run","summary":"修正版のデモ試験、実データ両モード、prepushの独立ジョブ結果待ち。合格後に同じPRへpushしTennis Web CIを再実行する"}]}