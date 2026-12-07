#3790 の変更を実装し、正式レビューに進められる状態で提出しました。 [PR #3795](https://github.com/Motoki0705/tennis-lab/pull/3795)

親が標準の流れで読む文書を5本・302行から1本・36行に減らし、親とワーカーの責務を冒頭に置きました。操作と入力はCLIの応答とヘルプで確認できます。旧参照5本を削除し、関連文書と共有memoryを更新しました。

隔離試験では、2回目の代理人が要点1枚を読み、模擬の子1件を委任からマージ後の受入・担当終了まで進めました。初回は試験用ツールの承認設定で止まり、設定を直して再実施しました。実環境での通し確認は親Issue #3700 に残ります。

最終HEAD `8ba928359b8d4b1d8f709467d9dfd3460bc36917` で、push前の規約テスト276件、スキル更新通知のテスト11件、Ruff・mypy、共有memoryの検査が通りました。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3795,"head":"8ba928359b8d4b1d8f709467d9dfd3460bc36917","verification":[{"status":"passed","summary":"最終HEADのpush前規約テスト276件に合格。pytest 98.26秒、入口101.67秒。"},{"status":"passed","summary":"スキル更新通知11件、Ruff・mypy、共有memoryの検査に合格。"},{"status":"passed","summary":"隔離試験の2回目で子1件のマージ後確認、全体受入、担当終了を照合。追加文書の読取0件。"}]}