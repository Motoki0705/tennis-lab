`continue_on_error=False` では、エラーを起こしたクリップの未実行ノードが `pending` のまま残り、もう一方は `blocked` になります。修正前のコードと失敗時の進捗ファイルで、この既存動作を確認しました。テストの期待値を直し、完成マーカーが公開されないことと、再開時に公開済みノードが再利用されることの検証を残しました。

現HEADは `334a5ae2947da69a44800f5bf840329a575d982e` です。変更はテストのみで、Ruff・mypyは通過しました。前HEADの規約試験286件は成功しており、現HEADの規約試験と対象3ケースを登録しました。準備済みの実データ入力はそのまま使えます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T072144Z_85eef9f2c89e_i3300-review-fail-fast-regression","20261203T072144Z_aba8312170dc_i3300-review-fail-fast-prepush"]}}