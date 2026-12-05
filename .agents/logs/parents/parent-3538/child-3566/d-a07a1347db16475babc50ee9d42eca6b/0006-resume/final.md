管理 CLI を `src.tennis_web.backend.admin` に移し、テストの import と README の実行コマンドを更新しました。CI で失敗した逆向き import 検査を修正前に再現し、修正後は同検査と構成・配置の検査4件、CLI ヘルプ、pre-commit が通過しました。

修正コミットは `401027a0afaead80ee8804fcb0fcc7c5c5596eb5` です。この HEAD でテスト一式と prepush を起動しました。両方の成功を確認してから PR #3581 に push し、選択漏れの記録と検証結果を追記します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T113656Z_98ca7aece7be_tennis-web-admin-cli-verification","20261205T113656Z_005b74d171_tennis-web-admin-cli-prepush"]}}