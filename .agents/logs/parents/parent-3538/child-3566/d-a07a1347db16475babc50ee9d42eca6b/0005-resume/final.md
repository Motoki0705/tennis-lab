[PR #3581](https://github.com/Motoki0705/tennis-lab/pull/3581) に正式レビューの major 2件を修正して push しました。branch は `codex/parent-3538-issue-3566-primary`、HEAD は `bcfe0b9db5b5f5af39377284d53f4abac692f0dc` です。

ログアウトで該当セッションが、管理 CLI の停止で全セッションが失効します。失効済みセッションからの保護画面の取得、新規 API 署名リクエスト、発行済み API トークンの利用が拒否されることを確認しました。停止後の戻る・進むと、テスト設定で有効化した Chromium の bfcache 復元でも、承認確認中は試合画面が隠れたままでした。

Python 38件、frontend 単体12件、起動時検査6件、ブラウザ15件、型検査、lint、両モードのビルド、pre-commit、prepush 290件が成功しました。Web migration 前後で analytics revision `0009` を確認しました。実 Google OAuth は資格情報の設定後に確認します。

[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47512843048) と [Tennis Web CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47512843040) は起動済みです。完了確認は親に引き継ぎます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}