#3575 を含む `main` を取り込み、`codex/parent-3538-issue-3566-primary` の `e1002b19aa7c4375a75579b29c3d6d7363cc5f86` にコミットしました。失効済みの試合・ポイント・映像情報は、閲覧を許可した場合にだけ `409 metrics_stale` を返します。

Python 37件、フロントエンド単体12件、起動時検査6件、ブラウザ検証12件、型検査、lint、両モードのビルド、pre-commit が通りました。V6 開発 DB でテスト用セッションによる申請・承認・閲覧・停止・ログアウトを確認しました。実 Google OAuth は資格情報の設定後に確認します。

初回の prepush が検出した CLI の配置を修正し、`scripts.tennis_web.admin` に移しました。修正後の prepush が実行中です。成功後に push し、`main` 宛ての ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T102101Z_7442f08c5e1b_tennis-web-auth-prepush"]}}