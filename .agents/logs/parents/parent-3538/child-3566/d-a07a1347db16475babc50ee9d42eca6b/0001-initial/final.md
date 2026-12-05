#3566 の招待制認証を `codex/parent-3538-issue-3566-primary` の `e59fd0375cb45cb8f10916cb686039b4c237395d` にコミットしました。Google ログインと申請画面、承認・停止 CLI、Web 専用 Alembic、試合・ポイント・映像情報の認可を実装しました。

**親の判断待ちです。** 作業中に #3575 が `98f73924cf54e94f6712ba94e5d953912a181e81` に更新され、FastAPI・指標表示・関連テストなど7ファイルで競合を確認しました。新しい HEAD の取り込み指示をお願いします。prepush・push・ready PR 作成は取り込み後に行います。

- Python 31件、frontend 単体11件、起動時検査6件、デモのブラウザ検証12件が成功しました。型検査・lint・両モードのビルド・pre-commit も通過しました。
- Web スキーマの作成とロールバックで、analytics の revision `0009` と保存データが維持されることを確認しました。V6 開発 DB とテスト用セッションで、申請・承認・閲覧・停止・ログアウトまで確認しました。実 Google OAuth は資格情報の設定後に確認が必要です。
- ローカルと認証を有効にする Vercel Preview・Production には、Google の `AUTH_GOOGLE_ID`・`AUTH_GOOGLE_SECRET`、セッション用の `AUTH_SECRET`、接続先の `AUTH_URL`・`TENNIS_WEB_API_ORIGIN` を設定します。`TENNIS_WEB_API_SECRET` は対応する Next.js と FastAPI で共有し、DB 接続情報はローカル側に設定します。[設定・運用手順](https://github.com/Motoki0705/tennis-lab/blob/e59fd0375cb45cb8f10916cb686039b4c237395d/src/tennis_web/deployment/README.md)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}