招待制の Google ログインと試合・ポイント・映像情報の認可を実装し、`main` 宛てに ready PR を作成しました。[PR #3581](https://github.com/Motoki0705/tennis-lab/pull/3581)

ブランチは `codex/parent-3538-issue-3566-primary`、HEAD は `e1002b19aa7c4375a75579b29c3d6d7363cc5f86` です。

- PostgreSQL で Web スキーマの作成・ロールバックと、analytics の revision `0009` の維持を確認しました。失効済みの試合も、閲覧を許可した相手にだけ `409 metrics_stale` を返します。
- Python 37件、フロントエンド単体12件、起動時検査6件、ブラウザ検証12件、型検査、lint、両モードのビルド、pre-commit、prepush 290件が通過しました。
- V6 開発 DB でテスト用セッションによる申請・承認・閲覧・停止を確認しました。実 Google OAuth は資格情報の設定後に確認します。[設定手順](https://github.com/Motoki0705/tennis-lab/blob/e1002b19aa7c4375a75579b29c3d6d7363cc5f86/src/tennis_web/deployment/README.md)

PR の CI は起動済みです。完了確認を親に引き継ぎます。[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47509359623) · [Tennis Web](https://github.com/Motoki0705/tennis-lab/actions/runs/47509359596)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}