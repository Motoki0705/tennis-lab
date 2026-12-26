# Tennis Web

招待した選手が、試合の流れ・強みと課題・配球・各ポイントの映像をブラウザでふり返るためのWebアプリ。親Issue: #3538。

| ディレクトリ | 責務 | 状態 |
|---|---|---|
| [frontend/](frontend/README.md) | Next.js（App Router）の選手向けUI。Vercelに公開する | 合成デモ、Google ログイン、アクセス申請、ローカル API 接続 |
| [site/](site/README.md) | 公開ホームページ。3D再構成の演出と、アプリへのリンク。静的出力 | localhostで確認（公開アドレス未定） |
| [backend/](backend/README.md) | FastAPIで保存済みの analytics データを読む | 招待制の認可付き API と承認用 CLI |
| [deployment/](deployment/README.md) | DB・API のローカル起動、[本番 API の運用](deployment/production.md)、Vercel 設定 | 試合の開発用 DB、ローカルでの招待と閲覧、公開サイトの API |
| `tests/` | 指標の写像、OpenAPI、PostgreSQL との API 結合、デモが写す分析規則の代表表 | [CI とローカル実行](../../tests/README.md#ci-とローカル実行) |

## 接続の構成

ブラウザ → Next.jsサーバー（Vercel）→ 認証付きHTTPSトンネル → ローカルPCのFastAPI → PostgreSQL・ローカルストレージ。
トンネルの秘密とDB接続情報はサーバーで管理します。ブラウザは短期の署名付きURLで映像を配信元から直接取得します。ローカルの起動と公開ドメイン取得後の設定は [デプロイメント README](deployment/README.md) を参照してください。

## データ契約

[OpenAPI](backend/openapi.json) が `tennis-web.v0` の正本です。Next.js サーバーは OpenAPI から生成した型で API を呼びます。表示と合成デモが使う型は [types.ts](frontend/src/lib/contract/types.ts) を、指標と座標の写像は [backend README](backend/README.md) を参照してください。
