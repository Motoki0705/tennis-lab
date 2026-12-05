# Tennis Web

招待した選手が、試合の流れ・強みと課題・配球・各ポイントの映像をブラウザでふり返るためのWebアプリ。親Issue: #3538。

| ディレクトリ | 責務 | 状態 |
|---|---|---|
| [frontend/](frontend/README.md) | Next.js（App Router）の選手向けUI。Vercelに公開する | プロトタイプ（デモデータ） |
| `backend/` | FastAPIのAPI。`src/tennis_scene/analytics` を読み取り専用で再利用し、統計は再計算しない | 未着手 |
| [deployment/](deployment/README.md) | Vercel・ローカルAPI・トンネル・認証の設定と手順 | Vercelのプロトタイプ設定のみ |
| `tests/` | API結合・E2E・認可境界・表示の検証 | 未着手 |

## 接続の構成

ブラウザ → Next.jsサーバー（Vercel）→ 認証付きHTTPSトンネル → ローカルPCのFastAPI → PostgreSQL・ローカルストレージ。
トンネルの秘密とDB接続情報はブラウザに渡さない。動画などの大きなファイルは、Vercelを経由せず短期の署名付きURLで配信する予定。

## データ契約

frontendとbackendの間の型は [frontend/src/lib/contract/types.ts](frontend/src/lib/contract/types.ts)（`tennis-web.v0`）。backendを作るときにOpenAPIを正本にし、TypeScriptの型はそこから生成する。
統計は「確定」「参考」「範囲」「出せません」の4種を区別し、欠測をゼロや仮の値で埋めない。
