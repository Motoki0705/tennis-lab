#3666 のポジショニング分析を実装し、`Closes #3666` を設定した ready PR を作成しました。 [PR #3670](https://github.com/Motoki0705/tennis-lab/pull/3670)

試合タブとサイドバーから、サーブ打点・打球打点・ポイント終了の位置分布とゾーン割合を得失点別に比較できます。WebGL が使えない端末では2Dで表示し、選んだ位置から対応するポイントを開けます。API とデモで共通の500行ページ結合を使い、世代や欠測内訳の不整合は画面にエラーを表示します。

- Branch `codex/parent-3538-issue-3666-primary`
- HEAD `05b168c46cee75a356f1fcf0020eceeffb1749e7`
- 単体テスト166件、PC・SP の対象 Playwright 8件、lint、typecheck、`build:demo`、pre-commit が成功しました。
- 規約テスト290件が成功しました。所要256.52秒で、短時間で終わるという見積もりを超えました。

実V6に接続したブラウザ検証は未実施です。Playwright 全件を含む PR CI は起動済みです。 [Tennis Web CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47601251557)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}