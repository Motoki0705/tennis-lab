`origin/main` を取り込み、サーブ分析を生成OpenAPIクライアントの `readBackend` 経路に接続しました。`npm test` にはサーブ分析テストとOpenAPI生成型の照合を両方残しました。同じブランチにpushし、検証結果をPR本文に追記しました。 [PR #3671](https://github.com/Motoki0705/tennis-lab/pull/3671)

HEADは `c08531d98befa5d51fb9682b4b56bcc929a5f214` です。GitHub上でマージ競合の解消とCIの起動を確認しました。

- frontend単体テスト166件、起動時検査6件、lint、型検査、API・デモ両構成のビルドが成功しました。
- Playwrightはデモ6件と実V6の3件が成功しました。実V6ではサーブ分析、ポイント一覧と詳細の集計世代の一致、署名付き映像の直接再生、未ログイン時と同意撤回後のアクセス拒否を確認しました。
- pre-commitとprepushが成功しました。Ruffとmypyのフックは対象ファイルなしでスキップされ、規約テスト357件は223.74秒で完了しました。

公開ドメインでのトンネル稼働、Vercel Previewの実データ疎通、実Google OAuthログインは未確認です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}