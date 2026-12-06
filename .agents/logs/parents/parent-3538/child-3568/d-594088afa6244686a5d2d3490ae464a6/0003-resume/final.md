ポイント一覧と詳細を同じ試合詳細レスポンスから描画する修正をpushし、検証結果を追記しました。新しいHEADでCIが起動しています。 [PR #3671](https://github.com/Motoki0705/tennis-lab/pull/3671)

V6では、試合詳細の取得1回で一覧と詳細の得点側が一致しました。署名付き映像の直接再生、未ログインでの発行拒否、同意撤回後の再発行・配信の拒否も確認しました。Python 4件、frontend単体158件、Playwright 4件、lint・型検査・両構成のビルド、規約テスト358件が通過しました。追加のmypy検査では修正前と同じ既存の指摘3件が出ました。

`main` との統合には、`package.json` のテストコマンドの競合解消と、サーブ分析のデータ取得を新しいAPIクライアントに接続する対応が残っています。 [PR #3669](https://github.com/Motoki0705/tennis-lab/pull/3669)

ブランチ `codex/parent-3538-issue-3568-primary`  
HEAD `401093a658cf7313e6fd94d8567106c1accad5b6`

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}