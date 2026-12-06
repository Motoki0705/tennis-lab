レビュー指摘3件を修正し、`main` を取り込んだ HEAD を既存ブランチへ push しました。サーブとポジショニングのサイドバー導線を統合し、位置ローダーを生成 OpenAPI クライアントへ移行しました。描画件数・欠測理由・品質と密度の注記は、閉じた状態から展開して確認できます。 [PR #3670](https://github.com/Motoki0705/tennis-lab/pull/3670)

- ブランチ `codex/parent-3538-issue-3666-primary`
- HEAD `5d25f9ea2ee8fab97c8cb96f76cc06adefc1c244`
- 単体174件、PC・SP の対象 Playwright 10件、lint、型検査、API・デモ両ビルド、pre-commit が成功しました。
- 規約テスト289件が成功しました（227.82秒）。検証結果と選択理由を PR 本文に追記しました。

実 V6 に接続したブラウザ検証は未実施です。新しい HEAD の PR CI は実行中です。 [Tennis Web CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47611059827)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}