正式レビューの major 5 件を修正し、`codex/parent-3538-issue-3565-primary` の HEAD `98f73924cf54e94f6712ba94e5d953912a181e81` を push しました。検証証拠と #3566 向けの契約・公開関数の変更点を PR 本文に記載しました。 [PR #3575](https://github.com/Motoki0705/tennis-lab/pull/3575)

- Web 専用 PostgreSQL 17.12（Alembic `0009`）で V6 の 69 クリップを約 299 秒で構築しました。既存 5 コンテナの状態とマウントは前後で一致し、API の 1,646 セルはすべて保存結果と一致しました。
- C16 は試合ごとの SHA-256 と開始サーブで照合します。V6 の 322 打球中 315 件のエンドを解決し、313 打点と 222 着地点を返しました。前 HEAD から 6 件が解決し、7 件が開始サーブの観測欠測で保留になりました。
- 点の同一性が未解決の行を失点内訳から除外しました。失効した指標は全モードで詳細が `409 metrics_stale` を返し、一覧に状態が付きます。比較表は条件なしの A・B セルを使い、重複をエラーにします。
- Python 35 件、frontend のテスト・型検査・lint・デモビルド・起動時検査、pre-commit が成功しました。prepush は 440 件成功、所要 241.61 秒でした。

新 HEAD の Tennis Web CI は実行中で、全体 CI はキュー登録済みです。 [Tennis Web](https://github.com/Motoki0705/tennis-lab/actions/runs/47504539104) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47504539085)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}