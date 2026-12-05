[#3575](https://github.com/Motoki0705/tennis-lab/pull/3575) の正式レビュー 5 件を修正し、`codex/parent-3538-issue-3565-primary` の `98f73924cf54e94f6712ba94e5d953912a181e81` にコミットしました。

- C16 は試合ごとの SHA-256 で選び、保存済みの開始サーブに一致する観測だけを使います。V6 では 322 打球中 315 件のエンドを解決しました。前 HEAD から `clip_026` の 6 件が解決し、`clip_035` の 7 件を欠測として保留しました。
- 点の同一性が未解決の行を失点内訳から除外しました。指標が古い場合は全モードで詳細が `409 metrics_stale` を返し、一覧には `metricsStatus` が付きます。
- TypeScript と OpenAPI に指標の `scope` と `condition` を追加しました。比較表は条件なしの A・B セルを使い、重複をエラーにします。

V6 の 1,646 セルはすべて保存結果と一致しました。Python 35 件、frontend のテスト・型検査・lint・デモビルド・起動時検査、pre-commit が通過しています。prepush の成功を受けて同じ PR に push し、PR 本文に検証結果と #3566 向けの契約変更を記録します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T092459Z_0dedb0f46d3c_tennis-web-review1-prepush"]}}