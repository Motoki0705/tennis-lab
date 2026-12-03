標準の GVHMR 身体配置で G90F45 を有効にし、ready PR を作成しました。FastHMR は従来の配置設定を使います。 [PR #3404](https://github.com/Motoki0705/tennis-lab/pull/3404)

branch は `codex/parent-3277-issue-3403-primary`、HEAD は `fcaf92e5607447d0c7a7f997612985e9c4a96c4b` です。

- 候補と新設8項目を無効にした基準は、validation の NPZ がそれぞれ11本すべて E015 と SHA-256 一致しました。
- `StageRecorder.finish()` は全11本で完了しました。保持した22フレームを記録し、局所再配置した65フレームで組立後の回転との最大差は `1.10e-7 rad` でした。
- E015 の再採点結果は実行元の `evaluation_commit` を除く全項目が一致しました。関連 pytest 245件、規約テスト286件、pre-commit が通りました。

同じ HEAD で CI の起動を確認しました。完了確認と統合レビューを親に引き継ぎます。 [CI 実行](https://github.com/Motoki0705/tennis-lab/actions/runs/47083429992)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}