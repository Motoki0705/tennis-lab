`main` の `44cc15179b434af48898f19345ea2339111b9b16` を取り込みました。mainのCIで失敗していた身体配置の再エクスポート3件は、`heading` からの直接importに直しました。修正は独立コミット `bcdc554749fd8dc5b23fe224559d5c8244157fac` です。[取り込み元のCI](https://github.com/Motoki0705/tennis-lab/actions/runs/46397738163)

身体配置の単体テスト4件が4.58秒で通り、差分Python26ファイルのRuff・mypyも通りました。統合後の単体・PostgreSQL結合・`db check`・パイプライン結合・境界検査をローカルジョブに登録しました。結果を確認後、段階A・A2の証拠と #2992 への移管を記したready PRを作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T105607Z_4515d019a848_i2961-pr-verify"]}}