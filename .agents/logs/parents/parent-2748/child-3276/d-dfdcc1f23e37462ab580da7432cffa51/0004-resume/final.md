[#3276 の ready PR #3320](https://github.com/Motoki0705/tennis-lab/pull/3320) を作成しました。HEAD は `9f4528fc04361b116263671f45581dd9d4a17230` です。

- **V6 取り込み**　GT は公開注釈 ID、Hybrid・Auto は固定した `auto_link` を使用しました。GT の ID 未解決1,970行を理由付きで記録し、該当する2打球が選手・ペア別集計に入らないことを確認しました。
- **V5→V6 比較**　全69クリップで C5 の31指標を再抽出し、値・分母・算出可能率・保留理由と代表事例を記録しました。Auto の第2サーブ時得点率2セルには、独立分母0のまま上下限 `[0, 1]` が付きました。S1 単独の寄与は未確定です。 [比較記録](https://github.com/Motoki0705/tennis-lab/blob/9f4528fc04361b116263671f45581dd9d4a17230/knowledge/runs/run-i3276-meiji-v6-analytics/README.md)
- **C8 デモ DB**　32指標・3世代の4,938行は、空 DB への復元前後で全列がバイト一致しました。非公開データセットの `v6/` に配置し、追加4ファイルを再取得してハッシュを照合しました。v1〜v3 の内容は一致し、ルートには V6 ダンプ専用の LFS 設定が追加されました。
- **無介入参照**　独立した空 DB から2回生成し、比較 JSON・打者参照 CSV・入力監査 JSON の SHA-256 がすべて一致しました。

単体・PostgreSQL 結合43件、Ruff、mypy、knowledge 検査、push 前の規約テスト223件が通過しました。規約テストの入口計測は266.40秒です。PR の CI は起動済みです。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}