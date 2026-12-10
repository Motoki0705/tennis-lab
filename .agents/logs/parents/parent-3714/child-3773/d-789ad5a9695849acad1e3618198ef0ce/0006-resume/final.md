B1〜B5 の修正と明治 V6 の再検証を完了しました。修正コミットは `0f9026da3c359331e77f542a49ea27004c20f2f6` です。

- 実装 HEAD `f903242d817412da5c357cc46b157a5869f05814` [PR #3828](https://github.com/Motoki0705/tennis-lab/pull/3828)
- 記録 HEAD `9ac69e750dfcf6b3293ff8200ef016dd36245c69`、ノード215 [PR #3829](https://github.com/Motoki0705/tennis-lab/pull/3829)

| 構成 | 由来あり／保留 | 確定 | 一致した厳格セル | 一致した方針群 | 一致した QA 除外群 |
| --- | ---: | ---: | ---: | ---: | ---: |
| reviewed_sequence | 1,246／1,246 | 7,260 | 3,412 | 79 | 133 |
| Auto | 3,015／3,015 | 3,839 | 3,304 | 67 | 38 |

同一入力で厳格・教師・実用の採否が一致し、監査と場面データは各2回の出力でバイト一致しました。原因別の採点は train と val で行い、test は件数を集計しました。

- **B1** 正規化速度変化3.0未満で reviewed_sequence 4件、Auto 12件が保留になりました。時刻標準偏差の上限超過、両条件該当、精度ゼロは各0件でした。
- **B2** Auto のサーバー保留1件が `serve_not_observed` から `court_side_undecided` に移りました。系列不成立は V6 で0件。再現入力ではサーバー1件が `court_pair_unresolved`、系列不成立の3事実が `one_point_per_clip_infeasible` に移りました。
- **B3** 観測境界の69クリップで空クリップは0件でした。先頭クリップのイベント入力を空にした対照では、後続69点の得点保留138件から停止元をたどれました。
- **B4** V6 の排他的な開始候補は両構成で0件でした。回帰テストでは二つの開始候補が同じ前後の点を参照することを確認しました。
- **B5** 専用コンテナ `tennis-lab-3714-3773-current-v6`（32834）で、コンテナ ID、ボリュームの所属、SQL と CLI の接続先を照合しました。既存の同名ボリュームは起動前に拒否されました。

#3752 の Auto 3,344セルからの差は、S4 再取り込みによる打点高さ区分の変化です。旧2区分の80セルが消え、新1区分の40セルが加わりました。

現行 HEAD で回帰989件、PostgreSQL・Docker の対象4件、push 前の規約テスト296件、pre-commit、Ruff、mypy が通過しました。記録 HEAD で `kg_validate.py` と `kg_repro_paths.py` も通過しました。正式レビューの再開は親に引き継ぎます。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3828,"head":"f903242d817412da5c357cc46b157a5869f05814","verification":[{"status":"passed","summary":"回帰989件、PostgreSQL・Docker対象4件、規約296件、pre-commit、Ruff、mypyに合格"},{"status":"passed","summary":"明治V6の保留4261件すべてに由来。厳格6716セル、方針146群、QA除外171群が一致し、監査と場面の再出力もバイト一致"},{"status":"passed","summary":"記録PR #3829のHEAD 9ac69e750dfcf6b3293ff8200ef016dd36245c69でknowledge検証に合格"}]}