実装 PR #3828 に `f903242d817412da5c357cc46b157a5869f05814` を push しました。B1〜B5 の修正コミットは `0f9026da3c359331e77f542a49ea27004c20f2f6` です。現行 HEAD で回帰989件、PostgreSQL・Docker の対象4件、push 前の規約テスト296件、pre-commit、Ruff、mypy が通過しました。[実装 PR #3828](https://github.com/Motoki0705/tennis-lab/pull/3828)

- B2 の初回 V6 比較では、Auto のサーバー保留1件が `serve_not_observed` から `court_side_undecided` に移りました。系列不成立は0→0件で、再現入力では3種類の保留が `one_point_per_clip_infeasible` に移りました。
- B3 の観測境界では69クリップ中、空クリップは0件でした。先頭クリップのイベント入力だけを空にすると、後続69点の得点保留138件から停止元を参照できました。
- B5 は専用コンテナとボリュームの識別子、SQL と CLI の接続先を照合しました。既存の同名ボリュームを渡す試行は終了値1で拒否されました。
- #3752 の3,344セルから初回比較の3,304セルへの差は、S4 再取り込みによる打点高さ区分の変化です。2区分80セルが消え、1区分40セルが加わりました。

現行 HEAD の V6 再取り込み完了後に、B1 の発火条件別件数、B4 の該当件数、統計・方針・QA・再出力の一致を確定します。記録 PR #3829 はローカルで main を取り込み、連番を215に振り直しました。[記録 PR #3829](https://github.com/Motoki0705/tennis-lab/pull/3829)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T212719Z_f2f1a7a9d819_meiji-v6-3773-current-prepare"]},"pr":3828,"head":"f903242d817412da5c357cc46b157a5869f05814","verification":[{"status":"passed","summary":"現行HEADで回帰989件、PostgreSQL・Docker対象4件、規約296件、Ruff・mypyに合格"},{"status":"passed","summary":"V6観測境界69クリップと、空クリップを起点とする後続69点の場面参照を照合"}]}