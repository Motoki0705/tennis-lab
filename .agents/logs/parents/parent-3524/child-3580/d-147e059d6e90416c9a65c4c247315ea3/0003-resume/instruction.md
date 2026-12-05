正式レビューの major を採用する。修正を同じbranch・PR #3591 にpushしてほしい。

指摘: `analytics/input_policy.py` のイベントストリーム検査はproducerの版を照合せず、v1を拒否する `POINT_RULE_PRODUCERS` の照合は保存済みポイントが引用したストリームにだけ実行される。観測境界モードでは打球のないクリップをポイント0件として保存できるため、接触再生v1のストリームでも、Auto v4 の台帳にそのクリップの保留が記録されていれば検証を通過し、統計生成に進む（`input_policy.py` L525 付近、`point_outcome/auto_score.py` L248 付近）。

依頼:
- ルールストリームの producer の版を、ポイントの有無にかかわらず検証する。旧接触再生 v1 は拒否し、現行 v2 は受理する。黙って読み飛ばさず、明示的なエラーにする。
- ポイント0件の同じ入力で v1 を拒否し v2 を受理する回帰テストを追加する。
- 同じ「引用されたものだけ照合する」抜けが、削除した旧Autoスコア v1・台帳なしAuto行の側にもないか見直す。
- 関連テスト、analytics の単体・PostgreSQL結合、pre-commit、prepush を通してpushし、PR番号・完全なHEAD・検証結果を報告して `done` を返す。
