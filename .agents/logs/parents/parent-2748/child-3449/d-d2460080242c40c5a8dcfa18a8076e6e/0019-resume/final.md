#3461 のレビュー4件を修正し、`codex/parent-2748-issue-3449-primary` の `1b0cd1b5b70289f81f48eb835b0643696ef2cf23` にコミットしました。

- `sequence_store.py` で、候補窓の採用済み接触IDと格納するIDの集合を照合します。
- `statistics_sequence.py` で、ゲームの所属を得点辺のクリップで決め、split内で完結するゲームの帰属保留を集計に残します。
- `development_reference.py` で、開発の採点接続をtrain・valの専用ビューに制限しました。当時のSQLを再現し、58本の参照ハッシュが保存値と一致することと、元のtest参照表へのSELECTが `42501` で拒否されることを確認しました。
- `assessment_scope.py` と `confirm_sequence.py` で、採点に使うDB行から世代指紋を再計算します。

追加5件を含む71件が通過しました。うち15件はPostgreSQL結合テストです。固定済みの依存関係を使ってpre-commitも通過しました。

#3462 の `codex/parent-2748-issue-3449-record` は `6e8d0ac5e19768d00f641743d8ca3895809e466a` です。全スコープの監査と再集計を投入しました。凍結と元のtest結果は保全済みです。判定と開発の選択水準に差があるかは、ジョブの結果で確認します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T221459Z_f906de5d1d5a_c23-review-code-prepush","20261203T222132Z_691a92607596_c23-review-archive-audit"]}}