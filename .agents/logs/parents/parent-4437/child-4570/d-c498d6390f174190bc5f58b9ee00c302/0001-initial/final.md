#4570 の中間実装を `353cd4b464cd81534925b40533810eb0a3dcfb25` にコミットしました。pre-commit と直前の回帰テスト109件が通過しました。

指定 digest での実データ集計、関連 pytest、push 前規約テストの3件を独立ジョブに渡しました。登録済み dataset は変更していません。

再開後は検証結果を確認し、残る旧参照と #4569・#4571 の接続を整理します。push・PR作成・main とのCI比較は未実施です。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T200658Z_b8984abf8095_i4570-counts-353cd4b46","20261212T200658Z_f4a7d60bae76_i4570-regression-353cd4b46","20261212T200659Z_6709659d371e_i4570-prepush-353cd4b46"]},"pr":null,"head":"353cd4b464cd81534925b40533810eb0a3dcfb25","verification":[{"status":"passed","summary":"コミット時のpre-commit（ruff・mypy）に合格"},{"status":"passed","summary":"公開・移行公開・プレビュー・比較表示・描画の109件が20.09秒で合格"},{"status":"not_run","summary":"全体CIと同時期のmainとの失敗比較はPR作成後に実施"}]}