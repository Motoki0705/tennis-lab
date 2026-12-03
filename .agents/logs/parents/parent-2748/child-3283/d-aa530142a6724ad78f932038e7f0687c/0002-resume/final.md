#3283 の予備測定は34条件すべて完了し、68 DB スコープに112,522行の統計を保存しました。対照のseed間では、比較可能な値・上下限・分母の差は0でした。3Dを1%欠測させると、観測境界で勝者チームを確定できた点は31件から1〜3件に減りました。

32指標のV6参照値・分母・算出可能率、V5→V6差、seed間差、介入時の変化をまとめました。許容誤差・必要coverage・誤確定率上限は合意用の空欄です。[統計ごとの確認表](https://github.com/Motoki0705/tennis-lab/blob/7b5d0197b06363f8592e75c13c7174c8a5fb30a1/knowledge/runs/run-meiji-v6-error-propagation-pilot/decision-material.csv) · [条件別の実測](https://github.com/Motoki0705/tennis-lab/blob/7b5d0197b06363f8592e75c13c7174c8a5fb30a1/knowledge/runs/run-meiji-v6-error-propagation-pilot/condition-results.csv)

事前登録は `e7bfdf0850b6a638ba409aecb0efd7050091ce6c`、予備測定の実行版は `e900b940038902ee334917ef5aabd82d3595933b` です。実行版の無介入再照合では、球NPY 345件、ルールイベント列69本、比較JSON全体を含むC14の3ファイルが一致しました。

ブランチ `codex/parent-2748-issue-3283-primary` の完全HEADは `7b5d0197b06363f8592e75c13c7174c8a5fb30a1` です。knowledge検査は854ノードでエラー・警告0件。push前の規約テストと、このHEADでのC14全量再照合をジョブに登録しました。PRは両ジョブの結果確認後に作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T043034Z_119f0c65f4d2_c17-prepush","20261203T042940Z_6f7f90bd77fb_c17-pr-control"]}}