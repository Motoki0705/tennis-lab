`E4-5-s44` の1条件だけを新しいプロセスと専用DBで再投入しました。停止時の編集台帳・観測・C16候補のハッシュが一致してから、厳密DPを実行します。3 GiBの上限を適用し、DP区間のピークRSSも別途記録します。

関連テスト41件とpre-commitが通過しました。元の77条件は保全済みです。再実行結果を受け取ったら、2つのDBに78条件・156スコープが過不足なく揃うことを照合してから開発採点へ進みます。

担当ブランチのHEADは `a291915f01953da9403ba5908cae7b643a7c6ac2` です。[実行記録](https://github.com/Motoki0705/tennis-lab/blob/a291915f01953da9403ba5908cae7b643a7c6ac2/knowledge/runs/run-i3449-sequence-error-propagation/README.md)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T202217Z_5234c66bcc46_c23-recover-e4-5-s44"]}}