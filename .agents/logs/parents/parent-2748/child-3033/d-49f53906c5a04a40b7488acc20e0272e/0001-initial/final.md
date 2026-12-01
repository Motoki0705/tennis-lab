#3033 の事前登録を push し、v5 の train 47本・val 11本を対象に、固定116条件の CPU 計測を起動しました。[事前登録](https://github.com/Motoki0705/tennis-lab/blob/e95c9d11b55178887d127346faf9b24e0bbef3aa/knowledge/runs/run-i3033-auto-ball-degradation/evaluation-plan.md)

- **測定と knowledge 記録**　指定の3軌道は保存ハッシュと一致しました。条件別の表と保留理由は、ジョブ結果を受け取ったターンで照合して記録します。
- **判定を保つ目安**　計測結果待ちです。C7 の score-020 は、着地まで連続観測できた実測値が **4/70** でした。Issue 本文の0/70との差は、比較表に実測値を使って扱います。
- **実装と検証**　pytest 99件（新規10件）、Ruff、mypy、pre-commit、knowledge 検査が通過しました。ブランチ CI は起動済みで、PR は未作成です。[実装 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46537647065) · [記録 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46539041230)

実装 HEAD は `67255fc64d57c91f9b53caa1a09aaf9ad7f36c82`、計測時の記録 HEAD は `331ce3c37c19afc4e12ea1d12a79e6a33d9f2090` です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T234252Z_0def8fa3c31a_i3033-auto-ball-degradation"]}}