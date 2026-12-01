#3021 の事前登録をノード161に push し、v5 train 47本・val 11本の工程別集計を CPU ジョブに投入しました。58本の固定参照を読み込んだことを確認しました。[事前登録](https://github.com/Motoki0705/tennis-lab/blob/58376777cd2f20adccf22d7c4dfb0d0d0aba3fe1/knowledge/runs/run-i3021-ball3d-stage-diagnosis/evaluation-plan.md)

- **欠落段階の測定**は集計中です。C7 の着地70区間・返球59区間を再現しました。`clip_015` の1フレームは C7 の半フレーム規則で対応点がなく、時刻未対応として別計上します。
- **T32 比較**は、2D候補の欠落が単独最多の場合に進みます。現時点の GPU 使用は0秒で、test は未採点です。
- **実装検証**は pytest 41件（新規4件）、C7 の実データ1チャンクでの照合、Ruff、mypy、pre-commit、knowledge 検査が通りました。指示どおり PR 作成前のため、PR CI は未実施です。

実装 HEAD `9c9afdc810be21c355d3b7ddee3869791a912467`、記録 HEAD `c9d23491affc9296374a77082fb984a037e9ba0a` はともに push 済みです。CPU ジョブの結果を受け取り次第、split 別の集計と主因を記録します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T205401Z_568c7741b872_i3021-stage-diagnosis-v1"]}}