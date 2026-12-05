終了原因の参照 v2 を全69点の C1 検証後に固定しました。SHA-256 は `897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654` です。原因の修正8点を反映し、clip_006 は `human_reviewed` と `review_conflict` を記録して M3 から除外しました。全試合の M3 参照は68点です。

clip_035 の e042 は、V4 に採用外として記録された打球です。評価ローダーで v2 の人間修正済みラベルの決め手として読めるようにしました。関連 pytest 95件と Ruff・mypy が成功しました。[Draft PR #3502](https://github.com/Motoki0705/tennis-lab/pull/3502)

計測 HEAD `906711369f44eda5b7daba2f8cab1c4dfb644f0b` で、両モードの train・val baseline を2回測るジョブを開始しました。結果を受け取ったら採点出力を照合し、研究記録と PR 本文を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T175506Z_4b677fc9a9b3_issue3494-baseline-v2"]}}