#2890 を含むmainを取り込み、D0ノードを **113 → 114** に振り直しました。`.sequence` も114に更新し、同じブランチにpushしました。新しいHEADは `7957670cb86604bdf198198b10646b95a50e8c9f` です。GitHub上でも競合が解消されています。 [PR #2865](https://github.com/Motoki0705/tennis-lab/pull/2865)

新HEADでknowledge検証はエラー・警告0件、再現パス検査は638参照すべて通過しました。前回のCPU再検証からソースと記録の内容が一致したため、ジョブ `20261129T075011Z_cf835471589f_i2852-d0-verify-merged` の結果（498.178秒、終了値0）を引き継ぎました。

PR本文の `head_sha`、照合コマンド、検証結果を更新しました。先頭は `Closes #2852` と `Refs #2743` です。 [実行証拠](https://github.com/Motoki0705/tennis-lab/pull/2865#実行証拠) [Knowledge library CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46241612746)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}