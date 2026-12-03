`E4-5-s44` の再実行が成功しました。停止時の編集台帳・観測・C16候補のハッシュと一致し、厳密DPは6.097秒、ピークRSSは1,280,644 KiBでした。2つのDBで78条件・156スコープが重複なく揃い、252,208セルを照合しました。 [実行記録](https://github.com/Motoki0705/tennis-lab/blob/2dc03609dc03331b5a1bb721e44e6bfa07155e55/knowledge/runs/run-i3449-sequence-error-propagation/README.md)

開発採点を `20261203T204607Z_8559f18bc23d_c23-development-assessment` として投入しました。採点対象はtrain 47本・val 11本です。関連テスト35件とpre-commitが通過しました。

ブランチは `codex/parent-2748-issue-3449-primary`、実行HEADは `2dc03609dc03331b5a1bb721e44e6bfa07155e55` です。開発結果を確認したら、両方式が選んだ水準の和集合とハッシュをコミットで凍結し、保存済み出力でtest 11本を一度だけ採点します。PRは作成前です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T204607Z_8559f18bc23d_c23-development-assessment"]}}