開発再生は最後の `E4-5-s44` で停止しました。DP開始から0.265秒、8辺・8状態の時点で、プロセスの最大RSSが3,519,316 KiBとなり、3 GiBの上限を超えました。この値はプロセス起動以来の最大値で、この条件のDP単独のピークは未確認です。

完了した77条件・154スコープは、両方式の入力ハッシュ、予測・統計ファイル、DBの249,612セルを照合できました。再生終了までの累積壁時計は4,807.107秒です。開発採点・凍結・test採点は未実施です。

保存済み77条件を採用し、残る1条件だけを新規プロセスと専用DBで再実行する承認をお願いします。停止時の編集台帳・観測・C16候補のハッシュを照合し、同じ上限と厳密DPを使います。

停止ジョブは `20261203T190740Z_57b95026317e_c23-development-replay`、担当ブランチのHEADは `7070e4f9efedef294b5c8a336241f0034cbdf84a` です。[実行記録](https://github.com/Motoki0705/tennis-lab/blob/7070e4f9efedef294b5c8a336241f0034cbdf84a/knowledge/runs/run-i3449-sequence-error-propagation/README.md)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}