C5 の照合器を修正しました。採番IDから実DBのストリームを引き、クリップ、種類、来歴、イベント列の内容を比較します。参照先を解決できないIDは照合エラーになります。

対象テスト35件が通過しました。保存順が違う2つの PostgreSQL DB で正規化後のセルが一致し、イベント根拠を1か所変えると差が出ました。保存済み4条件についても、両境界のストリームとイベント列の内容ハッシュが C17 と一致しました。

保存済み4条件を再生せずに再照合し、一致後に残り7条件へ進むジョブを起動しました。実装 HEAD は `870a5870ccc92d5c9e90fbbe6faaf59b14be9c15`、記録 HEAD は `f783b98b6edb008f27ddef6ac17978e1ab6e86ae` です。 [照合の記録](https://github.com/Motoki0705/tennis-lab/blob/f783b98b6edb008f27ddef6ac17978e1ab6e86ae/knowledge/runs/run-meiji-v6-error-propagation/README.md#照合)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T103446Z_78ee7556d551_c22-overlap-resume"]}}