開発78条件・156スコープの採点が完了しました。全基準で、B1とB2は全試合DPが全4水準を通過し、C15は途中で初めて未達になりました。両方式が選んだ水準の和集合と対照を合わせ、test対象を48条件に固定しました。

凍結コミットは `715a0d41412711af3369e7b9aad23e525115b579`、凍結ファイルのSHA-256は `9c003a21515afa4f943cb08ddcca962b62202b40e6d2a1f27cb9b03220ee2b6c` です。参照の読込み前に両DBと保存済み出力を照合しました。回帰29件とpre-commitが通過しました。 [凍結ファイル](https://github.com/Motoki0705/tennis-lab/blob/715a0d41412711af3369e7b9aad23e525115b579/knowledge/runs/run-i3449-sequence-error-propagation/freeze.json)

test 11本を1バッチで採点するジョブ `20261203T211721Z_6ef5558f4451_c23-test-assessment` を投入しました。保存済みの出力を使い、推論の再生は0回です。結果の受領後に比較表・図とPRを仕上げます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T211721Z_6ef5558f4451_c23-test-assessment"]}}