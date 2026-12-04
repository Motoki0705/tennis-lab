test 11本を1バッチで採点し、凍結した48条件・96スコープの出力ハッシュを照合しました。推論の再生は0回です。確認したB1・B2・B4は両方式とも通過し、B5・E1・E4は最弱の確認水準から両方式とも未達でした。採点できた勝者エンド・得点後スコアの誤確定は0件でした。 [test実行記録](https://github.com/Motoki0705/tennis-lab/blob/7c503c2ed7b63f21885639d65a926762375ff70d/knowledge/runs/run-i3449-sequence-error-propagation/test-confirmation.json)

比較表・図・編集台帳を記録用ブランチにまとめました。累積壁時計は6,574.073秒、DBの最大合計は1,906,321,458 Bです。PostgreSQLを含む関連回帰64件が通過し、ナレッジ検証はエラー・警告とも0件でした。

- 実装HEAD `7c503c2ed7b63f21885639d65a926762375ff70d`
- 記録HEAD `9d86aead7c36f20258a8c6f0efcf6a559ac94139`

両HEADのpush前規約テストを `20261203T213805Z_ee58ba50a1ce_c23-prepush` として投入しました。通過を確認してから、実装PRと記録PRを作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T213805Z_ee58ba50a1ce_c23-prepush"]}}