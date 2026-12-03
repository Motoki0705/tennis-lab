#3392 の `annotated_sequence`、Alembic `0009`、C18 の候補・確定値の保存、統計生成と根拠照会を実装しました。担当ブランチの HEAD は `07653c74aac41478d8bafe8ea5e5e0cb1e5055a9` です。

PostgreSQL 結合21件、統計・指標の単体79件、pre-commit が通過しました。結合テストでは、開始サーブの対応が割れた候補が分母に入らず、保留理由から元カメラのフレームまでたどれることを確認しました。

V6 全69クリップの32指標の再生成と、C14 の `0008` DB を更新した後の `comparison.json` のハッシュ照合を、ローカルジョブに投入しました。結果を受け取った後に、固定 C18 との独立全件照合、セル差分の記録、PR 作成へ進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T124413Z_be1a5dd0b2f1_c21-meiji-and-c14-upgrade"]}}