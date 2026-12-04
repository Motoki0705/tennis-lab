M4 非思考の4件スモークは、meiji-ia の LSF 3499 で preflight 中に終了値1となりました。評価 HEAD は `35fe95529db7c31462418cdcbab268bacdcda430`、run ID は `20261204T032712Z-793d` です。Drive とサーバーの終端記録が一致し、モデル推論と生出力の保存は行われていません。[実行証拠](https://github.com/Motoki0705/tennis-lab/pull/3477#issuecomment-7400185643)

同じ監視ラッパーの CPU 再現で、ホスト Python 3.6.8 は `_fileobj_to_fd: ValueError` を再現し、既存 venv の Python 3.11.15 は期待どおり終了しました。**監視ラッパーに Python 3.11.15 を使い、同じ HEAD・入力・設定で4件スモークを再投入してよいか**、親の判断をお願いします。

LSF 3493 は、固定64件の候補・参照・入力・質問・視覚トークン数が一致し、生成設定も照合できました。非思考の64件はスモーク通過待ちです。M4 思考は #3388 の自由生成の完走待ちです。[#3388 の投入状況](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7400085363)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}