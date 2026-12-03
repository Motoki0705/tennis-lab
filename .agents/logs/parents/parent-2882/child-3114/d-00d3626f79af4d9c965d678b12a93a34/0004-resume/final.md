#3157 の独立判定を元ファイルと同じ SHA-256 で保存し、親の監査記録と画像の再現手順を追記しました。16区間の2,209実測フレームを欠落・重複なく覆い、依頼区間内の7フレームを保留しています。 [親の監査記録](https://github.com/Motoki0705/tennis-lab/issues/3157#issuecomment-7317007302)

最新 HEAD は `9fdd704073ed77e16eef06d51798a95a716e0efb` です。pre-commit と対象テスト46件が通過しました。この HEAD で全69クリップの GT・自動連結・照合を2回実行して7文書のバイト一致を検証するジョブと、push 前の規約テストを起動しました。両方の結果を受けて、照合表を #3114 に記録し、既存の ready PR を更新します。 [PR #3139](https://github.com/Motoki0705/tennis-lab/pull/3139)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T160759Z_35cc62f06e91_meiji-v6-identity-independent-replay","20261201T160759Z_0938ae887937_meiji-v6-identity-independent-prepush"]}}