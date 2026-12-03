PR #3428 の正式レビューで指摘された参照隔離テストを修正しました。合成 V6 入力で全9条件の実経路を通し、選手候補の生成から DP の完了まで評価用参照が開かれないことと、test の参照だけを差し替えても train・val の出力が一致することを確認しました。関連テストは96件通過しました（5.64秒）。

検出力の確認として、選手候補の生成前に `projects.json` を読む処理を一時的に追加すると、`roots-auto` が参照の先読みを検出して失敗しました。追加した処理を戻したうえで、テスト2ファイルの修正をコミットしました。

修正 HEAD は `b655c01d90a5a03d8902f715114fcfc80d61644c` です。push 前の規約テストを投入済みです。成功確認後、同じ PR に push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T133013Z_aac4cf970824_c19-reference-isolation-prepush"]}}