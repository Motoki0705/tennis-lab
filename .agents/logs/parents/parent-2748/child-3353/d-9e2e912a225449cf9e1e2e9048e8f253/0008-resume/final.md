比較入口のテストを修正し、試合台帳・終了原因・サーブ参照の3ファイルが、推論の完了後に開かれることを確認するようにしました。

main 取り込み後の完全HEADは `bcbfedead6792fea6827488febd2c0374b6ca2c6` です。単独実行は1件通過（4.87秒）、`-n auto` は77件通過（10.41秒）でした。推論途中で `projects.json` を開く変更を一時的に入れると、想定したアサーションで失敗しました。

採用判断の記録はノード183です。push 前の規約テストを起動しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T052127Z_a0af9c7dedd8_c18-reference-guard-prepush"]}}