# 追加指示: 待機の宣言のjob IDの誤り

前のターンの `PARENT_RESULT` が `local requires unique local job_ids` で受理されなかった。宣言したjob ID `20261205T113656Z_005b74d171_tennis-web-admin-cli-prepush` は存在しない。実在するのは次の2件。

- `20261205T113656Z_005b74d97117_tennis-web-admin-cli-prepush`
- `20261205T113656Z_98ca7aece7be_tennis-web-admin-cli-verification`

両jobの状態を確認する。
- 終わっていれば、結果を確かめて前のターンの予定（成功したらPR #3581へpush、PR本文の追記）を進める。
- 終わっていなければ、正しいjob IDで `PARENT_RESULT` の `waiting` を宣言し直す。
