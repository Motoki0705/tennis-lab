Web テストが作っていた v2 registry に、正式な所有者索引と分割レコードがありませんでした。テストを修正して正規の移行 API で v2 を作成し、担当世代が変わると古い Herdr 照合が外れることを確認しました。

修正コミット `281c793718c900781e894c5712e3e59033dab432` で、関連する Web テスト2件、固定旧世代との互換確認、pre-commit が通りました。回帰テスト全体と push 前の規約テストを再実行しています。両方の結果を確認後、push と ready PR の作成に進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T213118Z_dbcf62eeafe5_board-3200-regression-confirm","20261201T213118Z_7c4decc7caa1_board-3200-prepush-confirm"]}}