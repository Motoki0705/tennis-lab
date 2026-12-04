push前規約試験で検出された `__main__` ガードを取り除き、採取子がライブラリ関数を呼ぶ方式に修正しました。失敗していた規約テストを含む115件と、Ruff・mypyのpre-commitが通過しました。

修正後HEADは `23a3c282b21769435c00a07e5ed4f770106dbb34` です。この版の外部計時と、固定mainのstoreを再利用できるかの照合を登録しました。結果の確認後、push前規約試験を再実行します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T182632Z_d66e540fa122_i3450-recorder-requalify"]}}