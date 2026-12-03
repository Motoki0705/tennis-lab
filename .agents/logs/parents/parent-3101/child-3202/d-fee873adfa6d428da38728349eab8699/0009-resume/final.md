失敗していた76件は、隔離checkoutで全件成功しました（91.64秒）。pytestは終了値0で、検証した差分も一致しました。ジョブ全体の終了値1は、`set -e` を有効にしたログインシェルの終了処理で再現できました。

pre-commitを通し、`06576183e1e3b5ffd0508331ff589196963c3cfd` にコミットしました。ログインシェルを介さない再実行と、このHEADでのpush前規約テストを起動しました。成功確認後に同じPRへpushします。 [PR #3219](https://github.com/Motoki0705/tennis-lab/pull/3219)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T062411Z_220056b3ed17_pr3219-selfcheck-prepush"]}}