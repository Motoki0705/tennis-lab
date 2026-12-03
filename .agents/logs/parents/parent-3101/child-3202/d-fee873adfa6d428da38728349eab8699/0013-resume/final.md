PR #3219のmajor 7件を `cef855814a83601f10b413c8b31fa8c3a1beab16` にコミットしました。隔離checkoutでCI相当のCPUテスト27,950件が成功し、109件がスキップされました。PostgreSQLは43件成功し、lint・pre-commitも通過しました。コミット時に追加した型注釈はバイトコードの一致を確認し、該当6件を再実行しました。

新HEADのpush前規約テストを起動しました。結果を受け取ってから同じPRへpushし、指摘ごとの修正前後の証拠をPR本文に反映します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T130440Z_757175089dc7_pr3219-major-prepush"]}}