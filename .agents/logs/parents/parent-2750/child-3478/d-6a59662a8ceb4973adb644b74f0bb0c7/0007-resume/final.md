CPU 検証の LSF 3534 は1回目で `DONE` になりました。`--cgroups=enabled` と `cgroupfs` で、Podman・conmon・pause の実行時パスがジョブ専用領域に収まり、終了時に削除されることを確認しました。Qwen4 の2リクエストで、`<[local path]>`（248069）の直後に `<tool_call>`（248058）から文法が有効になることも確認しました。 [Draft PR #3479](https://github.com/Motoki0705/tennis-lab/pull/3479)

同じ64件の展開後入力は、自由生成で最長3,821トークン、tool call で最長4,012トークンでした。両形式に必要なコンテキストは最大69,548です。思考の2条件では **69,632** を指定し、全候補に65,536トークンの生成枠を確保します。同時実行数は A100 の KV 容量と速度の実測で決めます。

HEAD `7d5892f6dc30ad50e3e32a10fe5286a7e573c0e4` で評価関連の既存テスト76件が通過しました。非思考・tool call の64件は **LSF 3536** で実行中です。評価完了後の LSF 終了と成果物の照合を監視しています。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T111847Z_1b7f12112afc_m5-3478-tool-off-64"]}}