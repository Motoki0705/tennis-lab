初回の排他 GPU ジョブ `4292` は、4問の映像読み込みと M2 の初期化を通過しました。KV cache の計測用 RPC が拒否され、completion は0件でした。LSF の実行時間は240秒です。

`9efeae9da6ddb8e78b28c70b53aa3c7a47bee4a2` で、vLLM が初期化時に報告する KV cache の token 容量とブロック数を保存するよう修正しました。回帰テスト125件と pre-commit に合格しています。規約テスト通過後、前回分と合わせて30分未満の GPU 予算で再試行します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T094549Z_1e4bff6170ef_issue4335-kv-verify-and-smoke"]},"pr":null,"head":"9efeae9da6ddb8e78b28c70b53aa3c7a47bee4a2","verification":[{"status":"passed","summary":"固定smoke対象4問の映像読み込み、修正版の回帰テスト125件とpre-commitに合格"},{"status":"failed","summary":"LSF 4292はM2初期化後のKV cache計測で停止。completion 0件、LSF実行時間240秒"},{"status":"not_run","summary":"修正版の規約テスト通過後、同一HEADで排他GPU smokeを再実行"}]}