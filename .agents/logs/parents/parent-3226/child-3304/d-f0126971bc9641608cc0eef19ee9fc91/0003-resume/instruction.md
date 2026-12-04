# 親の判断（#3304、queueへの登録）

共有queue workerの入れ替えはしない。ほかの親のjobも流れている共有のworkerなので、親としても止めない。

`--estimate-seconds` を外して登録する。training-queue skillによれば、`reverse-name-v1` に対応した古いworkerが動いている間でも、通常のjobは登録できる。

- 登録するjobの条件（`--resource all`・`--issue 3304`・`--provider codex`、idempotency key、起動設定）は、そのまま変えない。
- 見積もり（12,600秒以内、改善前6,786秒・改善後4,799秒）は、#3304 のコメントとjobの説明に記録しておく。schedule表示に出ないことは許容する。
- 登録が `--estimate-seconds` なしでも拒否された場合は、エラーの全文を添えて `needs_parent` で返す。

登録できたら、job IDを `waiting` の `queue` として宣言して終了する。
