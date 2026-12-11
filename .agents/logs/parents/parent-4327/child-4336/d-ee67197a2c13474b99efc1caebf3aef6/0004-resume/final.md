修正版 `2b0d51881f1b5b2cf6820b068cb41410c29c6a22` で、固定 val の A1 1問と DB QA 2問の映像を読み込み、HF prompt の SHA-256 を取得しました。pytest 93件、pre-commit、push 前規約テスト163件が通過し、同じ HEAD を push 済みです。

A1・DB QA 各8 completion の排他 GPU smoke は、上限9分で再投入する独立ジョブに渡しました。完了後、生成側との prompt 一致、直接計算との差、時間・VRAM を照合して PR を作成します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T093016Z_82fb22c3cc3b_entropy-4336-retry-smoke"]},"pr":null,"head":"2b0d51881f1b5b2cf6820b068cb41410c29c6a22","verification":[{"status":"passed","summary":"固定 val の A1 1問と DB QA 2問でHF promptの再構成に成功"},{"status":"passed","summary":"pytest 93件、pre-commit、prepush 163件（224.78秒）に合格"},{"status":"not_run","summary":"meiji-ia排他GPU smokeの再投入・完了確認ジョブの結果待ち"}]}