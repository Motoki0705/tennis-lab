LSF 4291 は、vLLM の起動時に FlashInfer が `curand.h` を見つけられず停止しました。entropy の計算には進んでいません。

seed 付きの生成では fused sampler が選ばれないことを実機の vLLM で確認しました。smoke の起動時だけ FlashInfer sampler を無効にし、同じ HEAD・入力・生成条件で、上限9分の再試行を独立ジョブに渡しました。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T093758Z_2b569bd8f522_entropy-4336-smoke-sampler"]},"pr":null,"head":"2b0d51881f1b5b2cf6820b068cb41410c29c6a22","verification":[{"status":"passed","summary":"対象HEADの固定val CPU検証、pytest 93件、pre-commit、prepush 163件に合格"},{"status":"failed","summary":"LSF 4291はvLLM起動時のFlashInfer JITでcurand.hが見つからず停止"},{"status":"not_run","summary":"起動時のFlashInfer samplerを無効にした排他GPU smokeの結果待ち"}]}