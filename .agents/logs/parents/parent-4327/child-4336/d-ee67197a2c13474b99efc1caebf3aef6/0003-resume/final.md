LSF 4289 はモデルをロードする前に停止しました。固定 DB QA bundle は v1 で、旧 NPY object 配列に JPEG バイト列を保存していました。

修正版 `2b0d51881f1b5b2cf6820b068cb41410c29c6a22` は、入力の SHA-256 と JPEG バイト列を維持し、v1 専用の読み取りで映像を復元します。追加13件を含む pytest 93件と pre-commit が通過しました。

実データを使った CPU 検証と push 前の規約テストを実行中です。両方の通過後に push し、排他 GPU smoke を再投入します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T092450Z_6970c399b925_entropy-4336-prepush-jpegs","20261211T092450Z_2e24fdd25ecc_entropy-4336-pinned-val-cpu"]},"pr":null,"head":"2b0d51881f1b5b2cf6820b068cb41410c29c6a22","verification":[{"status":"failed","summary":"LSF 4289は旧DB QA bundleの読み込みで停止。モデルのGPUロードはなし"},{"status":"passed","summary":"修正版で追加13件を含むpytest 93件とpre-commitに合格"},{"status":"not_run","summary":"修正版の固定val実データのCPU検証とprepushの結果待ち。GPU smokeは両方の通過後に再投入"}]}