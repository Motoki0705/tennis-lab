# 3クリップの共有コート・独立ドリフト照合

対象コードは `906d7cd1b83a6313aeee9d83005fb5b1a23a8f96`。既に生成した3クリップの媒体と候補を別ディレクトリに複製し、元の進捗台帳とチェックサムを照合した。独立ジョブ `20261208T235403Z_24b73252b607_i3786-shared-court-spawn` は終了値0、実測440.321秒だった。この実行のGPU使用とCodex呼び出しは0回。

同梱スクリプトを対象コードのcheckoutから実行する。入力は先行の [3クリップの媒体・候補](../run-i3786-match-entry-court-seeds/README.md) と進捗台帳。別の未使用の出力先を用意する。

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD" \
  timeout --kill-after=15s 900s .venv/bin/python \
  knowledge/runs/run-i3786-three-clip-court-acceptance/check_court.py
```

共通の行列は4カメラで採用された。進行状況が止まった前回と同じ3クリップの独立ドリフトを `spawn` で計測した。現行の `match_001` で採用している `warn` ポリシーを適用し、正常6組、警告6組、使用停止0組だった。

| クリップ | cam0 | cam1 | cam2 | cam3 |
| --- | --- | --- | --- | --- |
| clip_000 | ok | ok | ok | ok |
| clip_001 | warning | warning | ok | warning |
| clip_033 | warning | ok | warning | warning |

[計測フレーム、理由、変位と成果物のハッシュ](court-verification.json)
