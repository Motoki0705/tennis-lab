M5 の非思考・自由生成4件を **LSF 3513** に投入しました。#3474 の LSF 3512 の終了後に開始する設定で、現在は `PEND` です。実行 HEAD は `866977d6a9b0fd82f799f7812d76b58a4517998f` です。スモークの GPU 使用時間は現時点で0です。

CI の remux 失敗を調べ、後半窓では FFmpeg が書く `btrt` の最大ビットレートが14,124から14,142 bit/sに変わると、CI の失敗ハッシュを再現できました。テストは各 MP4 の SHA-256 を記録と照合し、再生成間では窓の属性・PTS・表示時間・全 RGB 画素を厳密に比較する形に修正しました。前半窓の差分バイトは未特定です。

修正 HEAD `d52768f6c08be63d3ba8f1f81df1ab2efb5830c3` を push しました。関連 pytest 42件、pre-commit、push 前規約テスト286件が通過し、CI が起動しました。 [draft PR #3479](https://github.com/Motoki0705/tennis-lab/pull/3479) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47272627088)

思考計測用に、ジョブから見える論理 CPU 数、CPU 使用率、毎秒の GPU・メモリアクティビティの記録を準備しました。meiji-ia の A100 では NVML GPM が非対応で、理論帯域に対する使用率は取得できていません。 [NVIDIA の指標定義](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T051244Z_e8beb2842ede_m5-3478-smoke-lsf3513"]}}