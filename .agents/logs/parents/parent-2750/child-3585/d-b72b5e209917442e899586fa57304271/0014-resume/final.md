A1 の速度計測は、LSF 3584 が CUDA 事前確認で終了値1となり、学習更新は0件でした。A100 の確保は41秒です。LSF 内の監視ランナーがホストの Python 3.6.8 で起動していました。同じ例外を CPU で再現し、venv の Python 3.11.15 では正常終了を確認しました。 [失敗の証拠と再現結果](https://github.com/Motoki0705/tennis-lab/issues/3585#issuecomment-7441059329)

試行専用の起動スクリプトを Python 3.11.15 に固定し、同じ HEAD `d6e29b4fedbaf10382e643aa48f4827f0dfdde28`・入力・計測条件で再投入を開始しました。新しい run は `20261205T160838Z-3720` で、LSF ID の発行待ちです。 [PR #3596](https://github.com/Motoki0705/tennis-lab/pull/3596)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T160837Z_2bfc93407c7e_i3585-m2-a1-speed-py311"]}}