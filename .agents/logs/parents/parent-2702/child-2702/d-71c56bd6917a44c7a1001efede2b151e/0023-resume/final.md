PR #3197 の major 指摘を、ローカル HEAD `856d493264658708b5c49688dda4447194ab9875` で修正しました。親の push 待ちです。

node 000012 の `repro.commit` を公開図表の生成版 `26ce556ada5a006bc868172f0e5609a1446298a3` に修正し、`b14791bb530ee8c7bb65f3cb89d82da8845f104c` は元の CPU 集計ジョブの実行版として記録しました。再現手順に生成コードの確認と SHA-256 照合を追加しました。 [node 000012](https://github.com/Motoki0705/tennis-lab/blob/856d493264658708b5c49688dda4447194ab9875/knowledge/nodes/player_detection/000012-run-meiji-codetr-dinov3-detection.md#L73) · [再現手順](https://github.com/Motoki0705/tennis-lab/blob/856d493264658708b5c49688dda4447194ab9875/knowledge/runs/run-meiji-codetr-dinov3-detection/COMPARISON.md#L70)

保存済みの CPU 集計と `26ce556a` の生成コードを使い、次のコマンドで再生成しました。 [検証スクリプト]([local path])

```bash
env PYTHONPATH=. CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 MPLBACKEND=Agg \
  .venv/bin/python -B [local path] \
  outputs/tennis_scene/evaluate/co-detr-dinov3/full-v1/comparison-trt16-v2 \
  [local path]
```

| 成果物 | 公開値と一致した SHA-256 |
| --- | --- |
| `conditions.csv` | `0a14e0f0cd6d4f5e8ae2f9401238ae92020180b721ac44a350fed80e94e5b9d3` |
| `pareto-detection.png` | `69c8a754ce589d883ebfdcc6f703aa0cd9cbe985ce538db2a7a36fa854f83470` |

診断 CSV と TRT16 の証拠 JSON は元の CPU 集計出力とバイト単位で一致しました。生成コード、公開成果物4点、overlay 4点、TRT16 のジョブ記録も証拠索引のハッシュと照合済みです。

knowledge 検証は840 nodeでエラー・警告ともに0件、関連テストは6件通過しました。pre-commit の Ruff と mypy は対象ファイルなしでした。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}