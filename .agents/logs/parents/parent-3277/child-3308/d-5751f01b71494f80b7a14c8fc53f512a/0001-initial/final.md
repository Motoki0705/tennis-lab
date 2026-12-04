E007 を `codex/parent-3277-issue-3308-e007` にコミットし、validation 11 clip の CPU 評価を起動しました。開始コミットは `fc8411715f2ed1eedbbe41b8f1ee80c234811732`、実行コミットは `b135af55ba987700f4a0c2122f86a2aee1fa0134` です。

`gvhmr_boundary_hold: fixed_endpoint` で、既存のフィットと選手スケールを確定した後に、保持行だけを推定します。時間項には、保存端点を静止と仮定した加速度の正則化を使いました。保持行を加えた後の速度判定は、その保持行にだけ反映します。

- 実行コミットで pytest 113 件が通過し、コミット時の Ruff と mypy も通過しました。[pytest ログ](https://github.com/Motoki0705/tennis-lab/blob/b135af55ba987700f4a0c2122f86a2aee1fa0134/outputs/e007/pytest-execution-head.log)
- E004 の基準・参照バンドル計24ファイルの SHA-256 を照合し、再利用しました。固定評価 CLI での無効時の再生には、既定値と同じ `false` を明示しています。[実行手順](https://github.com/Motoki0705/tennis-lab/blob/b135af55ba987700f4a0c2122f86a2aee1fa0134/outputs/e007/run_validation.sh)

回収件数、採否判定、対象外フレームの完全一致、回収フレームの品質はジョブ結果待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T040233Z_e50d84fa0ddb_e007-val-gvhmr-fixed-endpoint"]}}