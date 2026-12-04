# Submit-contact の val 64件の再採点

`verification-inputs.json` に実行 HEAD、検証済みの Drive パス、成果物の SHA-256 を保存しました。Drive の比較アーカイブには、7条件対の候補別・由来別の遷移と各クラスの混同行列があります。

`verify_report.py` は評価実装 81d10af716db1dfbcdce83185a507ea939d96f89 の worktree で実行します。スクリプトの `RUNS` にあるローカル名で、Drive の各 `drive_artifacts` にある4成果物と `SHA256SUMS` を取得します。運用記録がある場合は `status.json` を `drive-status.json` として同じディレクトリに保存します。比較アーカイブの `matched-3484-64.jsonl` は `baseline-3493/` に、`verification-inputs.json` の `attempts` にある試行の `status.json` は `attempts/<名前>.json` に保存します。

以下は評価実装の worktree からの実行方法です。`RECORD_SCRIPT` はこのファイルと同じディレクトリにある `verify_report.py` のパスです。

```bash
export PYTHONPATH="$PWD"
.venv/bin/python "$RECORD_SCRIPT" "$ARTIFACT_ROOT" "$OUTPUT_DIR"
```

GPUやモデル重みを読み込みません。64候補の一致、12条件の再採点、書式制約と停止 ID、7条件対の比較を確かめます。出力には候補ごとの遷移が含まれます。
