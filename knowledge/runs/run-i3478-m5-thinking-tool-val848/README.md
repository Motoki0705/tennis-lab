# M5 の submit_contact による val 全件評価

meiji-ia の A100 80 GB PCIe を LSF 3569 で排他確保した。コードは `fde2d8f327e1274875912fa8004b0b5ea0f213f0`、モデルは `Qwen/Qwen4-35B-A3B` の固定 revision `c06f0c19d9411aba77f8d5948f69ae825c7161cb`。CUDA 13.2の互換ライブラリと driver 570.195.03 を使った。固定イメージで BF16 の重みと KV cache、CPU への Engram 配置、ネイティブ Qwen4 tokenizer、フレームの再標本化なしを適用した。 [実際の SamplingParams とモデル設定](thinking-run.json)

## 実行記録

コードを実行 HEAD に固定し、[meiji-ia の LSF 手順](../../../.agents/skills/tennis-meiji-ia/references/jobs.md) に従って GPU 1枚、CPU 1枠、メモリ96 GiB、実行上限12時間の排他ジョブを投入した。実行要求と終了状態は [検証入力](verification-inputs.json) の `m5.drive_record` にあり、実行時のラッパーは `m5.drive_output` の親にある `launch/` に保存した。投入時の `command.sh` が指定した引数は次のとおり。

```bash
scope="/hpc_share/$USER/m5-3478/lsf-isolated-7d5892f6dc30ad50e3e32a10fe5286a7e573c0e4"
bash "$scope/start-thinking-tool-val848.sh" \
  fde2d8f327e1274875912fa8004b0b5ea0f213f0 \
  "$scope/val848-context-3567/context-counts.json" \
  934c5f4f45d49b4f0d188c8f8794a88e21e18b8d22c45cd5bb8c0435ee894f89 ''
```

ラッパーは CPU の入力長計測、固定重みの受領証、排他 GPU、起動時の KV 容量を検査した。逐次保存は同じ出力ルートの `progress/` へ送った。中断した場合は前回の実行IDを第4引数に指定し、保存済み実行要求と生出力の照合後に `--resume` で再開する。今回は `resumed_predictions=0` で完走した。

## 照合と再採点

[検証入力](verification-inputs.json) の `drive_output` にある `raw.jsonl`、`metrics.json`、`run.json`、`run_request.json` をそれぞれ M4・M5 のディレクトリに揃える。M5 の出力ルートにある `launch/val848-context-counts.json` も用意する。meiji-ia に保存されたファイルを用いて、実行時の評価コードで再採点した。

```bash
bundle=knowledge/runs/run-i3478-m5-thinking-tool-val848
export PYTHONPATH="$PWD"
.venv/bin/python "$bundle/verify_report.py" "$M5_ARTIFACT_DIR" "$M4_ARTIFACT_DIR" "$CONTEXT_REPORT"
```

照合は SHA-256、848件の候補順、入力・質問・教師、視覚トークン数、seed、入力長、生成枠、思考終了と停止 ID を検査する。両モデルの指標は生出力から再計算し、保存値と照合する。運用ログと生出力は Drive に保存した。実行時間、GPU 使用率、スケジューラと形式エラーの記録は [M5 の実行ノード](../../nodes/event_vlm/000037-run-i3478-m5-thinking-tool-val848.md)、由来別の指標は [M4 と M5 の比較](../../nodes/event_vlm/000038-group-i3478-m5-event-vlm-a0.md) にある。
