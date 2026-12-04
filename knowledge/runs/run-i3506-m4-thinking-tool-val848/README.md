# M4 の submit_contact による val 全件評価

実行 HEAD は `eef420eb313c09f2b74333edd58f40a506b0ae0a`。meiji-ia の A100 を `-n 1` で排他確保し、監視ラッパーは既存 venv の Python 3.11.15 で起動した。評価用の vLLM 0.34.0、val 専用梱包、重みのキャッシュは #3388・#3474 と同じ作業ルートを使った。実際の SamplingParams と構造化出力の設定は [非思考](nonthinking-run.json) と [思考](thinking-run.json) に記録した。

## 実行条件

再現時は固定 HEAD の checkout で、[meiji-ia の環境と LSF 投入手順](../../../.agents/skills/tennis-meiji-ia/references/jobs.md)に沿ってジョブを起動する。`TENNIS_MEIJI_IA_ROOT` は `/hpc_share/$USER/eval-3388`。環境を読み込んだ後の評価コマンドは次のとおり。

```bash
root="$TENNIS_MEIJI_IA_ROOT"
val="$root/data/val"
export HF_HOME="$root/cache/hf-home" HF_HUB_CACHE="$root/cache/hf" HF_HUB_OFFLINE=1
export HF_MODULES_CACHE="$root/cache/vllm-modules"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="$root/cache/vllm"
"$root/vllm-venv/bin/python" -m src.tasks.event_vlm.evaluation run \
  --split val --dataset "$val/event-vlm-sft-v1" --inputs "$val" \
  --sha256 e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db \
  --cache "$HF_HUB_CACHE" --model M4 --engine vllm --answer-format tool_call \
  --batch-size 8 --max-num-batched-tokens 16384 --max-length 8192 \
  --max-new-tokens 1024 --output "$OUTPUT_DIR"
```

思考では `--batch-size 32 --max-num-batched-tokens 8192 --max-length 73728 --max-new-tokens 65536 --enable-thinking --seed 0` を使う。本番前検証では各条件に `--limit 4` を加える。各予測の書き込みをその場で確定し、生出力と実行要求は実行中から Drive の `progress/` に保存した。中断から再開する場合は一致する実行要求と逐次保存分を復元し、同じコマンドに `--resume` を指定する。今回の2本の本番ではどちらも `resumed_predictions=0` だった。

## 成果物の照合と再採点

[検証入力](verification-inputs.json)に、4つの実行と3つの比較元について Drive のパスとファイルごとの SHA-256 を保存した。`ARTIFACT_ROOT` の下に `runs` と `references` の各キーと同じ名前のディレクトリを作り、`sha256` のファイルを揃える。`status.json` と `command.sh` は各 `drive_record`、残りは `drive_output` から取得する。各実行の生出力やフレーム素材は Drive で管理する。

評価時と同じソースから、保存済み生出力を厳格再採点し、4件ずつの本番前検証、両条件の全848件、比較元の候補・入力・教師を照合する。思考では停止 ID、思考終了直後の改行2つ、候補ごとの seed、全候補の生成予算も検査する。再採点は GPU やモデル重みを読み込まない。

```bash
export PYTHONPATH="$PWD"
.venv/bin/python knowledge/runs/run-i3506-m4-thinking-tool-val848/verify_report.py "$ARTIFACT_ROOT"
```

由来別の指標と比較の条件は [val全件の比較](../../nodes/event_vlm/000032-group-i3506-m4-submit-contact-val848.md) に記録した。
