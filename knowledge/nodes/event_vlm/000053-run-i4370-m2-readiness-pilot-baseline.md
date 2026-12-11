---
id: run-i4370-m2-readiness-pilot-baseline
type: run
task: event_vlm
sequence: 53
recorded_at: '2026-12-11'
title: 固定 val pilot の未学習 M2 基準計測
issue: 4370
provider: codex
date: '2026-12-11'
status: done
config:
  commit: 406cb3e61fd9954f505c230c2f72a2d86644b3dc
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  evaluation_spec: event_vlm.rl_readiness.v1
  generation_profile: event_vlm.rl_readiness.generation.v1
  model_files_sha256: 8a380278d0e2dd4ed030869add6de07df161a4b77275a533b29ac488fc878f45
  manifest_sha256: 3afa4d5f679a308a9ccf939654a2a5ec553c057c22eb6854e04837a208401c36
  question_ids_sha256: 28ff995d5c7d28951ff79121b3f00c2e706e1d2cdff90d5b55554e47bf4fc6b4
  split: val
  subset: pilot
  samples_per_question: 64
  seed: 0
  question_batch_size: 1
  run_id: 20261211T104737Z-c4fd
  lsf_job_id: 4298
  resume_of: 20261211T104309Z-f195
metrics:
  generation_wall_seconds: 2174.50
  entropy_wall_seconds: 1272.66
  scoring_wall_seconds: 22.34
  generated_tokens: 7266102
  truncated_completions: 6911
  completions: 7168
  generation_peak_vram_mib: 78059
  generation_kv_capacity_tokens: 1357531
  generation_sampled_peak_kv_pct: 14.9
  generation_model_load_seconds: 4.316621
  entropy_model_load_seconds: 12.420491
  entropy_peak_allocated_bytes: 11519767040
  entropy_direct_max_abs_error_nats: 0.0000019073486328125
  lsf_seconds: 3556
artifacts:
  run_dir: knowledge/runs/run-i4370-m2-readiness-pilot-baseline
  summary: knowledge/runs/run-i4370-m2-readiness-pilot-baseline/summary.json
  drive_record: operations/meiji-ia/rl-readiness-4370/20261211T104737Z-c4fd
  drive_outputs:
  - outputs/event_vlm/rl-readiness/pilot-m2-baseline/20261211T104737Z-c4fd
parents: []
relations: []
papers: []
tags:
- rl-readiness
- pilot
summary_impact: none
---

## 観測

meiji-ia の A100 80 GB 排他で A1 64問・DB QA 48問に各64件を生成した。順次投入した基準 pilot で、生成は3工程の壁時計時間の62.7%を占めた。vLLM の KV cache 使用率は1秒間隔1,981点の観測最大が14.9%だった。容量は1,357,531 token、3,480ブロック。モデルロード4.32秒を含む vLLM 初期化は50.72秒、生成器から vLLM を呼んでいた時間は2,024.66秒だった。

打ち切りは6,911/7,168件（96.41%）。そのまま全件を HF で teacher forcing し、PyTorch の VRAM ピークは割り当て10.73 GiB、予約11.64 GiBだった。固定 smoke 4問のサンプル番号0（計4,096位置）を同じ hidden state の直接 softmax と照合した。最大絶対差は1.91×10⁻⁶ natsで、絶対許容値0.001 nats以内だった。再計算と照合の追加時間4.77秒は entropy の工程時間に含まれる。

A1 完全一致と DB QA 正誤を合わせた pass@1 は0.405%、pass@64 は10.71%、階層報酬の zero-variance rate は78.01%。全6指標、補助指標と区間は [pilot 指標 JSON](../../runs/run-i4370-m2-readiness-pilot-baseline/summary.json) に保存した。生成、entropy、採点の各行ファイルは Drive に保存した。

## 考察

生成の所要と KV cache の観測使用率から、問ごとの seed、テンプレート、N=64 を維持した上で、複数問を同時投入する効果を測る。未学習 M2 の基準値であり、モデル選択は混合 SFT 3点を含めた比較後に判断する。現時点の採用判断は維持する。

## 再現

Drive の運用記録に LSF の `command.sh` と終端状態、成果物に固定 manifest、`baseline.sh`、計測用 Python 2本と `instrumentation.SHA256SUMS` を保存した。生成条件と採点は指定 commit の実装を使用した。先行の LSF 4297 では生成計測ラッパーが vLLM の子プロセスで再実行されて停止した。起動処理を修正した4298を別試行として実行し、GPU枠には4297の90秒と4298の3,556秒を計上した。
