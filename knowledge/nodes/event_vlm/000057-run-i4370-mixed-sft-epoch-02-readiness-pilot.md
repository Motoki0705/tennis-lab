---
id: run-i4370-mixed-sft-epoch-02-readiness-pilot
type: run
task: event_vlm
sequence: 57
recorded_at: '2026-12-12'
title: 固定 val pilot の混合 SFT epoch-02
issue: 4370
provider: codex
date: '2026-12-12'
status: done
config:
  commit: 8389c69e4de94feca9bfbaa869b4a58a27ccd24f
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  evaluation_spec: event_vlm.rl_readiness.v1
  generation_profile: event_vlm.rl_readiness.generation.v1
  model_files_sha256: 68c8cba2640b0b9563977b51d00c6351cca55a336f14b746f88d292492ab149b
  directory_files_sha256: 5f34044b9dca180041e1b8c0ffd89e4e44acd3646cd93e046a9ed1bae5296d74
  checkpoint_sha256: f3e51cd6d2b3e8c9da753f43c69713be1f42da1c508ca4e3b6b82207c5471bda
  manifest_sha256: 3afa4d5f679a308a9ccf939654a2a5ec553c057c22eb6854e04837a208401c36
  question_ids_sha256: 28ff995d5c7d28951ff79121b3f00c2e706e1d2cdff90d5b55554e47bf4fc6b4
  split: val
  subset: pilot
  samples_per_question: 64
  seed: 0
  question_batch_size: 2
  run_id: 20261211T142748Z-6200
  lsf_job_id: 4303
  started_at: '2026-12-11T15:16:44Z'
  ended_at: '2026-12-11T16:01:09Z'
metrics:
  generation_wall_seconds: 1576.3434548920486
  entropy_wall_seconds: 1023.2680790999439
  scoring_wall_seconds: 10.779275852022693
  workload_wall_seconds: 2665
  generated_tokens: 6010870
  truncated_completions: 4359
  completions: 7168
  generation_peak_vram_mib: 80613
  generation_kv_capacity_tokens: 1357531
  generation_sampled_peak_kv_pct: 22.8
  generation_model_load_seconds: 3.949122
  entropy_model_load_seconds: 4.910802501952276
  entropy_peak_allocated_bytes: 10291277312
  pass_at_1: 0.23325892857142858
  pass_at_64: 0.7410714285714286
  zero_variance_rate: 0.2845982142857143
artifacts:
  run_dir: knowledge/runs/run-i4370-mixed-sft-epoch-02-readiness-pilot
  summary: knowledge/runs/run-i4370-mixed-sft-epoch-02-readiness-pilot/summary.json
  drive_record: operations/meiji-ia/rl-readiness-4370/20261211T142748Z-6200
  drive_outputs:
  - outputs/event_vlm/rl-readiness/pilot-sft-batch2/20261211T142748Z-6200/epoch-02
parents:
- run-i3696-m2-mixed-lora-train
- run-i4370-m2-readiness-pilot-batch2
relations: []
papers: []
tags:
- rl-readiness
- pilot
summary_impact: none
repro:
  commit: 8389c69e4de94feca9bfbaa869b4a58a27ccd24f
  command: bash src/tasks/event_vlm/rl_readiness/meiji_ia.sh --subset pilot --question-batch-size 2 --checkpoint "/hpc_share/$USER/eval-3585/preparation/mixed-3696/merged/epoch-02"
    --expected-model-files-sha256 5f34044b9dca180041e1b8c0ffd89e4e44acd3646cd93e046a9ed1bae5296d74
---

## 観測

混合 SFT #3696 の epoch-02 を meiji-ia の A100 80 GB 排他ジョブ 4303 で計測した。固定 val pilot の A1 64問・DB QA 48問を各64件、seed 0・2問同時投入で生成し、同じジョブで entropy と採点を完了した。ベースと統合重みの合成 digest は #3696 の保存値に一致し、実行には照合済みディレクトリの pin を渡した。

生成は1,576.34秒で、6,010,870 token、打ち切り4,359/7,168件（60.81%）。vLLM モデルロード3.95秒、VRAM ピーク80,613 MiB、KV cache の容量1,357,531 token、使用率の観測最大22.8%。entropy は1,023.27秒で、HF モデルロード4.91秒を含む。PyTorch の割り当てピークは9.58 GiB。採点は10.78秒だった。

A1 完全一致・DB QA 正誤を合わせた pass@1 は23.33%、pass@64 は74.11%、階層報酬 zero-variance rate は28.46%。全6指標と補助指標のクラスタ bootstrap 区間、採点モード・問種別の分母は [pilot の採点要約](../../runs/run-i4370-mixed-sft-epoch-02-readiness-pilot/summary.json) にある。

## 考察と再現

固定112問、単一 seed の観測。4モデルの比較と全 val の所要時間の判断は [pilot 集約](000059-group-i4370-readiness-pilot.md) にまとめた。この checkpoint 単体で RL 初期値の採用判断は変更しない。指定 commit の workload を LSF で実行し、Drive の運用記録とモデル別の工程記録・生成・entropy・採点成果物で照合できる。[meiji-ia の実行手順](../../../src/tasks/event_vlm/rl_readiness/README.md)
