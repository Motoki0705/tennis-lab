---
id: run-i4370-mixed-sft-epoch-01-readiness-pilot
type: run
task: event_vlm
sequence: 56
recorded_at: '2026-12-12'
title: 固定 val pilot の混合 SFT epoch-01
issue: 4370
provider: codex
date: '2026-12-11'
status: done
config:
  commit: 8389c69e4de94feca9bfbaa869b4a58a27ccd24f
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  evaluation_spec: event_vlm.rl_readiness.v1
  generation_profile: event_vlm.rl_readiness.generation.v1
  model_files_sha256: 4aa7d1ace631b8c09560e5f4c3ee0efc4ceedb5710967c7de1ec71c7b47ee913
  directory_files_sha256: 99ff91fcb34d673f172b66da7762e23d9376147b9334e847573ca68257a7d43e
  checkpoint_sha256: 1d16819aa226f82af43ce3dc74b4a842c16d93e6f65eb205b15fd68c60cbf8e8
  manifest_sha256: 3afa4d5f679a308a9ccf939654a2a5ec553c057c22eb6854e04837a208401c36
  question_ids_sha256: 28ff995d5c7d28951ff79121b3f00c2e706e1d2cdff90d5b55554e47bf4fc6b4
  split: val
  subset: pilot
  samples_per_question: 64
  seed: 0
  question_batch_size: 2
  run_id: 20261211T142748Z-6200
  lsf_job_id: 4303
  started_at: '2026-12-11T14:30:37Z'
  ended_at: '2026-12-11T15:16:44Z'
metrics:
  generation_wall_seconds: 1619.2680068009067
  entropy_wall_seconds: 1078.3813415309414
  scoring_wall_seconds: 11.428963721962646
  workload_wall_seconds: 2767
  generated_tokens: 6508590
  truncated_completions: 5286
  completions: 7168
  generation_peak_vram_mib: 79377
  generation_kv_capacity_tokens: 1357531
  generation_sampled_peak_kv_pct: 25.2
  generation_model_load_seconds: 3.951219
  entropy_model_load_seconds: 5.912829373963177
  entropy_peak_allocated_bytes: 10291277312
  pass_at_1: 0.12974330357142858
  pass_at_64: 0.6696428571428571
  zero_variance_rate: 0.37388392857142855
artifacts:
  run_dir: knowledge/runs/run-i4370-mixed-sft-epoch-01-readiness-pilot
  summary: knowledge/runs/run-i4370-mixed-sft-epoch-01-readiness-pilot/summary.json
  drive_record: operations/meiji-ia/rl-readiness-4370/20261211T142748Z-6200
  drive_outputs:
  - outputs/event_vlm/rl-readiness/pilot-sft-batch2/20261211T142748Z-6200/epoch-01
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
  command: bash src/tasks/event_vlm/rl_readiness/meiji_ia.sh --subset pilot --question-batch-size 2 --checkpoint "/hpc_share/$USER/eval-3585/preparation/mixed-3696/merged/epoch-01"
    --expected-model-files-sha256 99ff91fcb34d673f172b66da7762e23d9376147b9334e847573ca68257a7d43e
---

## 観測

混合 SFT #3696 の epoch-01 を meiji-ia の A100 80 GB 排他ジョブ 4303 で計測した。固定 val pilot の A1 64問・DB QA 48問を各64件、seed 0・2問同時投入で生成し、同じジョブで entropy と採点を完了した。ベースと統合重みの合成 digest は #3696 の保存値に一致し、実行には照合済みディレクトリの pin を渡した。

生成は1,619.27秒で、6,508,590 token、打ち切り5,286/7,168件（73.74%）。vLLM モデルロード3.95秒、VRAM ピーク79,377 MiB、KV cache の容量1,357,531 token、使用率の観測最大25.2%。entropy は1,078.38秒で、HF モデルロード5.91秒を含む。PyTorch の割り当てピークは9.58 GiB。採点は11.43秒だった。

A1 完全一致・DB QA 正誤を合わせた pass@1 は12.97%、pass@64 は66.96%、階層報酬 zero-variance rate は37.39%。全6指標と補助指標のクラスタ bootstrap 区間、採点モード・問種別の分母は [pilot の採点要約](../../runs/run-i4370-mixed-sft-epoch-01-readiness-pilot/summary.json) にある。

## 考察と再現

固定112問、単一 seed の観測。4モデルの比較と全 val の所要時間の判断は [pilot 集約](000059-group-i4370-readiness-pilot.md) にまとめた。この checkpoint 単体で RL 初期値の採用判断は変更しない。指定 commit の workload を LSF で実行し、Drive の運用記録とモデル別の工程記録・生成・entropy・採点成果物で照合できる。[meiji-ia の実行手順](../../../src/tasks/event_vlm/rl_readiness/README.md)
