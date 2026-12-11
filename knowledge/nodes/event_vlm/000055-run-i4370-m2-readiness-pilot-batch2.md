---
id: run-i4370-m2-readiness-pilot-batch2
type: run
task: event_vlm
sequence: 55
recorded_at: '2026-12-11'
title: 固定 val pilot の未学習 M2 2問同時投入
issue: 4370
provider: codex
date: '2026-12-11'
status: done
config:
  commit: 8389c69e4de94feca9bfbaa869b4a58a27ccd24f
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
  question_batch_size: 2
  run_id: 20261211T132346Z-ee32
  lsf_job_id: 4302
metrics:
  generation_wall_seconds: 1701.3533175420016
  entropy_wall_seconds: 1137.1918392609805
  scoring_wall_seconds: 10.409840640844777
  generated_tokens: 7269633
  truncated_completions: 6918
  completions: 7168
  generation_peak_vram_mib: 79345
  generation_kv_capacity_tokens: 1357531
  generation_sampled_peak_kv_pct: 24.7
  generation_model_load_seconds: 4.095372
  entropy_model_load_seconds: 6.964776094071567
  entropy_peak_allocated_bytes: 11519870464
  entropy_direct_max_abs_error_nats: 0.0000026226043701171875
  equal_token_sequences: 177
  lsf_seconds: 2947
artifacts:
  run_dir: knowledge/runs/run-i4370-m2-readiness-pilot-batch2
  summary: knowledge/runs/run-i4370-m2-readiness-pilot-batch2/summary.json
  comparison: knowledge/runs/run-i4370-m2-readiness-pilot-batch2/baseline-comparison.json
  paired_comparison: knowledge/runs/run-i4370-m2-readiness-pilot-batch2/paired-comparison.json
  drive_record: operations/meiji-ia/rl-readiness-4370/20261211T132346Z-ee32
  drive_outputs:
  - outputs/event_vlm/rl-readiness/pilot-m2-batch2/20261211T132346Z-ee32
parents:
- run-i4370-m2-readiness-pilot-baseline
- run-i4370-m2-readiness-pilot-batched
relations: []
papers: []
tags:
- rl-readiness
- pilot
summary_impact: none
---

## 観測

meiji-ia の A100 80 GB 排他ジョブで、固定 pilot の A1 64問・DB QA 48問に各64件を生成し、entropy と採点を完了した。生成は1問投入の2,174.50秒から1,701.35秒に21.76%短縮した。vLLM のモデルロードは4.10秒、ロードを含む初期化は48.21秒、VRAM ピークは79,345 MiB。KV cache の容量は1,357,531 token、使用率は1秒間隔1,532点で観測した最大が24.7%だった。

出力は7,269,633 token、打ち切り6,918/7,168件（96.51%）。entropy は1,137.19秒で、HF モデルロード6.96秒を含む。PyTorch の割り当てピークは10.73 GiB。固定4 completion を直接 softmax と照合した最大絶対差は2.62×10⁻⁶ nats。採点は10.41秒。工程時間と成果物を Drive と照合した。

## 前後比較

1問投入と2問投入の全7,168件を質問ID・サンプル番号で揃えた。全112問の prompt token 列の digest と長さ、モデル digest、生成条件 v1、問別 seed の導出、ソフトウェア版が一致した。生成 token 列と保存テキストは177件、終了理由は6,779件で一致した。生成列が変わった6,991件の共通接頭部分は平均191.41 tokenだった。同じ seed で列が変わった原因として、vLLM のバッチ構成と GPU 演算上の差が考えられる。[vLLM の再現性仕様](https://docs.vllm.ai/en/latest/usage/reproducibility/)

| 指標 | 1問投入 | 2問投入 | 対応付き差の95%区間 |
| --- | ---: | ---: | ---: |
| pass@1 | 0.405% | 0.377% | −0.118〜0.061ポイント |
| pass@64 | 10.71% | 9.82% | −4.24〜1.89ポイント |
| Cover@0.05 | 2.68% | 1.79% | −2.75〜0.00ポイント |
| 全回答 entropy | 0.13018 nats | 0.12455 nats | −0.02327〜0.01008 nats |
| 全 token entropy | 0.38239 nats | 0.38227 nats | −0.00241〜0.00205 nats |
| 階層報酬 zero-variance | 78.01% | 79.13% | −1.68〜4.17ポイント |

上表は A1 完全一致・DB QA 正誤の集計。1問投入と2問投入の95%クラスタ bootstrap 区間は、採点モードと補助指標を含む比較対象79項目で重なった。対応付きの比較は、両方式で同じクリップ・試合ポイントを2,000回再標本化した。全体の20指標で、差の95%区間がゼロを含んだ。全 Cover 閾値、思考部と回答部の entropy、有効回答率の区間は [前後比較 JSON](../../runs/run-i4370-m2-readiness-pilot-batch2/baseline-comparison.json) と [対応付き区間](../../runs/run-i4370-m2-readiness-pilot-batch2/paired-comparison.json) を参照。

## 考察

2問投入は、未学習 M2 の単一 seed、112問・45クラスタで生成の短縮と指標の整合を確認できた。4問投入の pass@64 では対応付き区間がゼロを下回ったため、残る3モデルの pilot と評価 CLI の既定は2問投入を使う。この結果は実行設定の判断に使い、RL 初期値の採用判断は維持する。問種別は [pilot 指標 JSON](../../runs/run-i4370-m2-readiness-pilot-batch2/summary.json) に保存した。

## 再現

Drive の運用記録と [meiji-ia の実行手順](../../../src/tasks/event_vlm/rl_readiness/README.md) を参照し、指定 commit で workload に `--subset pilot --question-batch-size 2 --verify-direct` を渡す。対応付き比較に使った採点行と entropy 行は、1問投入と2問投入の各 Drive 出力にある。
