---
id: run-i4370-m2-readiness-pilot-batched
type: run
task: event_vlm
sequence: 54
recorded_at: '2026-12-11'
title: 固定 val pilot の未学習 M2 4問並列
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
  question_batch_size: 4
  run_id: 20261211T121354Z-d8b2
  lsf_job_id: 4300
  resume_of: 20261211T120649Z-7706
metrics:
  generation_wall_seconds: 1540.6481465951074
  entropy_wall_seconds: 1126.3790215780027
  scoring_wall_seconds: 10.525398032041267
  generated_tokens: 7271357
  truncated_completions: 6916
  completions: 7168
  generation_peak_vram_mib: 80373
  generation_kv_capacity_tokens: 1357531
  generation_sampled_peak_kv_pct: 47.2
  generation_model_load_seconds: 3.981219
  entropy_model_load_seconds: 6.704626891994849
  entropy_peak_allocated_bytes: 11519870464
  entropy_direct_max_abs_error_nats: 0.00000286102294921875
  equal_token_sequences: 181
  lsf_seconds: 2776
artifacts:
  run_dir: knowledge/runs/run-i4370-m2-readiness-pilot-batched
  summary: knowledge/runs/run-i4370-m2-readiness-pilot-batched/summary.json
  comparison: knowledge/runs/run-i4370-m2-readiness-pilot-batched/baseline-comparison.json
  paired_comparison: knowledge/runs/run-i4370-m2-readiness-pilot-batched/paired-comparison.json
  drive_record: operations/meiji-ia/rl-readiness-4370/20261211T121354Z-d8b2
  drive_outputs:
  - outputs/event_vlm/rl-readiness/pilot-m2-optimized/20261211T121354Z-d8b2
parents:
- run-i4370-m2-readiness-pilot-baseline
relations: []
papers: []
tags:
- rl-readiness
- pilot
summary_impact: none
---

## 観測

meiji-ia の A100 80 GB 排他ジョブで、固定 pilot の A1 64問・DB QA 48問を各64件生成し、同じジョブで entropy 計算と採点を完了した。vLLM に4問ずつ投入し、生成は2,174.50秒から1,540.65秒へ29.15%短くなった。vLLM のモデルロードは3.98秒、ロードを含む初期化は47.12秒。キャッシュ容量1,357,531 token、3,480ブロックで、KV cache 使用率は1秒間隔1,356点の観測最大47.2%。打ち切りは6,916/7,168件（96.48%）だった。

HF モデルロード6.70秒を含む entropy の工程は1,126.38秒。PyTorch の割り当てピークは10.73 GiB。固定4 completion を chunk なしの直接 softmax と照合した最大絶対差は2.86×10⁻⁶ natsだった。採点は10.53秒。Drive から工程時間と採点要約を照合して取得し、生成行ファイルの SHA-256 は `run_stats.json` と一致した。

## 前後比較

同じ seed の全7,168件を質問ID・サンプル番号で揃えた。全112問で入力 prompt token 列の digest と長さが一致し、生成条件 v1・モデル digest・ソフトウェア版も一致した。生成 token 列と保存テキストは181件、終了理由は6,801件で一致した。列が変わった6,987件の共通接頭部分の平均は184.28 token。1問から最大4問に変えた際のバッチ構成と GPU 演算の変化が、同じ seed で列が変わった原因として考えられる。vLLM の再現性の条件と整合する。[vLLM の再現性仕様](https://docs.vllm.ai/en/latest/usage/reproducibility/)

下表は A1 完全一致・DB QA 正誤を合わせた値と95%クラスタ bootstrap 区間。全採点モード・補助指標では両側の区間が得られた76項目すべてで区間が重なった。残る3項目は片側の区間を推定できなかった。全 Cover 閾値と分母は [前後比較 JSON](../../runs/run-i4370-m2-readiness-pilot-batched/baseline-comparison.json) に保存した。

| 指標 | 1問投入 | 4問投入 |
| --- | ---: | ---: |
| pass@1 | 0.405% [0.152, 0.717] | 0.237% [0.077, 0.391] |
| pass@64 | 10.71% [4.95, 16.41] | 7.14% [2.30, 11.48] |
| Cover@0.05 | 2.68% [0.00, 6.62] | 1.79% [0.00, 3.79] |
| 全回答 entropy (nats) | 0.13018 [0.09924, 0.16379] | 0.12327 [0.09389, 0.15325] |
| 全 token entropy (nats) | 0.38239 [0.36868, 0.39525] | 0.38268 [0.36843, 0.39599] |
| 階層報酬 zero-variance | 78.01% [72.17, 83.41] | 78.13% [72.63, 83.40] |

## 考察

両方式に同じクリップ・試合ポイントの再標本化を適用した差の95%区間では、pass@64 の差は −3.57ポイント [−6.96, −0.86]、有効回答率の差は −0.265ポイント [−0.505, −0.016] だった。1回以上正解した設問は12問から8問に減り、差の4問は DB QA だった。pass@1 や全回答 entropy・全 token entropy・階層報酬 zero-variance の差の区間はゼロを含んだ。質問112件・45クラスタ、seed 0での [対応付き bootstrap](../../runs/run-i4370-m2-readiness-pilot-batched/paired-comparison.json) には、単独の区間比較より明確な pass@64 低下が出た。混合 SFT 3点に使う投入数を決める前に、2問投入を同じ pilot で測る。現時点の採用判断は維持する。

## 再現

Drive の運用記録と [meiji-ia の実行手順](../../../src/tasks/event_vlm/rl_readiness/README.md) を参照し、指定 commit で workload に `--subset pilot --verify-direct` を渡す。先行の4299は vLLM 0.34.0 が返す内部IDと元のIDの対応で停止した。ID対応を修正して4300を実行し、両試行の163秒と2,776秒を GPU 枠に計上した。
