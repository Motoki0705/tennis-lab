---
id: run-i3388-m4-thinking-throughput
type: run
task: event_vlm
sequence: 15
recorded_at: '2026-12-04'
title: M4思考の連続バッチとGPU・CPU使用率の計測
issue: 3388
provider: codex
date: '2026-12-04'
status: done
summary_impact: none
config:
  dataset: event-vlm-sft-v1
  split: val
  candidate_pool: 784
  excluded_pilot_candidates: 64
  model: Qwen/Qwen3.8-27B
  revision: 37561816e66b5b9153b1b64c10968c18c1e6f4a0
  dtype: bfloat16
  vllm: 0.34.0
  thinking_effort: xhigh
  max_new_tokens: 65536
  max_model_len: 69632
  base_seed: 0
  engine_request_slots: 64
  input_decode_workers: 8
  lsf_cpus: 1
metrics:
  lsf_running_seconds: 2763
  lsf_pending_seconds: 1710
  logical_cpu_affinity: 40
  load_seconds_mtp_off: 460.76841482997406
  load_seconds_mtp_on: 78.10630517709069
  recommended_concurrency: 24
  recommended_batched_tokens: 8192
  recommended_mtp: false
  recommended_generated_tokens_per_second: 478.3333143051672
  estimated_val_seconds_at_3501_mean_length: 12107.878982683258
  conditions:
  - concurrency: 16
    batched_tokens: 16384
    mtp: false
    measured_seconds: 289.9785762890242
    generated_tokens_per_second: 348.6326517419574
    samples_per_second: 0.027588244974436765
    finished: 8
    gpu_busy_pct: 100
    memory_access_active_pct: 90.47586206896551
    power_w: 297.7087206896552
    engine_cpu_cores: 0.14121658283366706
    frontend_cpu_cores: 0.05199674973161715
    frame_decode_cpu_cores: 0.030233320247982177
    engine_single_thread_cores_p95: 0.13849606473120937
    running_median: 16
    waiting_p95: 0
    kv_ratio_p95: 0.48888888888888893
    kv_ratio_max: 0.5111111111111111
    preemptions: 0
    draft_tokens: 0
    accepted_draft_tokens: 0
  - concurrency: 24
    batched_tokens: 16384
    mtp: false
    measured_seconds: 289.98239103192464
    generated_tokens_per_second: 462.18323644777786
    samples_per_second: 0.04483030832920061
    finished: 13
    gpu_busy_pct: 100
    memory_access_active_pct: 87.2551724137931
    power_w: 297.8574689655172
    engine_cpu_cores: 0.15276523448802837
    frontend_cpu_cores: 0.06875299202117818
    frame_decode_cpu_cores: 0.04137592591847788
    engine_single_thread_cores_p95: 0.3352293309487411
    running_median: 24
    waiting_p95: 0
    kv_ratio_p95: 0.6864197530864198
    kv_ratio_max: 0.7012345679012346
    preemptions: 0
    draft_tokens: 0
    accepted_draft_tokens: 0
  - concurrency: 24
    batched_tokens: 16384
    mtp: true
    measured_seconds: 214.9575249439804
    generated_tokens_per_second: 482.21154401090774
    samples_per_second: 0.032564572939813366
    finished: 7
    gpu_busy_pct: 100
    memory_access_active_pct: 81.0093023255814
    power_w: 299.90317674418606
    engine_cpu_cores: 0.13395453657594733
    frontend_cpu_cores: 0.04793732278996134
    frame_decode_cpu_cores: 0.028288601543885086
    engine_single_thread_cores_p95: 0.5324638217874804
    running_median: 24
    waiting_p95: 1
    kv_ratio_p95: 0.9912023460410557
    kv_ratio_max: 1
    preemptions: 10
    draft_tokens: 59097
    accepted_draft_tokens: 44550
  - concurrency: 24
    batched_tokens: 8192
    mtp: false
    measured_seconds: 214.97143712302204
    generated_tokens_per_second: 478.3333143051672
    samples_per_second: 0.018607123130087805
    finished: 4
    gpu_busy_pct: 100
    memory_access_active_pct: 88.42790697674418
    power_w: 297.54608837209304
    engine_cpu_cores: 0.1310331934198774
    frontend_cpu_cores: 0.02977962759685082
    frame_decode_cpu_cores: 0.014786981301059435
    engine_single_thread_cores_p95: 0.1187152218439034
    running_median: 24
    waiting_p95: 0
    kv_ratio_p95: 0.6938271604938271
    kv_ratio_max: 0.6987654320987654
    preemptions: 0
    draft_tokens: 0
    accepted_draft_tokens: 0
  - concurrency: 24
    batched_tokens: 8192
    mtp: true
    measured_seconds: 214.9486253639916
    generated_tokens_per_second: 483.6644096883626
    samples_per_second: 0.018609097840130148
    finished: 4
    gpu_busy_pct: 100
    memory_access_active_pct: 81.05607476635514
    power_w: 299.15139719626166
    engine_cpu_cores: 0.12416538171214818
    frontend_cpu_cores: 0.02888112329194748
    frame_decode_cpu_cores: 0.014932482338813297
    engine_single_thread_cores_p95: 0.4048220978572021
    running_median: 24
    waiting_p95: 2
    kv_ratio_p95: 0.9882697947214076
    kv_ratio_max: 1
    preemptions: 9
    draft_tokens: 59077
    accepted_draft_tokens: 44880
  - concurrency: 32
    batched_tokens: 16384
    mtp: false
    measured_seconds: 289.9893446430797
    generated_tokens_per_second: 576.6694642033315
    samples_per_second: 0.04138083078455748
    finished: 12
    gpu_busy_pct: 100
    memory_access_active_pct: 88.3103448275862
    power_w: 299.11122068965517
    engine_cpu_cores: 0.15761994162601628
    frontend_cpu_cores: 0.06669378707931843
    frame_decode_cpu_cores: 0.039112301932886444
    engine_single_thread_cores_p95: 0.326119063127113
    running_median: 32
    waiting_p95: 0
    kv_ratio_p95: 0.9654320987654321
    kv_ratio_max: 0.980246913580247
    preemptions: 0
    draft_tokens: 0
    accepted_draft_tokens: 0
  - concurrency: 8
    batched_tokens: 16384
    mtp: false
    measured_seconds: 289.9922437199857
    generated_tokens_per_second: 194.38795768079717
    samples_per_second: 0.02413857663986057
    finished: 7
    gpu_busy_pct: 100
    memory_access_active_pct: 91.77241379310345
    power_w: 299.39996551724136
    engine_cpu_cores: 0.14071506690535474
    frontend_cpu_cores: 0.04341305861213888
    frame_decode_cpu_cores: 0.024859739603798104
    engine_single_thread_cores_p95: 0.1286396231260259
    running_median: 8
    waiting_p95: 0
    kv_ratio_p95: 0.23209876543209873
    kv_ratio_max: 0.23703703703703705
    preemptions: 0
    draft_tokens: 0
    accepted_draft_tokens: 0
repro:
  commit: 47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  command: bash -c 'exec bash "$TENNIS_MEIJI_IA_ROOT/preparation/m4-profile-47702d3ea4e6/workload.sh"'
artifacts:
  run_dir: knowledge/runs/run-i3388-m4-thinking-throughput
  drive_record: operations/meiji-ia/event-vlm-a0/20261204T051122Z-6c85
  drive_outputs:
  - outputs/event_vlm/evaluate/a0-profile/20261204T051122Z-6c85/M4-thinking-profile
parents:
- run-i3388-m4-thinking-stream
papers: []
---

同じ規定入力のM4思考で、meiji-iaのA100排他LSF 3514（run `20261204T051122Z-6c85`）を使いました。実行2,763秒、待機1,710秒です。先行3501の64件を外したvalの候補784件を固定順に流し、ウォームアップ後に215秒または290秒を測りました。CUDA graph、prefix caching、chunked prefillを有効にし、同時数とバッチ上限を同じモデル読み込みで比較しました。MTPありは同じジョブで別のエンジンを初期化しました。 [投入条件](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7402131912)

| 同時件数 | バッチ上限 | MTP | token/秒 | 件/秒 | GPU稼働率 | メモリアクセス活動率 | CPU Engine／入力／抽出 | KV p95 | 押し出し |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 8 | 16,384 | なし | 194.39 | 0.02414 | 100% | 91.8% | 14.1%／4.3%／2.5% | 23.2% | 0 |
| 16 | 16,384 | なし | 348.63 | 0.02759 | 100% | 90.5% | 14.1%／5.2%／3.0% | 48.9% | 0 |
| 24 | 16,384 | なし | 462.18 | 0.04483 | 100% | 87.3% | 15.3%／6.9%／4.1% | 68.6% | 0 |
| 32 | 16,384 | なし | 576.67 | 0.04138 | 100% | 88.3% | 15.8%／6.7%／3.9% | 96.5% | 0 |
| 24 | 8,192 | なし | 478.33 | 0.01861 | 100% | 88.4% | 13.1%／3.0%／1.5% | 69.4% | 0 |
| 24 | 16,384 | あり | 482.21 | 0.03256 | 100% | 81.0% | 13.4%／4.8%／2.8% | 99.1% | 10 |
| 24 | 8,192 | あり | 483.66 | 0.01861 | 100% | 81.1% | 12.4%／2.9%／1.5% | 98.8% | 9 |

件/秒は窓内の完了件数を数えています。比較した窓で完了したのは4〜13件で、進行中の生成を含むtoken/秒を速度の比較に使いました。CPUは1論理CPUを100%とする平均値で、抽出スレッドは入力プロセスの内数です。待機要求のp95はMTPなしで0、MTPありで1〜2件でした。

### 律速と本番候補

GPUカーネル稼働率は全条件で100%、カードの平均電力は約297.5〜299.9Wでした。同時8件から24件・8,192にすると、1ステップの平均は約41msから50msとなり、生成量は194.39から478.33 token/秒に増えました。入力プロセスの平均は0.03〜0.07論理CPU、Engine Coreの平均は0.12〜0.16論理CPU。主な制約はGPU上のデコードと、同時数を増やしたときのKV容量でした。持続的なCPU飽和は観測されませんでした。

`-n 1` の実行中にaffinityは40論理CPU、cgroup v1のCPU quotaは無制限と記録しました。ジョブは `OMP_NUM_THREADS=1` を設定しており、同ホストでこの設定を付け外しすると `nproc` は1と40を返しました。GPMが利用できず、SM占有率とHBM帯域占有率は測定できませんでした。NVMLの稼働率とメモリアクセス活動率は、それぞれカーネル実行とデバイスメモリの読み書きがあった時間率です。 [NVIDIAの指標定義](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html) · [GNU nproc](https://www.gnu.org/software/coreutils/manual/html_node/nproc-invocation.html)

同時32件は576.67 token/秒で計測中の最高値でした。押し出し0件で、KVのp95 96.5%、最大98.0%まで達しました。計測前に置いた余裕の目安（p95 96%未満）を超えたため、24件で比較を続けました。48件以上は未計測です。同時24件のバッチ上限8,192と16,384は先頭約215秒で478.33と473.56 token/秒でした。MTPでは予約できるKVキャッシュが25.81 GiB（314,117 token）から24.55 GiB（256,066 token）になり、最大100%・押し出し9〜10件を記録しました。

本番候補は **同時24件、バッチトークン上限8,192、MTPなし** です。3501の平均生成長とこの定常速度を使い、モデル読み込み460.77秒を加えるとval 848件は約3時間22分（12,107.88秒）の見込みです。tool call経路での生成長と時間は未実測です。現行サマリーのtool call評価に向けた構成選定の根拠として記録します。 [計測結果](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7403526482)

### 成果物

Driveの成果物26点、終端状態、保存済みSHA-256を照合しました。実行コードのSHA-256を保存しました。 [再現条件と採取コード](../../runs/run-i3388-m4-thinking-throughput/README.md)

| ファイル | SHA-256 |
| --- | --- |
| `profile-summary.json` | 9e4425f7a073e474db209ac45421e241e4bc5ff52104d46f7fc8b9248d66d0fd |
| `gpu-telemetry.jsonl` | 1d32f34b9e6df290b5f48f19560df5c3a424c62e40cc17929bb09524ca199630 |
| `cpu-telemetry.jsonl` | 123e5d9e5b89ca87a2f12ecdd211aaab9379cdd973c70c5255c7e640d1683ac8 |
