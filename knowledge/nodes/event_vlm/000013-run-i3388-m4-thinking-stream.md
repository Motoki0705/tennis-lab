---
id: run-i3388-m4-thinking-stream
type: run
task: event_vlm
sequence: 13
recorded_at: '2026-12-04'
title: M4 Qwen3.8-27Bの自由生成・思考64件
issue: 3388
provider: codex
date: '2026-12-04'
status: done
summary_impact: none
config:
  model: Qwen/Qwen3.8-27B
  revision: 37561816e66b5b9153b1b64c10968c18c1e6f4a0
  dataset: event-vlm-sft-v1
  split: val
  engine: vllm
  batch_size: 8
  generation:
    do_sample: true
    enable_thinking: true
    max_length: 69632
    max_new_tokens: 65536
    sampling:
      temperature: 1
      top_k: 20
      top_p: 0.95
    seed: 0
  runtime:
    chat_template_kwargs:
      enable_thinking: true
    chunked_prefill: true
    cuda_graph_mode: FULL_AND_PIECEWISE
    do_sample_frames: false
    dtype: bfloat16
    eos_token_ids:
    - 248044
    - 248046
    eos_tokens:
    - <|endoftext|>
    - <|im_end|>
    frame_decode_workers: 8
    max_num_batched_tokens: 16384
    max_num_seqs: 8
    mtp_tokens: null
    prefix_caching: true
    request_seed: first 63 bits of SHA-256 of UTF-8 base seed, NUL, candidate_id
    sampling_params:
      _all_stop_token_ids:
      - 248044
      - 248046
      _bad_words_token_ids: null
      _eos_token_id: 248046
      _watermarking_skipped: false
      allowed_token_ids: null
      bad_words: []
      detokenize: true
      extra_args: null
      flat_logprobs: false
      frequency_penalty: 0
      ignore_eos: false
      include_stop_str_in_output: false
      logit_bias: null
      logprob_token_ids: null
      logprobs: null
      max_tokens: 65536
      min_p: 0
      min_tokens: 0
      n: 1
      output_kind: 2
      output_text_buffer_length: 0
      presence_penalty: 0
      prompt_logprob_start: null
      prompt_logprob_token_ids: null
      prompt_logprobs: null
      repetition_detection: null
      repetition_penalty: 1
      routed_experts_prompt_start: 0
      seed: 0
      skip_clone: false
      skip_reading_prefix_cache: false
      skip_special_tokens: true
      spaces_between_special_tokens: true
      stop: []
      stop_token_ids:
      - 248044
      stream_interval: null
      structured_outputs: null
      temperature: 1
      thinking_token_budget: null
      top_k: 20
      top_p: 0.95
      trace_decode_token_ids: null
      watermarking: false
    torch: 2.14.0
    transformers: 5.22.0
    video_loader: tennis_lab_presampled
    visible_cpus: 40
    vllm: 0.34.0
metrics:
  samples: 64
  kind_accuracy: 0.11290322580645161
  kind_macro_f1: 0.117168818747011
  subtype_accuracy: 0.04838709677419355
  subtype_macro_f1: 0.06414565826330532
  status_counts:
    invalid_label: 1
    no_event: 4
    parse_error: 42
    resolved: 17
    truncated: 0
    unresolved: 0
  finish_reason_counts:
    length: 0
    stop: 64
  lsf_gpu_seconds: 3163
  wall_seconds: 3051.6032356129726
  model_load_seconds: 620.3392780149588
  max_generated_tokens: 13338
  max_prompt_tokens: 3850
  generated_tokens: 420468
  inference_seconds: 2427.0982586949813
  peak_vram_mib: 77957
  prepare_seconds: 3.1667199849616736
  prepare_work_seconds: 95.33755269530229
  prompt_tokens: 163102
  samples_per_inference_second: 0.02636893655653313
  samples_per_second: 0.0263345769129929
  visual_tokens: 145200
  model_weights_gib: 51.01
  kv_cache_gib: 25.86
  thinking:
    max_tokens: 13314
    mean_tokens: 6498.671875
    median_tokens: 6388.5
    p95_tokens: 11560
    seconds_per_sample: 37.97289029187411
    token_limit_count: 0
    token_limit_rate: 0
    truncated_rate: 0
  samples_per_wall_second: 0.020972582298086462
  generated_tokens_per_wall_second: 137.78593333924715
repro:
  commit: 47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9
  branch: refs/heads/wsl/codex/parent-2750-issue-3388-primary
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  command: bash -c 'exec bash "$TENNIS_MEIJI_IA_ROOT/preparation/run-m4-thinking-64-47702d3ea4e6.sh"
    "$@"' event-vlm-a0 8 16384
artifacts:
  drive_record: operations/meiji-ia/event-vlm-a0/20261204T032149Z-8e76
  drive_outputs:
  - outputs/event_vlm/evaluate/a0/20261204T032149Z-8e76/M4-thinking-pilot
parents:
- run-i3144-event-vlm-sft-v1
papers: []
---

meiji-iaのA100排他、LSF 3501、run 20261204T032149Z-8e76 で評価しました。実行時HEADは `47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9` です。停止終了64件、生成上限到達0件でした。思考のモデル既定は xhigh で、最終回答だけを厳格採点しました。生成全体の最大は13,338 tokenで、16,384以上は0件でした。基準seed 0の十進表記、NUL、candidate_idをUTF-8で連結したSHA-256の先頭63 bitを各要求のseedにし、保存済み64件のseedを照合しました。 非思考の比較で選んだ同時8件、バッチ上限16,384、MTP無効で実行しました。40 CPUが見えるLSF -n 1のジョブで、フレーム抽出を8並列としました。

| 由来 | n | 大分類 accuracy | 大分類 macro-F1 | 詳細 accuracy | 詳細 macro-F1 | 棄却率 | パースエラー率 | resolved | no_event | unresolved | parse_error | invalid_label | truncated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 全体 | 64 | 11.29% | 11.72% | 4.84% | 6.41% | 6.25% | 65.62% | 17 | 4 | 0 | 42 | 1 | 0 |
| oracle_gt | 3 | 33.33% | 50.00% | 0.00% | 0.00% | 0.00% | 66.67% | 1 | 0 | 0 | 2 | 0 | 0 |
| upstream_pred | 10 | 12.50% | 16.67% | 0.00% | 0.00% | 0.00% | 60.00% | 3 | 0 | 0 | 6 | 1 | 0 |
| web_annotation | 51 | 9.80% | 15.35% | 5.88% | 9.28% | 7.84% | 66.67% | 13 | 4 | 0 | 34 | 0 | 0 |

accuracy・macro-F1は対象ラベルのある候補で集計しました。由来別のクラスごとのprecision・recall・F1と混同行列はDriveの `metrics.json` にあります。

壁時計3,051.60秒（モデル読み込み620.34秒を含む）、LSF実行3,163秒。入力準備の待ち3.17秒、推論2,427.10秒。実視覚145,200 token、生成420,468 token。ピークVRAM 77,957 MiB（先取り込み）、モデル読み込み51.01 GiB、KVキャッシュ25.86 GiB。

思考長は平均6,498.67、中央値6,388.5、p95 11,560、最大13,314 token、打ち切り0件でした。壁時計あたり0.02097件/秒、137.79生成token/秒。モデル読み込みを一度、残りの壁時計を848/64倍として、val全件は32,834.59秒（約9時間7分）と見積もりました。全件の長さの分布とtool call経路の所要時間は未測定です。前回の投入を 20261204T024255Z-4903 で参照しています。

Driveの成果物と生出力からの厳格再採点が一致しました。運用記録に `command.sh`、終端状態、実行ログがあります。 [照合結果](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7401272302)

| ファイル | SHA-256 |
| --- | --- |
| metrics.json | 011495bc4592020d69f1137bac2c2d458e8be07e857e5c2129f0c0944598befd |
| raw.jsonl | a34bc8cd0f9980c3b4ad31fca2c7bbb39dec25830ed212ae7006ce6b58c092c1 |
| run.json | 0ba30181858d85c67c55e787264ee92f62c19fad34d9e93cb3aaff82a80c6739 |
| run_request.json | 972a12d93d3b68729632c5eae00b32573d1a059db465bd49ffd90d02ddf275fb |

このrunは固定条件の実行証拠です。比較と現在の判断は[A0比較](000014-group-i3388-event-vlm-a0.md)に記録しました。
