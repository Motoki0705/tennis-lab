---
id: run-i3388-m4-nonthinking
type: run
task: event_vlm
sequence: 11
recorded_at: '2026-12-04'
title: M4 Qwen3.8-27Bの自由生成・非思考
issue: 3388
provider: codex
date: '2026-12-03'
status: done
summary_impact: none
config:
  model: Qwen/Qwen3.8-27B
  revision: 37561816e66b5b9153b1b64c10968c18c1e6f4a0
  dataset: event-vlm-sft-v1
  split: val
  engine: vllm
  batch_size: 4
  generation:
    do_sample: false
    enable_thinking: false
    max_length: 8192
    max_new_tokens: 1024
    sampling: null
    seed: null
  runtime:
    chat_template_kwargs:
      enable_thinking: false
    do_sample_frames: false
    dtype: bfloat16
    eos_token_ids:
    - 248044
    - 248046
    eos_tokens:
    - <|endoftext|>
    - <|im_end|>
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
      max_tokens: 1024
      min_p: 0
      min_tokens: 0
      n: 1
      output_kind: 0
      output_text_buffer_length: 0
      presence_penalty: 0
      prompt_logprob_start: null
      prompt_logprob_token_ids: null
      prompt_logprobs: null
      repetition_detection: null
      repetition_penalty: 1
      routed_experts_prompt_start: 0
      seed: null
      skip_clone: false
      skip_reading_prefix_cache: false
      skip_special_tokens: true
      spaces_between_special_tokens: true
      stop: []
      stop_token_ids:
      - 248044
      stream_interval: null
      structured_outputs: null
      temperature: 0
      thinking_token_budget: null
      top_k: 0
      top_p: 1
      trace_decode_token_ids: null
      watermarking: false
    torch: 2.14.0
    transformers: 5.22.0
    video_loader: tennis_lab_presampled
    vllm: 0.34.0
metrics:
  samples: 848
  kind_accuracy: 0
  kind_macro_f1: 0
  subtype_accuracy: 0
  subtype_macro_f1: 0
  status_counts:
    invalid_label: 0
    no_event: 0
    parse_error: 848
    resolved: 0
    unresolved: 0
  finish_reason_counts:
    length: 11
    stop: 837
  lsf_gpu_seconds: 3780
  wall_seconds: 3698.3002490999643
  model_load_seconds: 487.91760093398625
  max_generated_tokens: 1024
  max_prompt_tokens: 3810
  generated_tokens: 85448
  inference_seconds: 2327.032801768626
  peak_vram_mib: 80581
  prepare_seconds: 871.2737235642853
  prompt_tokens: 2210797
  samples_per_inference_second: 0.36441256838128383
  samples_per_second: 0.26514031512715364
  visual_tokens: 2004200
  model_weights_gib: 51.01
  kv_cache_gib: 26.77
repro:
  commit: 59ed52700eb2df1494759a522c6aa11ba04462ec
  branch: refs/heads/wsl/codex/parent-2750-issue-3388-primary
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  command: bash -c 'exec bash "$TENNIS_MEIJI_IA_ROOT/preparation/eval-production.sh"
    "$@"' event-vlm-a0 M4 vllm 4
artifacts:
  drive_record: operations/meiji-ia/event-vlm-a0/20261203T143109Z-4cee
  drive_outputs:
  - outputs/event_vlm/evaluate/a0/20261203T143109Z-4cee/M4
parents:
- run-i3144-event-vlm-sft-v1
papers: []
---

meiji-iaのA100排他、LSF 3484、run 20261203T143109Z-4cee で評価しました。実行時HEADは `59ed52700eb2df1494759a522c6aa11ba04462ec` です。停止終了837件、生成上限到達11件でした。上限1,024に達した11件はすべてWeb由来でした。全848件が厳格採点で parse_error でした。 vLLM の標準 chat 生成を固定4件のバッチで実行しました。連続バッチとの比較は同じ64件で行いました。

| 由来 | n | 大分類 accuracy | 大分類 macro-F1 | 詳細 accuracy | 詳細 macro-F1 | 棄却率 | パースエラー率 | resolved | no_event | unresolved | parse_error | invalid_label | truncated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 全体 | 848 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0 | 0 | 0 | 848 | 0 | 0 |
| oracle_gt | 111 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0 | 0 | 0 | 111 | 0 | 0 |
| upstream_pred | 129 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0 | 0 | 0 | 129 | 0 | 0 |
| web_annotation | 608 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0 | 0 | 0 | 608 | 0 | 0 |

accuracy・macro-F1は対象ラベルのある候補で集計しました。由来別のクラスごとのprecision・recall・F1と混同行列はDriveの `metrics.json` にあります。

壁時計3,698.30秒（モデル読み込み487.92秒を含む）、LSF実行3,780秒。入力準備の待ち871.27秒、推論2,327.03秒。実視覚2,004,200 token、生成85,448 token。ピークVRAM 80,581 MiB（先取り込み）、モデル読み込み51.01 GiB、KVキャッシュ26.77 GiB。

Driveの成果物と生出力からの厳格再採点が一致しました。運用記録に `command.sh`、終端状態、実行ログがあります。 [照合結果](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7397708407)

| ファイル | SHA-256 |
| --- | --- |
| metrics.json | 0c46faa9818a2544a540ed1243659830555c2a7ee0e4be911f8cc8a91d2f457f |
| raw.jsonl | 97e5e53cdedc07faf880cda15e60a5537b00fc53c61c316e691777f45d8427f4 |
| run.json | a4abda5105a4588ae79e4a53c8c4e5889b314c0830cf1c94b181cdba47e054b9 |

このrunは固定条件の実行証拠です。比較と現在の判断は[A0比較](000014-group-i3388-event-vlm-a0.md)に記録しました。
