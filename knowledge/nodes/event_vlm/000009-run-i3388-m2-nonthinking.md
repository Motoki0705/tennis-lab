---
id: run-i3388-m2-nonthinking
type: run
task: event_vlm
sequence: 9
recorded_at: '2026-12-04'
title: M2 Qwen3.5-4Bの自由生成
issue: 3388
provider: codex
date: '2026-12-03'
status: done
summary_impact: none
config:
  model: Qwen/Qwen3.5-4B
  revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
  dataset: event-vlm-sft-v1
  split: val
  engine: vllm
  batch_size: 8
  generation:
    do_sample: false
    enable_thinking: false
    max_length: 8192
    max_new_tokens: 128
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
      max_tokens: 128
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
    length: 0
    stop: 848
  lsf_gpu_seconds: 1316
  wall_seconds: 1236.5828231180203
  model_load_seconds: 132.9895701999776
  max_generated_tokens: 89
  max_prompt_tokens: 3810
  generated_tokens: 35350
  inference_seconds: 189.91588328307262
  peak_vram_mib: 80405
  prepare_seconds: 907.1079559377977
  prompt_tokens: 2210797
  samples_per_inference_second: 4.465134697217729
  samples_per_second: 0.773000521668032
  visual_tokens: 2004200
  model_weights_gib: 8.56
  kv_cache_gib: 69.38
repro:
  commit: e4c5456bc2825d557257f10fb37767678a837ea4
  branch: refs/heads/wsl/codex/parent-2750-issue-3388-primary
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  command: bash -c 'exec bash "$TENNIS_MEIJI_IA_ROOT/preparation/eval-production.sh"
    "$@"' event-vlm-a0 M2 vllm 8
artifacts:
  drive_record: operations/meiji-ia/event-vlm-a0/20261203T121701Z-aa60
  drive_outputs:
  - outputs/event_vlm/evaluate/a0/20261203T121701Z-aa60/M2
parents:
- run-i3144-event-vlm-sft-v1
papers: []
---

meiji-iaのA100排他、LSF 3480、run 20261203T121701Z-aa60 で評価しました。実行時HEADは `e4c5456bc2825d557257f10fb37767678a837ea4` です。停止終了848件、生成上限到達0件でした。貪欲法で、実測上限128に対する生成長の最大は89 token、プロンプト長の最大は3810 tokenでした。全件が上限前に停止し、上限1,024でもコンテキスト8,192に収まります。親の判断に従い、生成上限1,024と同値の結果として採用しました。 vLLM の標準 chat 入力と decode で評価しました。全件が停止しており、括りや配列を含む生成は厳格採点の parse_error に数えました。

| 由来 | n | 大分類 accuracy | 大分類 macro-F1 | 詳細 accuracy | 詳細 macro-F1 | 棄却率 | パースエラー率 | resolved | no_event | unresolved | parse_error | invalid_label | truncated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 全体 | 848 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0 | 0 | 0 | 848 | 0 | 0 |
| oracle_gt | 111 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0 | 0 | 0 | 111 | 0 | 0 |
| upstream_pred | 129 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0 | 0 | 0 | 129 | 0 | 0 |
| web_annotation | 608 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0 | 0 | 0 | 608 | 0 | 0 |

accuracy・macro-F1は対象ラベルのある候補で集計しました。由来別のクラスごとのprecision・recall・F1と混同行列はDriveの `metrics.json` にあります。

壁時計1,236.58秒（モデル読み込み132.99秒を含む）、LSF実行1,316秒。入力準備の待ち907.11秒、推論189.92秒。実視覚2,004,200 token、生成35,350 token。ピークVRAM 80,405 MiB（先取り込み）、モデル読み込み8.56 GiB、KVキャッシュ69.38 GiB。

Driveの成果物と生出力からの厳格再採点が一致しました。運用記録に `command.sh`、終端状態、実行ログがあります。 [照合結果](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7379320626)

| ファイル | SHA-256 |
| --- | --- |
| metrics.json | 8af1da790341b04bc90d822dbac582d28e116d692e6fa01fa0d553ab374531ad |
| raw.jsonl | da496f6297b81049848eae37d525445d1aa20ecc269bcc086c39d179da4617f9 |
| run.json | 44defa8ce56d17b43756358df1704d4b4e83ed48f05b9af6bf8b5266c0d294be |

このrunは固定条件の実行証拠です。比較と現在の判断は[A0比較](000014-group-i3388-event-vlm-a0.md)に記録しました。
