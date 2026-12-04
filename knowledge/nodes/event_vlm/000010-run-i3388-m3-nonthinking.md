---
id: run-i3388-m3-nonthinking
type: run
task: event_vlm
sequence: 10
recorded_at: '2026-12-04'
title: M3 LFM3-VLの自由生成
issue: 3388
provider: codex
date: '2026-12-03'
status: done
summary_impact: none
config:
  model: LiquidAI/LFM3-VL-2B
  revision: 23387beda43c60310348e83e25f78f33c3140d3a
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
    - 124900
    eos_tokens:
    - <|im_end|>
    sampling_params:
      _all_stop_token_ids:
      - 124900
      _bad_words_token_ids: null
      _eos_token_id: 124900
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
      repetition_penalty: 1.1
      routed_experts_prompt_start: 0
      seed: null
      skip_clone: false
      skip_reading_prefix_cache: false
      skip_special_tokens: true
      spaces_between_special_tokens: true
      stop: []
      stop_token_ids: []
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
  kind_accuracy: 0.006127450980392157
  kind_macro_f1: 0.008841732979664015
  subtype_accuracy: 0.006127450980392157
  subtype_macro_f1: 0.0026525198938992045
  status_counts:
    invalid_label: 573
    no_event: 266
    parse_error: 0
    resolved: 9
    unresolved: 0
  finish_reason_counts:
    length: 0
    stop: 848
  lsf_gpu_seconds: 1184
  wall_seconds: 1101.615683985001
  model_load_seconds: 103.47592128801625
  max_generated_tokens: 30
  max_prompt_tokens: 3815
  generated_tokens: 18049
  inference_seconds: 126.00500775611727
  peak_vram_mib: 79853
  prepare_seconds: 865.130612410605
  prompt_tokens: 2215048
  samples_per_inference_second: 6.729891256713418
  samples_per_second: 0.8555842235367902
  visual_tokens: 2004200
  model_weights_gib: 3.67
  kv_cache_gib: 74.08
repro:
  commit: e4c5456bc2825d557257f10fb37767678a837ea4
  branch: refs/heads/wsl/codex/parent-2750-issue-3388-primary
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  command: bash -c 'exec bash "$TENNIS_MEIJI_IA_ROOT/preparation/eval-production.sh"
    "$@"' event-vlm-a0 M3 vllm 8
artifacts:
  drive_record: operations/meiji-ia/event-vlm-a0/20261203T124027Z-e6e3
  drive_outputs:
  - outputs/event_vlm/evaluate/a0/20261203T124027Z-e6e3/M3
parents:
- run-i3144-event-vlm-sft-v1
papers: []
---

meiji-iaのA100排他、LSF 3481、run 20261203T124027Z-e6e3 で評価しました。実行時HEADは `e4c5456bc2825d557257f10fb37767678a837ea4` です。停止終了848件、生成上限到達0件でした。貪欲法で、実測上限128に対する生成長の最大は30 token、プロンプト長の最大は3815 tokenでした。全件が上限前に停止し、上限1,024でもコンテキスト8,192に収まります。親の判断に従い、生成上限1,024と同値の結果として採用しました。 vLLM の標準 chat 生成で EOS 124900 を使いました。Transformers の旧経路は無意味な反復を出したため A0 の評価から除外しました。

| 由来 | n | 大分類 accuracy | 大分類 macro-F1 | 詳細 accuracy | 詳細 macro-F1 | 棄却率 | パースエラー率 | resolved | no_event | unresolved | parse_error | invalid_label | truncated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 全体 | 848 | 0.61% | 0.88% | 0.61% | 0.27% | 31.37% | 0.00% | 9 | 266 | 0 | 0 | 573 | 0 |
| oracle_gt | 111 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0 | 0 | 0 | 0 | 111 | 0 |
| upstream_pred | 129 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0 | 0 | 0 | 0 | 129 | 0 |
| web_annotation | 608 | 0.82% | 1.16% | 0.82% | 0.39% | 43.75% | 0.00% | 9 | 266 | 0 | 0 | 333 | 0 |

accuracy・macro-F1は対象ラベルのある候補で集計しました。由来別のクラスごとのprecision・recall・F1と混同行列はDriveの `metrics.json` にあります。

壁時計1,101.62秒（モデル読み込み103.48秒を含む）、LSF実行1,184秒。入力準備の待ち865.13秒、推論126.01秒。実視覚2,004,200 token、生成18,049 token。ピークVRAM 79,853 MiB（先取り込み）、モデル読み込み3.67 GiB、KVキャッシュ74.08 GiB。

Driveの成果物と生出力からの厳格再採点が一致しました。運用記録に `command.sh`、終端状態、実行ログがあります。 [照合結果](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7379320626)

| ファイル | SHA-256 |
| --- | --- |
| metrics.json | 238cf41c150fea5399efd84595b92ed58db29396eb9b99cbf577236bcb28a567 |
| raw.jsonl | 8dedf82ef131bbbb9443e5f7533c629852f1a11b1c0be04b14def9ef06ee54da |
| run.json | b5b820c6eb93776bac863529464a582093828eca03925b3cec4f1cfd023ceb59 |

このrunは固定条件の実行証拠です。比較と現在の判断は[A0比較](000014-group-i3388-event-vlm-a0.md)に記録しました。
