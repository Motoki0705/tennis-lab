---
id: run-i3388-m1-nonthinking
type: run
task: event_vlm
sequence: 8
recorded_at: '2026-12-04'
title: M1 LLaVA-OneVision 2.5の自由生成
issue: 3388
provider: codex
date: '2026-12-03'
status: done
summary_impact: none
config:
  model: lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct
  revision: 7509daa471d116370e36fba9e0c210eee6979a28
  dataset: event-vlm-sft-v1
  split: val
  engine: transformers
  batch_size: 4
  generation:
    do_sample: false
    enable_thinking: false
    max_length: 8192
    max_new_tokens: 128
    sampling: null
    seed: null
  runtime:
    dtype: bfloat16
    eos_token_ids:
    - 248044
    - 248046
    eos_tokens:
    - <|endoftext|>
    - <|im_end|>
    generation_config:
      _from_model_config: null
      assistant_confidence_threshold: null
      assistant_early_exit: null
      assistant_ensemble_weight: null
      assistant_lookbehind: null
      bad_words_ids: null
      begin_suppress_tokens: null
      bos_token_id: null
      cache_config: null
      cache_implementation: null
      compile_config: null
      constraints: null
      continuous_batching_config: null
      decoder_start_token_id: null
      disable_compile: null
      diversity_penalty: null
      do_sample: false
      dola_layers: null
      early_stopping: null
      encoder_no_repeat_ngram_size: null
      encoder_repetition_penalty: null
      eos_token_id:
      - 248044
      - 248046
      epsilon_cutoff: null
      eta_cutoff: null
      exponential_decay_length_penalty: null
      force_words_ids: null
      forced_bos_token_id: null
      forced_eos_token_id: null
      guidance_scale: null
      is_assistant: null
      length_penalty: null
      low_memory: null
      max_cache_len: null
      max_length: null
      max_matching_ngram_size: null
      max_new_tokens: 128
      max_time: null
      min_length: null
      min_new_tokens: null
      min_p: null
      no_repeat_ngram_size: null
      num_assistant_tokens: null
      num_assistant_tokens_schedule: null
      num_beam_groups: null
      num_beams: 1
      num_return_sequences: null
      output_attentions: null
      output_hidden_states: null
      output_logits: null
      output_scores: null
      pad_token_id: 248044
      penalty_alpha: null
      prefill_chunk_size: null
      prompt_lookup_num_tokens: null
      remove_invalid_values: null
      renormalize_logits: null
      repetition_penalty: null
      return_dict_in_generate: null
      sequence_bias: null
      speculation_type: null
      stop_strings: null
      suppress_tokens: null
      target_lookbehind: null
      temperature: null
      token_healing: null
      top_h: null
      top_k: null
      top_p: null
      transformers_version: 5.24.1
      typical_p: null
      use_cache: true
      use_mtp: null
      watermarking_config: null
    stop_token_sources:
      chat_template_turn_end:
      - 248046
      generation_config:
      - 248044
      tokenizer_eos:
      - 248046
    torch: 2.15.0
    transformers: 5.24.1
metrics:
  samples: 848
  kind_accuracy: 0.011029411764705883
  kind_macro_f1: 0.015873015873015872
  subtype_accuracy: 0.011029411764705883
  subtype_macro_f1: 0.0047619047619047615
  status_counts:
    invalid_label: 670
    no_event: 0
    parse_error: 142
    resolved: 36
    unresolved: 0
  finish_reason_counts:
    length: 0
    stop: 848
  lsf_gpu_seconds: 1759
  wall_seconds: 1683.3229717169888
  model_load_seconds: 87.71448419697117
  max_generated_tokens: 50
  max_prompt_tokens: 3525
  generated_tokens: 25358
  inference_seconds: 615.0628191008
  peak_vram_mib: 20593
  prepare_seconds: 970.691505034396
  prompt_tokens: 2061749
  samples_per_inference_second: 1.3787209593318386
  samples_per_second: 0.5347612723442918
  visual_tokens: 1786824
repro:
  commit: e4c5456bc2825d557257f10fb37767678a837ea4
  branch: refs/heads/wsl/codex/parent-2750-issue-3388-primary
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  command: bash -c 'exec bash "$TENNIS_MEIJI_IA_ROOT/preparation/eval-production.sh"
    "$@"' event-vlm-a0 M1 transformers 4
artifacts:
  drive_record: operations/meiji-ia/event-vlm-a0/20261203T114618Z-107c
  drive_outputs:
  - outputs/event_vlm/evaluate/a0/20261203T114618Z-107c/M1
parents:
- run-i3144-event-vlm-sft-v1
papers: []
---

meiji-iaのA100排他、LSF 3479、run 20261203T114618Z-107c で評価しました。実行時HEADは `e4c5456bc2825d557257f10fb37767678a837ea4` です。停止終了848件、生成上限到達0件でした。貪欲法で、実測上限128に対する生成長の最大は50 token、プロンプト長の最大は3525 tokenでした。全件が上限前に停止し、上限1,024でもコンテキスト8,192に収まります。親の判断に従い、生成上限1,024と同値の結果として採用しました。 標準の chat template と左padding・attention maskを用い、EOS [248044, 248046] で停止しました。会話終端 248046 は tokenizer とテンプレートから確認しました。

| 由来 | n | 大分類 accuracy | 大分類 macro-F1 | 詳細 accuracy | 詳細 macro-F1 | 棄却率 | パースエラー率 | resolved | no_event | unresolved | parse_error | invalid_label | truncated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 全体 | 848 | 1.10% | 1.59% | 1.10% | 0.48% | 0.00% | 16.75% | 36 | 0 | 0 | 142 | 670 | 0 |
| oracle_gt | 111 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0 | 0 | 0 | 0 | 111 | 0 |
| upstream_pred | 129 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0 | 0 | 0 | 0 | 129 | 0 |
| web_annotation | 608 | 1.48% | 2.08% | 1.48% | 0.69% | 0.00% | 23.36% | 36 | 0 | 0 | 142 | 430 | 0 |

accuracy・macro-F1は対象ラベルのある候補で集計しました。由来別のクラスごとのprecision・recall・F1と混同行列はDriveの `metrics.json` にあります。

壁時計1,683.32秒（モデル読み込み87.71秒を含む）、LSF実行1,759秒。入力準備の待ち970.69秒、推論615.06秒。実視覚1,786,824 token、生成25,358 token。ピークVRAM 20,593 MiB。

Driveの成果物と生出力からの厳格再採点が一致しました。運用記録に `command.sh`、終端状態、実行ログがあります。 [照合結果](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7379320626)

| ファイル | SHA-256 |
| --- | --- |
| metrics.json | 76094271ba061e7cd7e19e0371db5f6fb2975a87df8fcd9a1016cdba3fc464a6 |
| raw.jsonl | cca886e14c8f7855d92b31a89c82304498ddbe63caf8659c7714a3e219e5d68d |
| run.json | e11c1eb62db97e6023211ad935b1ad0898f771ff7ea8e80832fede3aa8f9e4d4 |

このrunは固定条件の実行証拠です。比較と現在の判断は[A0比較](000014-group-i3388-event-vlm-a0.md)に記録しました。
