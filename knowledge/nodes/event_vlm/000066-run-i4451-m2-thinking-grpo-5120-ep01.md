---
id: run-i4451-m2-thinking-grpo-5120-ep01
type: run
task: event_vlm
sequence: 66
recorded_at: '2026-12-15'
title: 混合 SFT epoch-03 起点の思考あり GRPO 5120 token、1 epoch
issue: 4451
provider: codex
date: '2026-12-15'
status: done
summary_impact: none
config:
  model: Qwen/Qwen3.5-4B
  init_checkpoint: mixed-3696/merged/epoch-03
  init_model_files_sha256: 32d9bd6a09db81c1d0dd90f81ad4aaba57d4b501ffc27b971955780fbbe832f5
  dataset: m2-mixed-3696-prepared
  train_counts: {web_a1: 2446, meiji_a1_multicam: 903, db_qa: 1698}
  prepared_sha256: ec7bc09fc75d7ee96f03f268b5e561e8e111ca40895f5093214e23c25c72a20b
  db_qa_v2_bundle_sha256: 2ccbfc64bf2a5a1613fcd33fd7fcbf4e07e971bca5d8e2205208debac9962675
  test_split_used: false
  generation:
    enable_thinking: true
    max_prompt_tokens: 6800
    max_new_tokens: 5120
    max_length: 11920
    temperature: 0.7
    top_p: 0.8
    top_k: 20
    repetition_penalty: 1.0
  grpo:
    seed: 0
    group_size: 8
    ppo_epochs: 2
    prompts_per_round: 256
    prompts_per_step: 16
    checkpointing: full
    ref_mini_batch_size: 4
    log_mini_batch_size: 2
    schedule_total_steps: 1264
    reference_reset_kl_threshold: 9
  runtime: {host: meiji-ia, gpu: A100-80GB-exclusive, torch: 2.15.0+cu132, transformers: 5.24.1, peft: 0.22.0, vllm: 0.34.0}
  lsf_jobs: {pilot: 4306, train_prefix: 4312, resume_preflight: 4315, train_resume: 4350}
metrics:
  train_rows: 5047
  train_completions: 40376
  train_rounds: 20
  train_optimizer_steps: 632
  train_seconds_running_to_terminal: 90193
  train_sampled_gpu_peak_mib: 80875
  pilot_sampled_gpu_peak_mib: 75533
  pilot_epoch_estimate_hours: 40.2
  train_reward_mean: 0.725035
  train_avg_completion_tokens: 797.824
  train_truncated_rate: 0.061348
  train_thinking_end_tag_rate: 0.933574
  train_zero_variance: {all_correct: 1963, all_incorrect: 3, constant_partial: 305}
  r15_initial_reset_kl: 0.0003138096557113286
  r15_r20_update_kl_max: 1.6040053999208717
  r20_reward_mean: 0.796564
  r20_avg_completion_tokens: 301.892
  r20_truncated_rate: 0.0
  r20_thinking_end_tag_rate: 0.991120
  r20_kl_mean: 0.098586
artifacts:
  drive_record: operations/meiji-ia/grpo-4451/20261214T115528Z-64f7
  drive_outputs:
  - outputs/event_vlm/rl/m2-thinking-grpo-4451/20261214T115528Z-64f7
  - outputs/event_vlm/rl/m2-thinking-grpo-4451/20261212T121259Z-8d20
  - outputs/event_vlm/rl/m2-thinking-grpo-4451-pilot/20261212T111036Z-81e4
  sha256:
    checkpoints/epoch-01/checkpoint.json: 0b8d6ac1189e0f693a8a667a1adf3dc23005cc2488efdbca85f1ffdb9aee6690
    checkpoints/epoch-01/adapter/adapter_model.safetensors: 7aa4038f69dc46785fca4e2696d38a18c05f4efcb1e92dfaea39c686c171da4a
    checkpoints/epoch-01/adapter: 95ae4066258eb1ba6f39461e2109b5a3fd2051dfd100a534f2c476a664a3082d
    merged/epoch-01/model.safetensors: 05f34c1b8c90fc29f146b4216ac02ca9147abf535e7a031e8d7263206b86d19d
    merged/epoch-01: 6e966005ac2b0b879eabef69cb8157bb98e8fe21e22c71bce1417db82a3da09f
parents:
- run-i3696-m2-mixed-lora-train
relations:
- {to: run-i4018-m2-thinking-grpo-runa-ep01, rel: related, note: 混合 train と GRPO 設定の起点}
- {to: run-i4018-m2-thinking-grpo-runb-ep01, rel: related, note: 同じ混合 train を使った1024 token 学習}
- {to: group-i4452-m2-ep03-rl-pre-5120, rel: related, note: 同じ SFT 初期値と生成条件での学習前評価}
tags:
- grpo
- thinking
- reference-reset
repro:
  remote: meiji-ia
  commit: 9fd5d52b5867532a4f3bbb746091a2ef58bcb69d
  prefix_commit: 23ee4270e1adf7ea2aa2d06bc84be545b74bb84b
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  resume_of: 20261212T121259Z-8d20
  resume_checkpoint_json_sha256: cb138882fa095f3aba5ddab507b4b8f56438520ef3ca8f5d3ddac198eabdd22e
  command: >-
    bash .agents/skills/tennis-meiji-ia/scripts/remote/run_with_outputs.sh
    bash src/tasks/event_vlm/rl/meiji_ia_4451.sh train
    gdrive:tennis_lab/outputs/event_vlm/rl/m2-thinking-grpo-4451/20261212T121259Z-8d20
---

混合 SFT #3696 の epoch-03 統合重みから、#4018 と同じ混合 train 5,047件で思考あり GRPO を1 epoch 学習した。20ラウンド・632更新、40,376生成を完了した。1,264 step の学習率スケジュールを632 step まで進めた。出力上限は5,120、総文脈長は11,920 token。参照・旧方策計算を4系列、勾配計算を2系列に分割し、更新全体の有効トークン数で勾配を正規化した。学習設定の差分、readiness v2 との生成条件の一致、分割前後の対数確率と勾配の一致は回帰テストで確認した。[設定と検証の PR](https://github.com/Motoki0705/tennis-lab/pull/4468)

## 試行と本学習

LSF 4306 の試行は48問×2ラウンド、各384生成で12更新。R01／R02の生成と更新はそれぞれ336.21＋1221.22秒／356.07＋943.44秒。GPU の実測ピークは75,533 MiB。出力長の平均は1993.7／1523.1 token、中央値は1050／847 token、P90は両方5,120 token。打ち切りは21.35%／11.46%、思考終端は78.91%／88.54%。vLLM の初期化20回とプロンプトあたりの生成・更新を5,047問に外挿した所要時間は40.2時間だった。試行のログと `gpu.csv` は `operations/meiji-ia/grpo-4451/20261212T111036Z-81e4/` に保存した。

LSF 4312 は初期の SFT epoch-03 を参照として R01–R14 を学習した。2026-12-13 23:00:53 JST に R14 の checkpoint が Drive に同期され、R15 の更新開始前に停止した。元の運用記録 `operations/meiji-ia/grpo-4451/20261212T121259Z-8d20/` の状態は `cancelled`（`bkill`）。LSF 4315 は事前確認で `gpu_busy` となった。GPU の空きを確認後、LSF 4350 を同じ R14・step 448 から再開し、2026-12-15 01:34:05 JST に完了した。Drive の `running` から終端までの合計は約25.1時間（4312は73,673秒、4350は16,520秒）。CUDA allocator のメモリ確保警告は vLLM 初期化時に試行2回、4312で14回、4350で6回記録され、各回の生成・更新は完了した。全632更新の損失・勾配ノルム・KL は有限だった。

R15 では R14 終了時の LoRA を参照とし、同じ adapter を vLLM のロールアウトに使った。Drive の `stdout.log` に `Adam state entries=0 scheduler_step=448 lr=1.53582679e-05`、`policy_equals_ref=True`、step 449 の KL `0.000313809656` が残る。切替理由は `legacy_resume`、`trigger` は `null`。R15–R20の更新 KL の最大は step 557 の1.6040で、追加のリセットは発生しなかった。参照の由来となった R14 checkpoint の digest と切替記録は `round_state.json` と最終 checkpoint で一致し、参照用 adapter も保存した。

## 学習指標

思考終端は終端タグの出現率。zero-variance は全正解／全不正解／同値の部分報酬のグループ数。KL は有効トークンで重み付けしたラウンド平均で、R01–R14は初期 SFT、R15–R20は R14 終了時の方策に対する値。

| Round | 平均報酬 | zero-variance | 平均 token | 打ち切り | 思考終端 | KL |
|---|---:|---:|---:|---:|---:|---:|
| R01 | 0.5567 | 38／0／4 | 1914.1 | 19.09% | 80.96% | 0.0018 |
| R04 | 0.6014 | 65／3／1 | 1850.8 | 22.12% | 77.88% | 0.4276 |
| R10 | 0.7698 | 111／0／9 | 606.4 | 4.39% | 95.61% | 3.5574 |
| R12 | 0.7831 | 118／0／16 | 538.8 | 3.47% | 96.24% | 7.2492 |
| R14 | 0.7709 | 129／0／24 | 444.0 | 1.86% | 96.44% | 11.2211 |
| R15 | 0.7659 | 115／0／25 | 419.5 | 1.86% | 96.78% | 0.1523 |
| R18 | 0.7819 | 138／0／34 | 303.0 | 0.15% | 99.02% | 0.2233 |
| R20 | 0.7966 | 91／0／19 | 301.9 | 0.00% | 99.11% | 0.0986 |

全40,376生成の平均報酬は0.7250、平均出力長は797.8 token、打ち切り率は6.13%、思考終端率は93.36%だった。R20 は残り183問で、各ラウンドは異なるプロンプトを使う。出力長と打ち切りの減少は学習ロールアウトでの観測であり、#4018 との比較では初期値・出力上限・参照切替が異なる。バリデーションでの学習前後の比較は #4453 の対象で、現時点の summary の判断は「RL後比較待ち」。全20行は `round_metrics.jsonl`、全632更新は `updates.jsonl` に保存した。[本学習の Drive 出力](https://drive.google.com/drive/folders/1ROoPT1hh8RZLt7MDFDag-zkxU_KJNknN)

## 最終重みの読み込み

- LoRA は本学習の Drive 出力の `checkpoints/epoch-01/adapter/` を取得し、初期値 digest を照合した #3696 の epoch-03 BF16 統合モデルを `AutoModelForImageTextToText.from_pretrained` で開いてから `PeftModel.from_pretrained(base, adapter_dir)` で読み込む。
- BF16 統合重みは本学習の Drive 出力の `merged/epoch-01/` をディレクトリごと取得し、`AutoModelForImageTextToText.from_pretrained(merged_dir, dtype=torch.bfloat16, local_files_only=True, use_safetensors=True)` で読み込む。評価 CLI の `--expected-model-files-sha256` には統合ディレクトリの `6e966005ac2b0b879eabef69cb8157bb98e8fe21e22c71bce1417db82a3da09f` を指定する。
- `load_verification.json` に LoRA 496テンソルの有限性と、統合モデル4,539,265,536パラメータの読み込み、個別ファイルとディレクトリの SHA-256 が記録されている。ディレクトリの SHA-256 は相対パスからファイルの SHA-256 への辞書を、キー順に JSON 化したバイト列の SHA-256。[読み込み手順](../../../src/tasks/event_vlm/rl/README.md#4451--混合-sft-epoch-03-起点の-5120-token)
