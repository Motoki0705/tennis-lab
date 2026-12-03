---
id: run-court-meiji-ia-vpn-training-20261202
type: run
task: court_detection
sequence: 85
recorded_at: '2026-12-02'
title: meiji-ia の小規模コート学習で VPN 切断と復旧を検証
issue: 3093
provider: codex
date: '2026-12-02'
status: done
summary_impact: none
config:
  model: dinov3_vitb16_frozen
  image_size_px: 256
  batch_size: 8
  synthetic_per_batch: 2
  real_per_batch: 6
  epochs: 2
  seed: 42
  precision: bf16-mixed
  training_steps_per_epoch: 1105
metrics:
  final_global_step: 2210
  lsf_run_seconds: 1039
  updates_observed_between_offline_snapshots: 247
repro:
  commit: 84c6ce9d920a45e0290a4069392cd21e7bdebc1a
  uv_lock_sha256: 296b2ca067d4de69f4ff6e818869a0f5d70c27189febc0bc7374d7549706eedd
  command: >-
    bash .agents/skills/tennis-meiji-ia/scripts/remote/submit.sh
    --session train-3093 --commit 84c6ce9d920a45e0290a4069392cd21e7bdebc1a
    --provider codex --issue 3093 --cpus 1 --mem 64G --gpu-wait 0s
    --input data/synthetic_data_generation/scenes/B00/datasets/court
    --input data/court_detection/tennis_court_detector-v1
    --input ckpt/tennis_scene/standard-v1
    --outputs outputs/court_detection/train/meiji-ia-vpn-check
    -- bash -c "$workload" court-train vpn
  workload: knowledge/runs/run-court-meiji-ia-vpn-training-20261202/workload.sh
artifacts:
  run_dir: knowledge/runs/run-court-meiji-ia-vpn-training-20261202
  drive_record: operations/meiji-ia/train-3093/20261202T122617Z-20cb
  drive_outputs:
    - outputs/court_detection/train/meiji-ia-vpn-check/20261202T122617Z-20cb
---

## 実行

LSF `3454`（run `20261202T122617Z-20cb`）は、A100 の排他 GPU ジョブで KP14 を2エポック・2,210更新学習した。Drive の `status.json` は `completed`・終了値0で、出力照合は21:44:42 JST、LSF の `DONE` は21:44:49 JSTだった。GPU を確保した LSF の `RUN` は1,039秒だった。

合成 B00・実画像 TennisCourtDetector-v1・標準重みの3単位・39ファイルは、実行 commit の manifest pin で照合した。`/hpc_share/$USER/train-3093` は main の `4001a1ec8bf45e0c5a5e5d440931a64668f204ef` で bootstrap し、同じ環境で実行 commit のロックとビルド入力を照合した。解決済み設定は Drive 出力の `config.yaml` にある。 [meiji-ia の投入手順](../../../.agents/skills/tennis-meiji-ia/references/jobs.md) · [投入記録](https://github.com/Motoki0705/tennis-lab/issues/3093#issuecomment-7345509734)

## 再現する投入コマンド

同梱の [workload.sh](../../runs/run-court-meiji-ia-vpn-training-20261202/workload.sh) を、各 run の Drive 記録 `operations/meiji-ia/train-3093/<run-id>/command.sh` と照合した。`vpn` と `recovery` は、同梱スクリプトで各試験のエポック設定を選ぶ引数。

| 試験 | LSF | 元の run ID | エポック上限 |
| --- | ---: | --- | ---: |
| VPN 切断 | 3454 | `20261202T122617Z-20cb` | 2 |
| 復旧の初回 | 3451 | `20261202T064355Z-f556` | 3 |
| checkpoint から再開 | 3453 | `20261202T070900Z-8431` | 3 |

meiji-ia の Bash で、同梱スクリプトを読める checkout のルートから共通の投入引数を設定する。ジョブは `--commit` で固定した実行版を使う。

```bash
export TENNIS_MEIJI_IA_ROOT="/hpc_share/$USER/train-3093"
workload=$(<knowledge/runs/run-court-meiji-ia-vpn-training-20261202/workload.sh)
submit=(
    bash .agents/skills/tennis-meiji-ia/scripts/remote/submit.sh
    --session train-3093 --commit 84c6ce9d920a45e0290a4069392cd21e7bdebc1a
    --provider codex --issue 3093 --cpus 1 --mem 64G --gpu-wait 0s
    --input data/synthetic_data_generation/scenes/B00/datasets/court
    --input data/court_detection/tennis_court_detector-v1
    --input ckpt/tennis_scene/standard-v1
)
```

VPN 切断試験の LSF `3454` は、再開引数なしで step 2,210 まで学習した。

```bash
"${submit[@]}" --outputs outputs/court_detection/train/meiji-ia-vpn-check \
    -- bash -c "$workload" court-train vpn
```

復旧試験の初回 attempt（LSF `3451`）を投入する。

```bash
"${submit[@]}" --outputs outputs/court_detection/train/meiji-ia-recovery \
    -- bash -c "$workload" court-train recovery
```

再開側（LSF `3453`）は元の run ID に紐づけ、Drive から取得した checkpoint の SHA-256 と内部の epoch 1（0始まり）・step 2,210 を確認してから、残り1エポックを step 3,315 まで実行した。新しい復旧訓練で再開する場合は、その初回の run ID と照合済み checkpoint のパス・SHA-256 を使う。 [復旧手順](../../../.agents/skills/tennis-meiji-ia/references/recovery.md)

```bash
source_run=20261202T064355Z-f556
checkpoint="outputs/court_detection/train/meiji-ia-recovery/$source_run/logs/version_0/checkpoints/last.ckpt"
checkpoint_sha256=621f89efe66501e47f421fd4a8ed9fbf1b742c59029ba6c39ef4bcf2e64a58d1
"${submit[@]}" --outputs outputs/court_detection/train/meiji-ia-recovery \
    --resume-of "$source_run" \
    -- bash -c "$workload" court-train recovery "$checkpoint" "$checkpoint_sha256"
```

## VPN 切断中の進行

2026-12-02 21:38:35 JST に VPN 切断を確認した。再接続の確認は21:43:25 JSTだった。切断中に WSL から `meiji_ia.py status --via drive --run-id 20261202T122617Z-20cb` を2回実行した。

| 取得時刻（JST） | Drive の heartbeat（JST） | 表示状態 | ログの更新数 |
| --- | --- | --- | ---: |
| 21:40:26 | 21:39:51 | `running` | 1,516 / 2,210 |
| 21:41:52 | 21:40:51 | `running` | 1,763 / 2,210 |

2回とも終了値0で `source=drive` だった。`--via auto` を1回実行したときも、SSH 利用不可から Drive に切り替わり、`ok=true / source=drive / errors=[]` だった。 [切断中の記録](https://github.com/Motoki0705/tennis-lab/issues/3093#issuecomment-7345740260)

## WSL での回収

WSL で `drive.py download "$source" "$destination" --verify` を使い、Drive の出力から `logs/version_0/checkpoints/last.ckpt`、運用記録から `stdout.log` と `stderr.log` を回収した。3ファイルの SHA-256 はサーバーの終端時のファイルと一致した。 [checkpoint の照合記録](https://github.com/Motoki0705/tennis-lab/issues/3093#issuecomment-7346172264) · [ログ2件の照合記録](https://github.com/Motoki0705/tennis-lab/issues/3093#issuecomment-7365789618)

| ファイル | サイズ（bytes） | SHA-256 |
| --- | ---: | --- |
| `last.ckpt` | 377,253,163 | `1b6cddf4f8c87db51f273c2d58b652f4b6ecebfd7b3b8bd25bc190b5ced61d25` |
| `stdout.log` | 466,626 | `a2da4d5ebe53292829ab0b1941313b40284275ad307cbdcb96188048259dae1d` |
| `stderr.log` | 5,051 | `a783184f81a0b2dea971fec40f8277639df3e02d9970925c80f945f30da774dd` |

## 別の試験で確認した復旧

同じ入力とモデルで3エポックに設定した LSF `3451`（run `20261202T064355Z-f556`）では、2回目の checkpoint を Drive と照合してから、07:01:39.893Z に専用ルートの `runs/`、07:01:39.902Z に `data/` と専用一時領域を元の位置から移した。LSF は `EXIT`・終了値1となり、移動直前と終了時の最終表示はどちらも step 2,425 だった。Drive の最終 heartbeat は07:00:46Zで止まり、記録上の状態は `running` のままだった。移動先の内容は終端確認後に削除した。 [消失の記録](https://github.com/Motoki0705/tennis-lab/issues/3093#issuecomment-7337795347)

CPU ジョブ `3452` で元の commit から bootstrap し、入力を再取得して LSF `3453` で再開した。Trainer の状態を復元し、Drive で `completed`・終了値0を確認した。失った更新数は215で、両 attempt の LSF `RUN` は992秒＋807秒の計1,799秒だった。 [復旧の記録](https://github.com/Motoki0705/tennis-lab/issues/3093#issuecomment-7338221980)

復旧後の run では、運用記録 `operations/meiji-ia/train-3093/20261202T070900Z-8431/status.json` と出力 `outputs/court_detection/train/meiji-ia-recovery/20261202T070900Z-8431/` を照合した。復旧後と VPN 試験のログで checkpoint 保存失敗や `moveto` 再試行は観測しなかった。消失時のエラーはローカル保存先を失った際のものだった。

この観測は投入・永続化・復旧の運用を検証するためのものなので、精度の比較と採用判断を扱う [Court Detection の研究サマリー](../../summary.md#court-detection) に対する `summary_impact` は `none` とした。
