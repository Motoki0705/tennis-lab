---
id: run-ball-refiner-net-contacts-v3-s42
type: run
task: ball_refiner_3d
sequence: 39
recorded_at: '2026-12-25'
title: サーブの速さと打点を実際に合わせた合成ラリーで、3クラスのイベント検出を学び直す
provider: claude
session: f77bd3c4-416e-41e9-8ecc-1a3c88146d4e
date: '2026-12-24'
status: done
summary_impact: updated
config:
  model: regression
  data.dataset: ball_refiner/single_object_net_v3
  generation.net_contact_fraction: 0.5
  run.seed: 42
  training.steps: 4000
  training.batch_size: 32
  training.gan.enabled: false
  loss.event.weight: 1.0
  event_classes:
  - shot
  - bounce
  - net
metrics:
  real_overhead_serve_recall: 0.935897
  real_other_shot_recall: 0.811765
  real_event_shot_f1: 0.8434
  real_event_bounce_f1: 0.7885
  real_event_net_f1: 0.5714
  real_event_macro_f1: 0.7344
  best_step: 3500.0
  checkpoint_step: 3500.0
  inference_ms_per_frame: 0.032849
  test_acceleration_rmse_mps2: 260.727728
  test_event_bounce_f1: 0.977867
  test_event_bounce_mean_abs_offset_s: 0.003601
  test_event_bounce_mean_offset_s: -0.000995
  test_event_bounce_precision: 0.962376
  test_event_bounce_recall: 0.993865
  test_event_brier: 0.001936
  test_event_f1: 0.949412
  test_event_net_f1: 0.825397
  test_event_net_mean_abs_offset_s: 0.012179
  test_event_net_mean_offset_s: -0.001282
  test_event_net_precision: 0.83871
  test_event_net_recall: 0.8125
  test_event_recall: 0.938384
  test_event_rmse_m: 0.305573
  test_event_shot_f1: 0.9319
  test_event_shot_mean_abs_offset_s: 0.00765
  test_event_shot_mean_offset_s: 0.000128
  test_event_shot_precision: 0.975
  test_event_shot_recall: 0.892449
  test_event_soft_ce: 0.035997
  test_fit_residual_missing_rmse_m: 0.17939
  test_fit_residual_rmse_m: 0.082507
  test_frame_missing_rate: 0.130097
  test_implausible_acceleration_rate: 0.297933
  test_jerk_ratio: 2540.205329
  test_missing_rmse_m: 0.394137
  test_rmse_m: 0.1607
  test_segmentation_failure_rate: 0.476562
  test_velocity_rmse_mps: 3.643279
repro:
  commit: 8f910afb1e49508f2830df0a61a1018aa3d2bb28
  branch: exp/event-detector-real-serves
  remote: git@github.com:Motoki0705/tennis-lab.git
  command: 'set -euo pipefail

    if [[ "$(git rev-parse HEAD)" != "8f910afb1e49508f2830df0a61a1018aa3d2bb28" ]]
    || ! git diff-index --quiet HEAD --; then echo "Training checkout differs from
    the registered commit" >&2; exit 1; fi

    printf ''%s  %s\n'' "d7fce5dbad7f6a33e1df985fbb4b726b1ddd2fbafa980038ff3045f535289406"
    "/home/kamimura/projects/tennis-lab/data/ball_refiner/single_object_net_v3/manifest.json"
    | sha256sum --check --strict

    exec env PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
    MKL_NUM_THREADS=2 timeout --foreground --kill-after=20s 59m .venv/bin/python -m
    src.tasks.ball_refiner_3d.scripts.train paths.data_root=/home/kamimura/projects/tennis-lab/data
    paths.output_root=/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/fix-training-silent-failures
    paths.artifact_root=/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/fix-training-silent-failures
    data.dataset=ball_refiner/single_object_net_v3 run.output_dir=ball_refiner_3d/train/regression/net-contacts-v3-s42
    model=regression training.steps=4000 training.gan.enabled=false loss.event.weight=1.0
    run.seed=42 run.gpus=1'
artifacts:
  run_dir: knowledge/runs/run-ball-refiner-net-contacts-v3-s42
  log: .training_queue/logs/0-8201911223100954032_2026-12-24T05-06-16-899045967Z_1157471_ball-refiner-net-contacts-v3-s42.log
  output_dir: .worktree-outputs/fix-training-silent-failures/ball_refiner_3d/train/regression/net-contacts-v3-s42/logs/version_0
  checkpoint: .worktree-outputs/fix-training-silent-failures/ball_refiner_3d/train/regression/net-contacts-v3-s42/logs/version_0/checkpoints/best.ckpt
  predictions: .training_queue/repro/0-8201911223100954032_2026-12-24T05-06-16-899045967Z_1157471_ball-refiner-net-contacts-v3-s42/predictions/pred_test.npz
  config: knowledge/runs/run-ball-refiner-net-contacts-v3-s42/config.yaml
parents:
- run-i2567-net-contacts-s42
relations: []
papers: []
tags:
- synthetic
- event-detection
- net-contact
- real-match
---

[ネット接触を含む学習](000016-run-i2567-net-contacts-s42.md)と同じ条件で、合成データだけを作り直して学習した。以前のデータはサーブの速さが実際の約半分、打点が約1.2 m高く、返球がバウンドのたびに同じ側へ曲がっていた。実際の試合では、上から打つサーブを78本中15本しか見つけられなかった。

## 条件

- データは `single_object_net_v3`（1,280ラリー、495,554フレーム、60 fps。train/val/testは1,024/128/128）。サーブの速さと打点（[#4975](https://github.com/Motoki0705/tennis-lab/pull/4975)、[#4978](https://github.com/Motoki0705/tennis-lab/pull/4978)）と返球の回転（[#5000](https://github.com/Motoki0705/tennis-lab/pull/5000)）を直した生成器で作った。[生成設定](../../runs/run-ball-refiner-net-contacts-v3-s42/generation_config.yaml)
- モデル、損失、更新数、seedは以前と同じ。validationで選ばれたbestはstep 3,500。[学習設定](../../runs/run-ball-refiner-net-contacts-v3-s42/config.yaml)

## 実際の試合

公開中の `match_001` の3Dボール（69クリップ）に、追加学習なしで2つのcheckpointをそのまま使い、同じ規則（`post_training/scoring.py`）で採点した。[結果](../../runs/run-ball-refiner-net-contacts-v3-s42/real_match_events.json) [評価スクリプト](../../runs/run-ball-refiner-net-contacts-v3-s42/evaluate_real_match.py)

| | 以前（net_v1） | 今回（net_v3） |
| --- | ---: | ---: |
| 上から打つサーブの検出 | 15 / 78 | **73 / 78** |
| そのほかの打球の検出 | 204 / 255 | 207 / 255 |
| 打球のF1 | 0.748 | **0.843** |
| バウンドのF1 | 0.795 | 0.789 |
| ネット接触のF1（真値31件） | 0.628 | 0.571 |
| 3クラスの平均F1 | 0.723 | 0.734 |

- 打球の誤検出は36件から55件に増えた。増えた19件のうち17件はポイントの外（ラリーの前後）で、ポイントの中では8件から10件。
- スマッシュ（2 / 11）、ボレー（19 / 44）、サーブのネット（0 / 4）の見落としは残った。
- 分割ごとの平均F1は、train 0.748→0.767、val 0.657→0.619、test 0.656→0.683。val と test のネット接触は6件と4件しかなく、1件で大きく動く。

## 合成test

打球0.932、バウンド0.978、ネット0.825（F1）。以前は0.932、0.986、0.857だったが、testデータも変わったので直接は比べられない。座標のRMSEは全体0.161 m、欠測区間0.394 m。

## 読み取れることと限界

- 学習条件を変えずにデータだけを直して、サーブの検出が19%から94%になった。サーブの見落としは、モデルではなく合成データの速さと打点のずれが原因だったとみてよい。
- 生成の速さと打点の目標は、この試合のサーブの測定値（中央値30.6 m/s）を見て決めた。別の試合での効果は確かめていない。1 seedの結果である。
- 残る見落としはスマッシュとボレーに多い。合成データの打点の高さと、打つまでの時間の分布を実際と比べるのが次の候補になる。
- 実データでの追加学習（[#2600の比較](000027-group-i2600-motion-fusion.md)）を行うときは、出発点をこのcheckpointに替えて比べる。

## 実行版と成果物

- 学習commit `8f910afb1e49508f2830df0a61a1018aa3d2bb28`。dataset manifest SHA-256 `d7fce5dbad7f6a33e1df985fbb4b726b1ddd2fbafa980038ff3045f535289406`。
- best checkpoint SHA-256 `ed30a574c3b4bb3d32ac58414456cb759feeb390cff8006d4eff7860e0a60f4e`。評価した試合のmanifest SHA-256 `d2814e8bcf0b7918a311b9922df2e884783fad0b1f136127a6615d3ebe948e2d`。
- 標準パイプラインでは使っていないため、採用中のcheckpointの記録は変えない。
