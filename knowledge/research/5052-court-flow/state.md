# コート検出の反復推論

[#5052](https://github.com/Motoki0705/tennis-lab/issues/5052) / [draft PR #5057](https://github.com/Motoki0705/tennis-lab/pull/5057) / `research/5052-court-fm`

2026-12-26に本人が指定した範囲は5方式の実装、スモークテストと本学習各1本の登録まで。
本学習の監視・追加投入・最終test・採否判定は含めない。現行のmatch pipelineを維持する。

## 共通条件

- 基準 `a007f5d0f6fab8a15e47838bf63128a489849f60`、学習 `914c51f3721c39365062fdd8c1d1adcedbbb1226`。担当はCodex。ローカル共有キューのGPU全枠を1本ずつ使う。
- [実装と設定](../../../src/tasks/court_detection/README.md#反復推論の実験5052)は5方式で共通。凍結DINOv3 ViT-B/16、長辺256 px、4ステップ、seed 42、bf16-mixed、20 epoch。学習用に1 batch当たり合成4枚＋実画像4枚。val/lossを2 epochごとに計算する。⑤のlossには姿勢項もあり、方式間の精度比較には使わない。
- Synthetic Court V3（B00〜B03）とTennisCourtDetector v1のtrain/valを使用する。実画像は既定の1件を除外する。評価用testを開いての採点は行わない。合成train 6,594枚と実画像train 6,629枚から1 epochは1,658更新、各33,160更新の予定。
- 全方式を1822eb9f0で8枚バッチ、投影と座標計算を整理した本学習と同じ版で合成1枚＋実画像1枚のバッチで確認した。両方で `run.fast_dev_run=true training.trainer.check_val_every_n_epoch=1` を指定した。各1更新と1検証バッチの疎通。実行記録と失敗履歴は[台帳](ledger.md)にある。
- ログはメインの `.training_queue/logs/<job名から.jobを除いた部分>.log`、実行時のコマンド・版は `.training_queue/repro/<同じID>/run.json`。キュー登録後も実行用worktreeを変更しない。全件終了と成果回収後に担当が保護を解除する。
- GPU占有時間は各ジョブの `.training_queue/state` にあるtiming開始時刻と最終state更新時刻との差で概算する。待機時間は含まない。本学習の消費時間とトークン数は未取得。

## データの固定情報

| 入力 | index.npzのSHA-256 |
|---|---|
| B00 | `24721bcc3e621b536fd0673d606143384eca941d1052dcf6773e2a4d60d57e63` |
| B01 | `422b18d17e38b47560daf055e21c9562de96662ecef5dee0316feaa38b5e40cd` |
| B02 | `c6761029a4b20132e8c0eb873c6945e518a608f8f9bc0dff8c361afe901c062b` |
| B03 | `062dceb390c2fbb1be86540bd2637623860ce3e2d5dc4a0306c105a19ae4807d` |
| tennis_court_detector-v1 | `31c1f71e57f4575bd0d72491fa65af31467e226c84045fcfaa0784bf7c13982b` |

## 本学習の登録

| 実験 | 実行用worktree（.claude/worktrees配下） | job ID |
|---|---|---|
| [E001](experiments/E001.md) | `i5052-c-kp` | `0-8201739975641295373_2026-12-26T04-40-24-358704626Z_3649059_i5052-full-kp-a1.job` |
| [E002](experiments/E002.md) | `i5052-c-line` | `0-8201739974962770681_2026-12-26T04-40-25-037229318Z_3649127_i5052-full-line-a1.job` |
| [E003](experiments/E003.md) | `i5052-c-dual` | `0-8201739974209142782_2026-12-26T04-40-25-790857217Z_3649325_i5052-full-dual-a1.job` |
| [E004](experiments/E004.md) | `i5052-c-none` | `0-8201739973494684071_2026-12-26T04-40-26-505315928Z_3649447_i5052-full-none-a1.job` |
| [E005](experiments/E005.md) | `i5052-c-calibration` | `0-8201739972755673670_2026-12-26T04-40-27-244326329Z_3649516_i5052-full-calibration-a1.job` |

5件とも登録を確認した。登録後の実行結果は未確認。追加投入はしない。
