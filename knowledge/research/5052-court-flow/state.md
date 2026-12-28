# コート検出の反復推論

[#5052](https://github.com/Motoki0705/tennis-lab/issues/5052) / [draft PR #5057](https://github.com/Motoki0705/tennis-lab/pull/5057) / `research/5052-court-fm`

2026-12-26に5方式を投入して各学習の終了監視を開始。同日21:34 JSTに本人の指示で②を中断し、未開始の③〜⑤を取り消した。
2026-12-27の再開指示で①の結果を固定し、未完了の②〜⑤だけを再登録した。各学習終了時に進捗と検証指標を確認する。最終test・採否判定・match pipelineの変更は行わない。

## 共通条件

- 基準 `a007f5d0f6fab8a15e47838bf63128a489849f60`、初回学習 `914c51f3721c39365062fdd8c1d1adcedbbb1226`。担当はCodex。ローカル共有キューのGPU全枠を1本ずつ使う。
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

## 初回の登録（a1）

| 実験 | 実行用worktree（.claude/worktrees配下） | job ID |
|---|---|---|
| [E001](experiments/E001.md) | `i5052-c-kp` | `0-8201739975641295373_2026-12-26T04-40-24-358704626Z_3649059_i5052-full-kp-a1.job` |
| [E002](experiments/E002.md) | `i5052-c-line` | `0-8201739974962770681_2026-12-26T04-40-25-037229318Z_3649127_i5052-full-line-a1.job` |
| [E003](experiments/E003.md) | `i5052-c-dual` | `0-8201739974209142782_2026-12-26T04-40-25-790857217Z_3649325_i5052-full-dual-a1.job` |
| [E004](experiments/E004.md) | `i5052-c-none` | `0-8201739973494684071_2026-12-26T04-40-26-505315928Z_3649447_i5052-full-none-a1.job` |
| [E005](experiments/E005.md) | `i5052-c-calibration` | `0-8201739972755673670_2026-12-26T04-40-27-244326329Z_3649516_i5052-full-calibration-a1.job` |

①は20 epoch・33,160更新で終了。②は11 epoch完了時の重みを確保した。③〜⑤は学習開始前に取り消した。

## 再開記録 a2（2026-12-27）

| 実験 | 実行用worktree | 再開位置 | job ID |
|---|---|---|---|
| [E002](experiments/E002.md) | `i5052-d-line` | 12 epoch目から | `0-8201699104685373219_2026-12-26T16-01-35-314626780Z_837517_i5052-full-line-a2.job` |
| [E003](experiments/E003.md) | `i5052-c-dual` | 初回から | `0-8201699104059409551_2026-12-26T16-01-35-940590448Z_837555_i5052-full-dual-a2.job` |
| [E004](experiments/E004.md) | `i5052-c-none` | 初回から | `0-8201699103393880856_2026-12-26T16-01-36-606119143Z_837661_i5052-full-none-a2.job` |
| [E005](experiments/E005.md) | `i5052-c-calibration` | 初回から | `0-8201699102718908045_2026-12-26T16-01-37-281091954Z_837841_i5052-full-calibration-a2.job` |

### 比較に用いる条件と差分

- **データ変更なし。** 全5方式とも当初から合成4枚＋実写4枚。上の5件のindexを実ファイルから再計算して照合した。保存設定と各再開コマンドの解決後設定を比較し、学習率・スケジュール、データ源と比率、分割、画像変換、モデル、損失、評価間隔の変更がないことを確認した。
- **②だけ継続。** 実行版 `43566050c6264fc2194ed24271a20f7f453e4a0a`。混合バッチの抽選開始位置をLightningの処理済みepoch数に合わせた。以前は再起動時に抽選が初回へ戻っていた。実際の件数とseedで12〜20 epochの14,922バッチが連続時の抽選順と一致した。worker内の画像変換やCUDAの数値までの完全一致は保証しない。
- **③〜⑤は初回版のまま。** 本学習の重みがないので当初と同じDINOv3事前学習重みとseedから始める。他方式の学習済み重みやスモークの結果を引き継がない。
- **集計ルール。** 各worktreeの `outputs/court_detection/train/i5052/full-<方式>-s42-<試行>/logs/version_0` を使う。②はa1の11 epochまでとa2の12 epoch以降を接続する。TensorBoardのstepは0始まりで、a1は18,237以下を残す。bestは両区間を通したval/loss最小を使う。①はa1のみ、③〜⑤はa2のみ。
- **比較の主表。** 同じ20 epochのvalでKP平均・中央値（入力px、低いほど良い）とLINE Dice（高いほど良い）、可視点数を並べる。途中の比較は同じepoch同士に限り、bestは別記する。⑤の直接推定と既存の幾何処理による校正の精度は、今回の学習指標からは判定できない。
